#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ESP-Mosaico 中继。

按 docs/ARCHITECTURE.md §4 的帧协议 v1 收发。三种模式：

    interpret     一段话 → ASR → 机器翻译 → TTS → 回放译文（M1 正式形态）
    echo          逐帧原样回显，只用来量链路 RTT
    echo-segment  按句回放，听感接近真人对话，用来验半双工与下行播放

用法：
    python3 relay_server.py --host 0.0.0.0 --port 8780 --mode interpret
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import select
import socket
import struct
import threading
import time
import wave

# 语言表是纯数据，顶层导入没问题（relay_pipeline 才带 av/piper 的重依赖）
from langs import DEFAULT_PAIR, PAIRS, parse_pair

# 配置模块同样没有重依赖。它必须在 relay_pipeline 之前把值灌进 os.environ，
# 那边 URL 和模型名都是模块级常量（导入即定型）。
import appconfig

# 设备找中继用的 UDP 发现端口。设备连上 Wi-Fi 后先直连编译期地址；连不上就向
# 广播地址问一句"中继在哪"，这里单播回去自己的 IP:端口。
DISCOVER_PORT = 8781
DISCOVER_ASK = b"MOSAICO?DISCOVER"


def start_discovery(listen_port, bind_port=DISCOVER_PORT):
    """起一个 UDP 应答线程，告诉设备"我在这个 IP 的这个端口"。

    为什么需要：设备的中继地址写在 relay_config.local.h 里，是**编译期常量**。
    家里/公司能通那个地址是因为有 SD-WAN；一旦设备改连手机热点，
    网段变成 172.20.10.x，那个地址彻底不可达 —— 设备 Wi-Fi 连上了也找不到中继，
    表现就是屏上一直"连接中"。有了应答，设备换任何网络都不用重刷固件。

    只回给**能收到广播的同一子网**，所以不会串到别人的会话上；也不校验来源，
    因为这条消息里没有任何秘密（只是本机地址）。
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    try:
        sock.bind(("0.0.0.0", bind_port))
    except OSError as exc:
        # 端口被占不该拖垮主服务：设备退回"直连编译期地址"的老路径。
        print(f"discovery disabled: udp {bind_port} unavailable ({exc})", flush=True)
        return None

    def serve():
        while True:
            try:
                data, addr = sock.recvfrom(256)
            except OSError:
                return
            if not data.startswith(DISCOVER_ASK):
                continue
            # 用"面向这个客户端"的本机地址回：一台机器常常有多个网卡（笔记本同时
            # 连着手机热点和 Tailscale），这样才挑得到那张能回去的网卡。
            try:
                import socket as _s
                probe = _s.socket(_s.AF_INET, _s.SOCK_DGRAM)
                try:
                    probe.connect(addr)
                    ip = probe.getsockname()[0]
                finally:
                    probe.close()
            except OSError:
                continue
            sock.sendto(b"MOSAICO!%s:%d" % (ip.encode(), listen_port), addr)

    th = threading.Thread(target=serve, name="discovery", daemon=True)
    th.start()
    print(f"discovery answering on udp/{bind_port} -> tcp/{listen_port}", flush=True)
    return th


import numpy as np

MAGIC = 0x4D
VERSION = 1

TYPE_AUDIO_UP = 0x01
TYPE_AUDIO_DOWN_PCM = 0x02
TYPE_AUDIO_DOWN_STREAM = 0x03
TYPE_EVENT = 0x10
TYPE_METRICS = 0x11

FLAG_KEYFRAME = 0x01
FLAG_SEGMENT_START = 0x02
FLAG_SEGMENT_END = 0x04
FLAG_DROPPED = 0x08

HEADER = struct.Struct(">BBBBHH")  # magic, ver, type, flags, payload_len, seq
HEADER_BYTES = HEADER.size
MAX_PAYLOAD = 1400
SAMPLE_RATE = 16000  # 上行固定 16 kHz 单声道 s16，40 ms = 1280 B

TYPE_NAMES = {
    TYPE_AUDIO_UP: "AUDIO_UP",
    TYPE_AUDIO_DOWN_PCM: "AUDIO_DOWN_PCM",
    TYPE_AUDIO_DOWN_STREAM: "AUDIO_DOWN_STREAM",
    TYPE_EVENT: "EVENT",
    TYPE_METRICS: "METRICS",
}


def encode_frame(ftype: int, seq: int, payload: bytes = b"", flags: int = 0) -> bytes:
    """封一帧；载荷超长直接抛错，绝不静默截断。"""
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"payload {len(payload)} > {MAX_PAYLOAD}")
    return HEADER.pack(MAGIC, VERSION, ftype, flags, len(payload), seq & 0xFFFF) + payload


class Stats:
    """每个连接一份计数，1 秒打一行。"""

    def __init__(self) -> None:
        self.frames_up = 0
        self.frames_down = 0
        self.bytes_up = 0
        self.bad_frames = 0
        self.segments = 0
        self.last_total_ms = 0.0
        self.started = time.monotonic()

    def snapshot(self) -> str:
        elapsed = max(time.monotonic() - self.started, 1e-6)
        tail = f" model={self.last_total_ms:.0f}ms" if self.last_total_ms else ""
        return (
            f"up={self.frames_up}帧 {self.bytes_up / elapsed / 1024:.0f}KB/s "
            f"down={self.frames_down}帧 seg={self.segments} bad={self.bad_frames}{tail}"
        )


def frame_rms(payload: bytes) -> float:
    """PCM s16le 单声道均方根；只用来看有没有人说话，不做音质判断。"""
    if len(payload) < 2:
        return 0.0
    samples = struct.unpack(f"<{len(payload) // 2}h", payload[: len(payload) // 2 * 2])
    return (sum(s * s for s in samples) / len(samples)) ** 0.5


class Session(threading.Thread):
    """一条设备连接：解析帧 → 交 handle_frame() → 结果写回。

    发送统一走 out_q + 发送线程：按句回放要按 40 ms 节拍吐，不能让 recv 循环陪着等。
    """

    def __init__(self, conn: socket.socket, addr: tuple, opts: argparse.Namespace) -> None:
        super().__init__(daemon=True)
        self.conn = conn
        self.addr = addr
        self.mode = opts.mode
        # 当前语言对（"zh:ja"）。设备可以发 set_pair 随时换，所以它属于会话状态，
        # 不是进程级常量。
        self.pair = getattr(opts, "pair", DEFAULT_PAIR)
        self.pairs = getattr(opts, "pairs_available", []) or [self.pair]
        # lang.from/to 必须跟语言对一致。用 `--src-lang auto` 启动时 args 里还留着
        # "auto"，原样透给设备会让它把方向标成 auto->en（2026-11-30 线上实测就是这么
        # 回来的）。以 pair 为准，pair 解析不出来才退回 args。
        try:
            _a, _b = parse_pair(self.pair)
        except ValueError:
            _a = getattr(opts, "src_lang", "zh")
            _b = getattr(opts, "dst_lang", "en")
        self.src_lang, self.dst_lang = _a, _b
        self.echo_delay_s = opts.echo_delay_ms / 1000.0
        self.pace_s = opts.pace_ms / 1000.0
        # ---- 断句：相对噪声底，而不是一个写死的绝对电平 ----------------
        # 单靠绝对阈值站不住：麦克风离嘴一米、PGA 只有 18 dB 时，真人说话的
        # 峰值 rms 只有 300 上下，整句有一多半音节压在 300 以下 → 句子被从中间
        # 切掉，只送进去一小截，ASR 自然"听不准"。改成跟着环境噪声走。
        self.rms_floor = opts.rms_floor
        self.start_ratio = opts.start_ratio
        self.cont_ratio = opts.cont_ratio
        self.confirm_ratio = opts.confirm_ratio
        self.noise = 0.0
        self.rms_max = 0.0
        # ---- 段内自动增益 ----
        self.agc_enabled = not opts.no_agc
        self.agc_target = opts.agc_target
        self.agc_max_gain = opts.agc_max_gain
        self.silence_frames = opts.silence_frames
        self.max_segment_frames = opts.max_segment_frames
        self.min_segment_frames = getattr(opts, "min_segment_frames", 0)
        self.dump_dir = getattr(opts, "dump_dir", "") or ""
        # ---- 软件 AEC（播报关麦）--------------------------------------
        # 设备 caps 里是 aec:false，喇叭放出来的译文会被自己的麦克风原样录回去，
        # 再被当成一句新的中文送去翻译——一条能够自持的回路：
        #   播 "The weather is really nice today." → 录回来 → ASR 成「今天天气真正好」
        #   → 翻回同一句英文 → 再播……内容会缓慢漂移，听感就是"只有第一句对，
        #   之后说什么都在胡说"。半双工设备上关麦是唯一干净的办法。
        self.mute_guard_s = getattr(opts, "mute_guard_ms", 350) / 1000.0
        self.mute_max_s = getattr(opts, "mute_max_s", 20.0)
        self.mute_enabled = not getattr(opts, "no_mute", False)
        # 闸门由两个条件合成：手里的段还没跑完（gate_hold），或者喇叭还在响
        # （play_until）。后者必须由发送线程在**真正把音频帧发出去**的时候刷新——
        # 早先在 worker 入队时就解闸，可播完还差一整个句子的时长，回声漏得一干二净。
        self.gate_hold = 0
        self.gate_since = 0.0
        self.play_until = 0.0
        # 这一轮播报是什么时候开始的。play_until 只是"最后发帧时刻 + 尾巴"，
        # 发送线程只要还在发就会被无限续期，所以必须单独记一个起点来兜底上限。
        self.play_started = 0.0
        self.echo_dropped = 0
        self.echo_dropped_last = 0
        # 闸门合上时从缓冲里抢回来上交的段数（见 handle_audio 里的 salvaged）
        self.salvaged = 0
        # 段龄（墙钟）。帧数上限管不住"帧来得慢"：设备上行一旦丢帧或慢于实时，
        # 120 帧可能要走十好几秒，屏幕上却一直显示"正在采集"。段龄是最后一道
        # 保底——到了这个时间无条件切，绝不允许无限采样。
        self.seg_started_us = 0.0
        self.max_segment_s = getattr(opts, "max_segment_seconds", 8.0)
        # "没结果"的提示要限频，否则连丢几段会把屏幕刷花
        self.last_nohearing = 0.0
        # ---- 下行喂帧节拍 ----------------------------------------------
        # 设备按 16 kHz 恒速消费，播放队列只有几帧（160→320 ms）的抖动余量。
        # 每句开头先连发 pace_prime 帧把队列垫起来，之后按绝对时钟排程——
        # time.sleep(帧长)+sendall 的实际间隔是 40.3~41.3 ms，每帧慢 0.3~1.3 ms，
        # DMA 迟早见底，听感就是呲呲啦啦的爆音。
        self.pace_prime = getattr(opts, "pace_prime", 3)
        self.pace_gap_s = getattr(opts, "pace_gap_ms", 150) / 1000.0
        self.prime_left = 0
        self.last_audio_at = 0.0
        # ---- 流式 TTS --------------------------------------------------
        # 中文 edge 的固定成本 1.1~1.5 s 是握手，不是合成，等它整段合成完再发，
        # 首声永远在 1.4 s 之后。改成边合成边发，首帧 785 ms 就能出来。
        # 代价是帧到得不均匀，所以每句先攒 stream_lead 帧再交给发送队列，
        # 跟设备端 8 帧播放队列叠起来够 480 ms 的抖动余量。
        self.stream_tts = not getattr(opts, "no_stream_tts", False)
        self.stream_lead = max(0, getattr(opts, "stream_lead_frames", 4))
        # 字幕一译完就推（默认）：感知延迟 3.5 s → 2.6 s
        self.eager_subtitle = not getattr(opts, "no_eager_subtitle", False)
        # 提交即关麦（默认关）：开着会把用户"接着说"的那半句整段丢掉
        self.submit_mute = getattr(opts, "submit_mute", False)
        # 下行"第几句"计数：发送线程靠它判断一帧是不是这句的第一帧，
        # 只有第一帧才允许连发垫帧（见 sender_loop 里的注释）。
        self.down_take = 0
        self.last_take = 0
        self.pace_late = 0
        # 句中断供次数：流式 TTS 的块来得不均匀，喂帧中途饿过几次。
        # 只做观测，不触发垫帧（垫帧会把设备的播放队列顶爆）。
        self.tx_stall = 0
        self.startup_tone_ms = getattr(opts, "startup_tone_ms", 0)
        self.idle_timeout_s = getattr(opts, "idle_timeout_s", 15.0)
        # 自测字幕：不经过 ASR/MT，直接往设备推一句定稿，用来单测屏幕渲染
        demo = getattr(opts, "demo_subtitle", "") or ""
        self.demo = tuple(demo.split("|", 1)) if "|" in demo else None
        self.demo_last = 0.0
        self.stats = Stats()
        self.running = True
        self.hello_done = False
        # 中继口令。为空表示不校验（局域网），非空则 hello 里必须带同一串。
        self.expect_token = (getattr(opts, "token", "") or "").strip()
        self.session_id = f"{int(time.time()) & 0xFFFF:04x}"
        self.out_q: queue.Queue = queue.Queue(maxsize=512)
        self.segment: list[tuple[int, int, bytes]] = []
        self.silent_run = 0
        # interpret 模式：段落排队交给后台线程，绝不阻塞 recv 循环
        self.interp = None
        self.seg_q: queue.Queue = queue.Queue(maxsize=3)
        if self.mode == "interpret":
            # 延迟导入：echo 模式在没装 av/piper 的机器上也要能跑起来
            from relay_pipeline import Interpreter

            self.interp = Interpreter(pair=self.pair)

    # ---- 帧发送 -------------------------------------------------------
    def _send_now(self, ftype: int, seq: int, payload: bytes = b"", flags: int = 0) -> None:
        try:
            self.conn.sendall(encode_frame(ftype, seq, payload, flags))
            if ftype in (TYPE_AUDIO_DOWN_PCM, TYPE_AUDIO_DOWN_STREAM):
                self.stats.frames_down += 1
        except socket.timeout:
            # 公网中继上几百毫秒的发送停顿很常见（跨境线路、移动上行都会）。
            # 丢掉这一帧就够——拆掉整条会话等于把后面几句译文一起扔掉，
            # 设备还得重连/重新 hello/重新等首帧，用户听到的就是"断一下"。
            # 只计数，真死链交给 run() 的空闲判定。
            self.tx_stall += 1
        except OSError as exc:
            print(f"[{self.addr[0]}:{self.addr[1]}] send failed: {exc}", flush=True)
            self.running = False

    def send_frame(self, ftype: int, seq: int, payload: bytes = b"", flags: int = 0) -> None:
        try:
            self.out_q.put_nowait((ftype, seq, payload, flags))
        except queue.Full:
            print("out queue full, dropping downlink frame", flush=True)

    def send_event(self, obj: dict) -> None:
        self.send_frame(TYPE_EVENT, 0, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def sender_loop(self) -> None:
        """按帧长节拍吐下行音频。

        两个坑都在这一个循环里：
          1. 原来的写法是 sleep(帧长) 再 sendall，实测每帧实际间隔 40.3~41.3 ms，
             比设备 40.0 ms 的消费速度慢 —— 队列从一开始就是空的，攒够一个
             DMA 缓冲的量之后就开始周期性断流，就是"呲呲啦啦"的杂音。
             改成绝对时钟排程后平均节拍严格等于帧长，sleep 的粒度误差不再累积。
          2. 一句话开始时设备队列是空的，第一帧到了才开始出声，后面每帧都踩线
             到达。所以每句头几帧连发，先把设备的播放队列垫起来。
        """
        next_at = 0.0
        while self.running:
            try:
                ftype, seq, payload, flags = self.out_q.get(timeout=0.2)
            except queue.Empty:
                continue
            audio = ftype in (TYPE_AUDIO_DOWN_PCM, TYPE_AUDIO_DOWN_STREAM)
            if audio:
                now = time.monotonic()
                gap = now - self.last_audio_at
                # 垫帧只能发生在**一句的开头**。
                #
                # 原来只按"上帧已经过去 >150 ms"判换句，整段合成时没问题（一句的帧
                # 是一次性入队的，中间不可能有缝）。改成流式 TTS 后，edge 的块会
                # 中途断供 150 ms 以上，同一句话中间就被当成"新的一句"，于是连发
                # 3 帧垫帧 —— 设备的播放队列直接顶爆，听感就是呲呲啦啦。
                # 现在以"这一句的第几帧"为准：down_take 变了才垫，时间缝只校准时钟。
                if self.down_take != self.last_take:
                    self.last_take = self.down_take
                    self.prime_left = self.pace_prime if self.pace_s else 0
                    next_at = 0.0
                elif gap > max(self.pace_gap_s, 0.6):
                    # 真正的换句（echo 模式等没走 down_take 的路径）
                    self.prime_left = self.pace_prime if self.pace_s else 0
                    next_at = 0.0
                elif gap > self.pace_gap_s:
                    # 只是中继自己饿了一下：只把时钟拉回现在，绝不补垫帧
                    self.tx_stall += 1
                    next_at = 0.0
                self.last_audio_at = now
                if self.pace_s:
                    if self.prime_left > 0:
                        self.prime_left -= 1
                    else:
                        if next_at <= 0.0 or next_at < now - self.pace_s:
                            if next_at > 0.0 and now - next_at > self.pace_s:
                                self.pace_late += 1
                            next_at = now
                        next_at += self.pace_s
                        delay = next_at - time.monotonic()
                        if delay > 0:
                            time.sleep(delay)
                # 以"真正发出去"为准刷新播报尾巴，而不是以入队为准
                if time.monotonic() >= self.play_until:
                    self.play_started = time.monotonic()  # 新一轮播报开始
                self.play_until = time.monotonic() + self.mute_guard_s
            self._send_now(ftype, seq, payload, flags)

    # ---- 业务回调（换 ASR/MT/TTS 时只改这里）---------------------------
    def handle_audio(self, seq: int, flags: int, payload: bytes) -> None:
        if self.mode == "echo":
            if self.echo_delay_s:
                time.sleep(self.echo_delay_s)
            self.send_frame(TYPE_AUDIO_DOWN_PCM, seq, payload, flags)
            return
        if self.mode == "silent":
            return

        # 软件 AEC：播报期间丢上行帧。
        if self.mute_enabled:
            now = time.monotonic()
            if self.gate_hold and now - self.gate_since > self.mute_max_s:
                # 流水线卡死时的兜底，否则麦克风永久关着
                print("mute gate held too long, force release", flush=True)
                self.gate_hold = 0
            # 播报闸门也必须封顶。play_until 是"最后发帧时刻 + 350 ms"，只要发送
            # 线程还在发帧就会被一直续期；万一它对着一句话反复补帧（比如下行队列
            # 不消费、或 TTS 流卡住），麦克风就永久关着，现场就是"长时间不翻译"。
            # mute-max-s 原来只兜住 gate_hold，管不到这条路。
            if self.play_until and now - self.play_started > self.mute_max_s:
                print(f"playback gate held >{self.mute_max_s:.0f}s, force release",
                      flush=True)
                self.play_until = 0.0
                self.play_started = 0.0
            if self.gate_hold or now < self.play_until:
                self.echo_dropped += 1
                # 缓冲里那半句要抢回来。
                #
                # 这里原来是一律 `self.segment.clear()`，理由是"半句用户语音和回声
                # 粘成一段比整段丢掉更糟"。在"提交即关麦"的老流程里这说得通：闸门
                # 一提交就合上，缓冲里剩的只可能是播报尾巴的回声。
                #
                # 但闸门现在的合上时刻是**播报第一帧真的发出去**（submit_mute 默认
                # 关），在那之前麦克风是开的，缓冲里攒的是用户紧接着说的那半句真话。
                # 一律 clear 等于把「提交即关麦」丢的话原封不动又丢了一遍，只是晚
                # 2.5 s——症状一模一样：长句只译出前半句。
                #
                # 这些帧是在播报开始**之前**录的，物理上不可能有回声，所以放心上交。
                salvaged = 0
                # 抢回来的段要比正常段更严格：这是一句被闸门从中间切断剩的小半截，
                # 送去识别只会得到碎片。2026-11-30 日语验收就踩到了——前 1.24 s 被
                # 播报闸门吃掉，剩 1.44 s 残片，whisper 对着它编出
                # 「ご視聴ありがとうございました」然后被播出来。
                # 1.2 s 以下当没说过，宁可漏一句也不要播一句假的。
                if (len(self.segment) >= max(self.min_segment_frames, 30)
                        and self._has_speech(self.segment)):
                    salvaged = len(self.segment)
                    self.flush_segment("gate")
                    self.salvaged += 1
                    print(f"gate closing, salvaged {salvaged} frames "
                          f"({salvaged * 0.04:.2f}s) as a new segment", flush=True)
                else:
                    self.segment.clear()
                self.silent_run = 0
                return

        # echo-segment 与 interpret 共用同一套断句逻辑，区别只在 flush 之后干什么
        now = time.monotonic()
        level = frame_rms(payload)
        self.track_noise(level)
        if level > self.rms_max:
            self.rms_max = level
        if not self.segment:
            self.seg_started_us = now  # 这一帧开启新的一段
        self.segment.append((seq, flags, payload))
        # 句首门槛高、句中门槛低（滞回），两个都跟着噪声底走，所以换个人、换个
        # 距离、换个车间都不用重调参数。
        #
        # 🔴 2026-11-30 修：两个门槛原来**用反了方向**，是"很久不翻译"的根因。
        #
        # 原写法是 `silent_run == 0`（认为在说话）用 start_ratio=2.5（高门槛）
        # 判静音、`silent_run > 0`（认为在静音）用 cont_ratio=1.15（低门槛）判
        # 回语音。看着像滞回，实际上每次都在最不该触发的那一侧触发：
        #   · 说话中：噪声 61 只要 < 2.5×61=152 就判"静音" → silent_run 开始涨
        #   · 静音中：噪声抖一帧到 1.15×61=70 以上就判"回头说话" → silent_run 归零
        # 办公室/车间的背景噪声（空调、风扇、远处机床）恰好在 61~150 之间持续
        # 波动，于是 silent_run 在 0/1 之间乒乓，**永远数不到 25**，段只能一路
        # 攒到 max_segment_frames 硬切。日志现场：303 个段里 175 帧（=7 s 上限）
        # 出现 50 次、174 帧 20 次、173 帧 5 次——约一半的段是硬切出来的。
        # 用户听感就是"说完了要等七八秒才反应"，而且段越长 ASR 越慢，雪上加霜。
        #
        # 现在按滞回的本意来：**判静音用低门槛（容易判）、判回到说话用高门槛
        # （必须明显高过噪声）**。背景噪声就再也无法把静音计数清零了。
        if self.silent_run == 0:
            threshold = max(self.rms_floor * 0.55, self.noise * self.cont_ratio)
        else:
            threshold = max(self.rms_floor, self.noise * self.start_ratio)
        if level < threshold:
            self.silent_run += 1
        else:
            self.silent_run = 0
        if self.silent_run >= self.silence_frames:
            self.flush_segment("silence")
        elif now - self.seg_started_us > self.max_segment_s:
            # 段龄保底：帧数上限是按 40 ms/帧算的，可上行一旦丢帧、或者设备发得
            # 比实时慢，120 帧就可能走上十几秒。用户看到的是"一直在采集、一直不
            # 翻译"，而屏幕毫无异常提示——这才是最难查的那种 bug。
            # 到点无条件切，宁可把长句切成两段，也不允许无限采样。
            self.flush_segment("age")
        elif len(self.segment) >= self.max_segment_frames:
            # 走这条就是断句没抓住句尾（或者真有人一口气说了 7 秒）。留痕，否则
            # 下次又只能靠段长分布反推。
            self.flush_segment("max")

    def _has_speech(self, frames) -> bool:
        """缓冲里这一小段到底是人话还是房间底噪。

        闸门合上时要用它决定"抢回来上交"还是"照旧丢掉"。判据跟断句共用同一套
        自适应门槛（噪声底 × cont_ratio，且有绝对下限），所以换个人、换个距离、
        换个车间都不用重调参数。

        这里故意只问"有没有一帧明显超过门槛"，不要求整段都超：真人说话的
        峰值 rms 只有 300 上下（满量程 1%），音节之间会掉到门槛以下。
        """
        thresh = max(self.rms_floor, self.noise * self.cont_ratio)
        for _, _, p in frames:
            if frame_rms(p) >= thresh:
                return True
        return False

    def track_noise(self, level: float) -> None:
        """噪声底：慢降慢升。

        降得比升快，环境一安静就跟上；但**不能太快**——用 0.25 时，句子里一个
        数字静音帧就把它拽到 0，自适应等于失效。0.05 大约 2 秒收敛，够快也不塌。
        升得极慢（0.002），一句正常说话抬不动它：一抬，这句话剩下的音节就全判成
        静音，句子被切掉半截。
        """
        if self.noise <= 0.0:
            self.noise = level
            return
        rate = 0.05 if level < self.noise else 0.002
        self.noise = max(1.0, self.noise + (level - self.noise) * rate)

    def auto_gain(self, pcm: bytes) -> tuple[bytes, float]:
        """把这一句抬到 ASR 舒服的电平。

        远场麦克风 + 18 dB PGA，真人说话峰值 rms 只有 300 上下（满量程的 1%），
        这种电平送进 whisper 基本靠猜。按峰值归一到 agc_target（满量程的比例），
        增益封顶 agc_max_gain：再往上就是把底噪一起放大成"语音"。
        """
        if not pcm or not self.agc_enabled:
            return pcm, 1.0
        a = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        peak = float(np.abs(a).max())
        if peak < 1.0:
            return pcm, 1.0
        gain = min(32767.0 * self.agc_target / peak, self.agc_max_gain)
        if gain <= 1.05:
            return pcm, 1.0
        return np.clip(a * gain, -32768, 32767).astype(np.int16).tobytes(), gain

    def flush_segment(self, reason: str = "silence") -> None:
        # 这里原来拿 silence_frames 当"太短、不值得识别"的门槛。可它同时是断句
        # 参数：为了少把长句切断而把它调大（比如 100），所有段就都进不了识别，
        # 而且**一句日志都不打**——2026-11-30 验证段龄保底时就踩了：临时实例用
        # --silence-frames 200 跑，19 s 连续说话切出 0 段，屏幕上永远"正在采集"。
        # 改成看"这段里到底有没有人声"，与断句参数解耦。
        if len(self.segment) <= self.min_segment_frames or not self._has_speech(self.segment):
            if self.segment:
                print(f"[{self.addr[0]}:{self.addr[1]}] drop segment: "
                      f"{len(self.segment)}帧 无过人声", flush=True)
            self.segment.clear()
            self.silent_run = 0
            self.seg_started_us = 0.0
            return
        # 去掉尾部静音：ASR 少算一点就快一点，而且尾静音容易引出幻觉词
        keep = max(1, len(self.segment) - self.silent_run)
        frames = self.segment[:keep]
        # 切在句尾静音上时，那截静音直接扔掉；只有撞硬上限才把尾巴留给下一段。
        rest: list[tuple[int, int, bytes]] = []

        # 撞到硬上限时，切点不能随手定在"最后一帧"。
        #
        # 英文长句是常态（一口气 10~15 s 不带停顿），撞上限就意味着这句话被迫
        # 在中间断开。切在哪儿差别很大：切在两个词之间（能量低谷）两边都还是
        # 完整的话；切在一个词的元音上，前半段结尾会拖一个半音节，后半段开头
        # 是个残词，两边 ASR 都容易听错。
        #
        # 所以从最近 ~1.2 s 里挑能量最低的一帧当切点，剩下的帧留给下一段。
        if reason == "max" and len(frames) > 40:
            look = min(30, len(frames) // 2)
            tail = frames[-look:]
            tail_levels = [frame_rms(p) for _, _, p in tail]
            k = min(range(len(tail_levels)), key=lambda i: tail_levels[i])
            split = len(frames) - look + k + 1
            rest = frames[split:] + rest
            frames = frames[:split]
        self.segment = rest
        # 撞上限切出来时会把尾巴留给下一段，那段其实"已经在说"了，起点要从现在
        # 重新算，否则它一进来就超龄、被立刻再切一刀。
        self.seg_started_us = time.monotonic() if rest else 0.0
        # 无论哪种切法都要把静音计数归零：留在 25 以上会让下一帧立刻再切一次，
        # 变成每帧切一段、疯狂刷空段。
        self.silent_run = 0

        levels = [frame_rms(p) for _, _, p in frames]
        peak = max(levels) if levels else 0.0

        if len(frames) < self.min_segment_frames:
            # 太短的一段不可能识别出东西，送进去只会换来幻觉或空结果
            print(
                f"[{self.addr[0]}:{self.addr[1]}] skip short segment "
                f"{len(frames)}帧 {len(frames) * 0.04:.2f}s rms_peak={peak:.0f}",
                flush=True,
            )
            return

        # 二次确认：起句门槛压得低（为了收住说话轻的人），代价是纯底噪也能起句。
        # 这里要求这一段里至少有一帧明显高过噪声底，否则当噪声丢掉，不送 ASR。
        confirm = max(self.rms_floor * 2.0, self.noise * self.confirm_ratio)
        if peak < confirm:
            print(
                f"[{self.addr[0]}:{self.addr[1]}] drop noise segment "
                f"{len(frames) * 0.04:.2f}s rms_peak={peak:.0f} < 确认线{confirm:.0f}",
                flush=True,
            )
            return

        self.stats.segments += 1
        seg_id = self.stats.segments
        raw = b"".join(p for _, _, p in frames)
        # 软件 AEC 挡掉多少帧：这个数应该和播报时长同量级，长期为 0 说明闸门没生效
        muted = self.echo_dropped - self.echo_dropped_last
        self.echo_dropped_last = self.echo_dropped
        pcm, gain = self.auto_gain(raw)
        print(
            f"[{self.addr[0]}:{self.addr[1]}] segment #{seg_id}: {len(frames)}帧 "
            f"{len(frames) * 0.04:.2f}s rms_peak={peak:.0f} noise={self.noise:.0f} "
            f"gain={gain:.1f}x muted={muted} cut={reason}",
            flush=True,
        )
        if self.dump_dir:
            # 落原始电平：要评的是"麦克风通路给到多少"，不是被 AGC 放大了多少
            self.dump_segment(seg_id, raw, peak)
        self.send_event({"t": "status", "seg": seg_id, "frames": len(frames)})
        if self.interp:
            # 闸门只在**真的开始播报**时关（发送线程发第一帧时刷新 play_until），
            # 不在提交时就关。
            #
            # 2026-11-29 改：原来这里 `gate_hold += 1`，等于一句话交出去就立刻关麦。
            # 可是 ASR→MT→TTS 还要跑 2.5 s，用户在这 2.5 s 里接着说的话全被丢掉。
            # 现场症状就是"长句只译出前半句、后半句凭空消失"——日志里能看到
            # `muted=59~61`，那 2.4 s 的语音就是这么没的。
            # 现在提交后麦克风继续收，用户的续句会自然成为下一段排队；
            # 等这一段真的开始响，play_until 才关麦，回声问题不会复现。
            if getattr(self, "submit_mute", False):
                if not self.gate_hold:
                    self.gate_since = time.monotonic()
                self.gate_hold += 1
            self.submit_segment(seg_id, pcm)
            return
        for seq, flags, payload in frames:
            self.send_frame(TYPE_AUDIO_DOWN_PCM, seq, payload, flags)

    def dump_segment(self, seg_id: int, pcm: bytes, peak: float) -> None:
        """把这一段的原始 PCM 落成 wav，用于离线核对「电平够不够 / 断句切在哪」。"""
        try:
            os.makedirs(self.dump_dir, exist_ok=True)
            path = os.path.join(
                self.dump_dir, f"seg{seg_id:04d}_rms{int(peak):05d}_{int(time.time())}.wav"
            )
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SAMPLE_RATE)
                w.writeframes(pcm)
        except OSError as exc:
            print(f"dump segment #{seg_id} failed: {exc}", flush=True)

    def submit_segment(self, seg_id: int, pcm: bytes) -> None:
        """段落入队。满了丢最旧的：宁可漏一句，也不能让排队越拖越长。"""
        try:
            self.seg_q.put_nowait((seg_id, pcm))
        except queue.Full:
            try:
                dropped = self.seg_q.get_nowait()
                print(f"interpret queue full, dropping segment #{dropped[0]}", flush=True)
            except queue.Empty:
                pass
            try:
                self.seg_q.put_nowait((seg_id, pcm))
            except queue.Full:
                print(f"interpret queue full, dropping segment #{seg_id}", flush=True)

    def worker_loop(self) -> None:
        """串行跑 ASR→MT→TTS。串行是必须的：设备半双工，一次只能说一句。"""
        while self.running:
            try:
                seg_id, pcm = self.seg_q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.interpret_one(seg_id, pcm)
            finally:
                # 无论成功失败都必须还回去，否则一次异常就把麦克风永久关掉。
                # 这时喇叭可能还在响，门由 play_until 继续守着。
                if self.submit_mute:
                    self.gate_hold = max(0, self.gate_hold - 1)

    def notify_nohearing(self, seg_id: int, why: str) -> None:
        """这一段确实说了话、但没拿到结果：必须在屏幕上留个话。

        老板的原话是「界面上看一切正常，然后就被误认为仍然在采样」。确实如此：
        中继这边丢弃或识别失败时，设备什么事件都收不到，屏幕上仍然写着
        「正在采集，请说话」——用户会以为是自己声音太小，一直重复说。

        走 mt 通道是刻意的：设备只认 mt，这样不用再刷一次固件就能把提示显示
        出来。src 留空，设备会把提示放在译文行。限频 3 s，连丢几段不会刷屏。
        """
        now = time.monotonic()
        if now - self.last_nohearing < 3.0:
            return
        self.last_nohearing = now
        src, _dst = parse_pair(self.pair)
        print(f"[{self.addr[0]}:{self.addr[1]}] segment #{seg_id} no result "
              f"({why}), hint sent", flush=True)
        self.send_event({
            "t": "mt",
            "seg": seg_id,
            "src": "",
            "dst": "（没听清，请再说一遍）",
            "from": src,
            "to": _dst,
        })

    def interpret_one(self, seg_id: int, pcm: bytes) -> None:
        sent_mt = False
        pending_mt = None  # 字幕先攒着，跟第一帧音频绑在一起推
        out_seq = 0
        pending = []  # 流式 TTS 的垫帧：只攒开头的 stream_lead 帧
        started = False
        dropped = ""  # 被 ASR 幻觉护栏丢掉的段，记原因供日志用

        def flush_mt() -> None:
            """把攒着的字幕推出去。

            2026-11-29 起默认**一译完就推**（eager）：MT 比 TTS 快 700~900 ms，
            先让老板看到字、再听到声，感知延迟直接从 3.5 s 掉到 2.6 s。
            当时怀疑"字幕早到会引起设备杂音"，事后证明杂音是 PyAV 的 plane
            对齐填充（见 s16_bytes），与事件顺序无关，所以放开。
            真出问题可以用 --no-eager-subtitle 退回"字幕跟首帧音频同批入队"。
            """
            nonlocal pending_mt, sent_mt
            if pending_mt is None:
                return
            self.send_event(pending_mt)
            pending_mt = None
            sent_mt = True

        def on_event(kind: str, payload: dict) -> None:
            """流水线内部回调：MT 一出来就把字幕推上屏，不等 TTS 合成。"""
            nonlocal pending_mt, dropped
            if kind == "asr" and payload.get("dropped"):
                dropped = payload["dropped"]
                return
            if kind != "mt" or not payload.get("dst"):
                return
            pending_mt = {
                "t": "mt", "seg": seg_id,
                "src": payload.get("src", ""), "dst": payload.get("dst", ""),
                "from": payload.get("from", ""), "to": payload.get("to", ""),
                "asr_ms": payload.get("asr_ms", 0), "mt_ms": payload.get("mt_ms", 0),
                "tts_ms": 0,
            }
            if self.eager_subtitle:
                flush_mt()

        def on_audio(frame: bytes) -> None:
            """流式 TTS 每出一帧就入发送队列。

            只有**每句开头**要垫：edge 的块来得不均匀，先把 stream_lead 帧
            攒齐一次交给发送队列，加上设备端 8 帧播放队列就有 ~480 ms 余量。
            垫过之后必须停止攒（否则会变成每 5 帧攒一批，白加 160 ms 延迟）。
            """
            nonlocal out_seq, started
            if not started:
                if not pending:
                    self.down_take += 1  # 这句的第一帧：发送线程据此垫缓冲
                    flush_mt()
                pending.append(frame)
                if len(pending) < self.stream_lead:
                    return
                for f in pending:
                    self.send_frame(TYPE_AUDIO_DOWN_PCM, out_seq & 0xFFFF, f)
                    out_seq += 1
                pending.clear()
                started = True
                return
            self.send_frame(TYPE_AUDIO_DOWN_PCM, out_seq & 0xFFFF, frame)
            out_seq += 1

        stream = self.stream_tts and getattr(self.interp, "tts", None) is not None
        try:
            res = self.interp.run(pcm, emit=on_event,
                                  on_audio=on_audio if stream else None)
        except Exception as exc:  # 一次失败不许拖垮会话
            print(f"[{self.addr[0]}:{self.addr[1]}] segment #{seg_id} "
                  f"interpret failed: {exc!r}", flush=True)
            self.send_event({"t": "error", "code": "pipeline", "seg": seg_id})
            return
        if not res:
            # 幻觉护栏丢掉的段要留痕，否则现场只看到"没反应"，没法判断是被挡了
            # 还是没听清。
            #
            # 2026-11-30 补：`dropped` 为空（ASR 老老实实返回空文本）时原来一句
            # 都不打，现场表现就是"这句彻底消失了"——用户那次三句英文转不了中文，
            # 日志里连个编号都找不到，只能靠排除法猜。空结果必须留痕，并且要带上
            # 段长和峰值电平：段长过短说明断句切碎了，电平过低说明麦克风没收到
            # 人声（闸门误关/设备没开麦），这两个是完全不同的故障。
            sec = len(pcm) / float(SAMPLE_RATE * 2)
            try:
                peak = float(np.abs(np.frombuffer(pcm, dtype=np.int16)).max())
            except ValueError:  # 空 buffer
                peak = 0.0
            if dropped:
                print(f"[{self.addr[0]}:{self.addr[1]}] segment #{seg_id} "
                      f"dropped by ASR guard: {dropped} "
                      f"({sec:.2f}s, peak={peak:.0f})", flush=True)
            else:
                print(f"[{self.addr[0]}:{self.addr[1]}] segment #{seg_id} "
                      f"empty ASR result ({sec:.2f}s, peak={peak:.0f})", flush=True)
            # 说了 2 s 以上却什么都没识别出来，得让屏幕有个交代；太短的碎片
            # （一个"嗯"、一声咳嗽）不值得打扰用户。
            if sec >= 2.0:
                self.notify_nohearing(seg_id, dropped or "empty_asr")
            self.send_event({"t": "empty", "seg": seg_id})
            return

        # 整段合成（--no-stream-tts）或流式一帧没出：字幕和音频一起推
        if not sent_mt:
            if pending_mt is not None:
                flush_mt()
            else:
                # 120 字符是屏上「一行原文 + 两行译文」的容量上限；多发的部分设备也
                # 显示不了，反而可能把事件帧撑过设备的 1 KB 缓冲。
                self.send_event({
                    "t": "mt",
                    "seg": seg_id,
                    "src": res["src_text"][:120],
                    "dst": res["dst_text"][:120],
                    "from": res["src_lang"],
                    "to": res["dst_lang"],
                    "asr_ms": round(res["asr_ms"]),
                    "mt_ms": round(res["mt_ms"]),
                    "tts_ms": round(res["tts_ms"]),
                })
        # 流式模式下帧已经发完，只剩没攒够垫帧的尾巴
        if res.get("frames"):
            self.down_take += 1
            for i, frame in enumerate(res["frames"]):
                self.send_frame(TYPE_AUDIO_DOWN_PCM, i & 0xFFFF, frame)
        for f in pending:
            self.send_frame(TYPE_AUDIO_DOWN_PCM, out_seq & 0xFFFF, f)
            out_seq += 1
        pending.clear()

        print(
            f"[{self.addr[0]}:{self.addr[1]}] seg #{seg_id} "
            f"{res['src_lang']}->{res['dst_lang']}{'*' if res.get('switched') else ''} "
            f"{res['src_text'][:40]!r} -> {res['dst_text'][:40]!r} "
            f"asr={res['asr_ms']:.0f} mt={res['mt_ms']:.0f} "
            f"tts={res['tts_ms']:.0f} first={res.get('first_audio_ms', 0):.0f} "
            f"total={res['total_ms']:.0f} ms audio={res['audio_s']:.2f}s",
            flush=True,
        )
        self.stats.last_total_ms = res["total_ms"]

    def handle_event(self, payload: bytes) -> None:
        try:
            obj = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self.stats.bad_frames += 1
            print(f"bad event json: {exc}", flush=True)
            return
        kind = obj.get("t")
        if kind == "hello":
            # 口令校验。中继放公网之后 8780 是裸 TCP，谁扫到都能连；一个口令
            # 挡不住有心人，但能挡住"随便扫一扫就白嫖识别+翻译额度"的那类。
            # 空口令 = 不校验（局域网老部署），发布到公网时必须配。
            if self.expect_token and (obj.get("tok") or "") != self.expect_token:
                print(
                    f"[{self.addr[0]}:{self.addr[1]}] hello rejected: bad token "
                    f"(got {'none' if not obj.get('tok') else 'mismatch'})",
                    flush=True,
                )
                self.send_event({"t": "error", "code": "bad_token"})
                # 给发送线程一点时间把 error 吐出去，再收摊。
                time.sleep(0.2)
                self.running = False
                return
            self.hello_done = True
            print(
                f"[{self.addr[0]}:{self.addr[1]}] hello: fw={obj.get('fw')} "
                f"lang={obj.get('lang')} caps={obj.get('caps')}",
                flush=True,
            )
            self.send_event(
                {
                    "t": "hello_ack",
                    "proto": VERSION,
                    "session": self.session_id,
                    "down": {"codec": "pcm", "sr": 16000},
                    "lang": {"from": self.src_lang, "to": self.dst_lang},
                    "pair": self.pair,
                    "pairs": self.pairs,
                }
            )
        elif kind == "set_pair":
            self.set_pair(obj.get("pair") or "")
        else:
            print(f"event {kind}: {json.dumps(obj, ensure_ascii=False)[:160]}", flush=True)

    def set_pair(self, pair):
        """设备发 set_pair 换语言对。不用重启服务，下一个段就生效。"""
        if not self.interp:
            return
        try:
            new_pair = self.interp.set_pair(pair)
        except ValueError as exc:
            print(f"set_pair rejected: {exc}", flush=True)
            self.send_event({"t": "error", "code": "bad_pair", "detail": str(exc)})
            return
        self.pair = "%s:%s" % new_pair
        self.src_lang, self.dst_lang = new_pair
        print(f"pair -> {self.pair}", flush=True)
        # 回一个 ack：设备要靠它确认切换成功（菜单是乐观更新的，得能纠正）
        self.send_event({"t": "pair_ack", "pair": self.pair})

    def handle_metrics(self, payload: bytes) -> None:
        try:
            obj = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        print(f"metrics: {json.dumps(obj, ensure_ascii=False)[:160]}", flush=True)

    # ---- 下行自测音 ---------------------------------------------------
    def emit_startup_tone(self, total_ms: int) -> None:
        """连上就播一段 440 Hz。

        没有人在场说话时，回显模式一段都不会触发，下行链路就永远验证不到。
        这个音是确定性的：设备喇叭响了，就证明 中继→设备→喇叭 整条通了。
        """
        if total_ms <= 0:
            return
        # 自测音同样会被麦克风录回来，一样要关麦
        self.play_until = time.monotonic() + total_ms / 1000.0 + self.mute_guard_s
        rate, freq, amp, fade = 16000, 440.0, 6000, 240
        total = rate * total_ms // 1000
        frame = 640  # 40 ms @16 kHz
        pcm = bytearray()
        for n in range(total):
            if n < fade:
                env = n / fade
            elif n > total - fade:
                env = max(0.0, (total - n) / fade)
            else:
                env = 1.0
            pcm.extend(struct.pack("<h", int(amp * env * math.sin(2 * math.pi * freq * n / rate))))
        step = frame * 2
        for i in range(0, len(pcm), step):
            self.send_frame(TYPE_AUDIO_DOWN_PCM, 0, bytes(pcm[i : i + step]))
        print(f"[{self.addr[0]}:{self.addr[1]}] startup tone {total_ms} ms queued", flush=True)

    # ---- 主循环 -------------------------------------------------------
    def run(self) -> None:
        buf = bytearray()
        last_report = time.monotonic()
        last_rx = time.monotonic()
        threading.Thread(target=self.sender_loop, daemon=True).start()
        self.emit_startup_tone(self.startup_tone_ms)
        if self.interp:
            threading.Thread(target=self.worker_loop, daemon=True).start()
        # 原来这里 settimeout(0.5)：一个超时同时管收和发。局域网够用，
        # 放到公网上就成了病根——跨境/移动链路一次不到 1 秒的停顿，sendall
        # 就抛 timed out，整条会话被拆掉，设备重连花 2~4 秒，听感是"断续"。
        # 现在收帧交给 select 轮询（仍是 0.5 s 一拍，心跳节奏不变），socket
        # 本身放宽到 10 s，只有真的死链才会让它抛。
        self.conn.settimeout(10.0)
        while self.running:
            try:
                ready, _, _ = select.select([self.conn], [], [], 0.5)
                if ready:
                    chunk = self.conn.recv(4096)
                    if not chunk:
                        print(f"[{self.addr}] peer closed the connection", flush=True)
                        break  # 对端正常关闭：必须跳出，否则空转
                else:
                    chunk = b""
            except socket.timeout:
                chunk = b""
            except OSError as exc:
                print(f"[{self.addr}] recv failed: {exc}", flush=True)
                break
            if chunk:
                buf.extend(chunk)
                last_rx = time.monotonic()

            # 半包/粘包处理：凑够一帧才消费
            while len(buf) >= HEADER_BYTES:
                magic, ver, ftype, flags, plen, seq = HEADER.unpack_from(buf, 0)
                if magic != MAGIC or ver != VERSION or plen > MAX_PAYLOAD:
                    self.stats.bad_frames += 1
                    resync = buf.find(bytes([MAGIC]), 1)
                    if resync < 0:
                        buf.clear()
                    else:
                        del buf[:resync]
                    continue
                if len(buf) < HEADER_BYTES + plen:
                    break
                payload = bytes(buf[HEADER_BYTES : HEADER_BYTES + plen])
                del buf[: HEADER_BYTES + plen]

                if ftype == TYPE_AUDIO_UP:
                    self.stats.frames_up += 1
                    self.stats.bytes_up += plen
                    self.handle_audio(seq, flags, payload)
                elif ftype == TYPE_EVENT:
                    self.handle_event(payload)
                elif ftype == TYPE_METRICS:
                    self.handle_metrics(payload)
                else:
                    print(f"unknown type 0x{ftype:02x} len={plen}", flush=True)

            now = time.monotonic()
            # 自测字幕：每 5 秒重发一次，保证截图总能抓到（设备侧 8 s 无更新会清屏）
            if self.demo and now - self.demo_last >= 5.0:
                self.demo_last = now
                self.send_event({
                    "t": "mt", "seg": 0,
                    "src": self.demo[0], "dst": self.demo[1],
                    "from": self.src_lang, "to": self.dst_lang,
                    "asr_ms": 0, "mt_ms": 0, "tts_ms": 0,
                })
            # 设备重启时不会发 FIN，半开连接会一直挂着（实测漏出一个僵尸会话）。
            # 上行是 25 帧/s，静默超过 idle_timeout 一定是死了。
            if now - last_rx > self.idle_timeout_s:
                print(
                    f"[{self.addr[0]}:{self.addr[1]}] idle {now - last_rx:.1f}s, closing stale session",
                    flush=True,
                )
                break
            if now - last_report >= 1.0:
                last_report = now
                # 带上这一秒的上行最大电平和噪声底：「说话多大」和「环境多吵」
                # 是调断句参数唯一的依据，事后从日志就能读出来。
                # pace_late 是这一秒里"排程已经过去还没发出去"的帧数，正常应为 0；
                # 一旦持续 >0 说明中继自己跟不上实时，设备那边必然断流。
                level = (f" rms_max={self.rms_max:.0f} noise={self.noise:.0f}"
                         f" late={self.pace_late} txstall={self.tx_stall}")
                self.rms_max = 0.0
                self.pace_late = 0
                self.tx_stall = 0
                print(
                    f"[{self.addr[0]}:{self.addr[1]}] {self.stats.snapshot()}{level}",
                    flush=True,
                )

            if not chunk:
                time.sleep(0.01)

        self.running = False
        try:
            self.conn.close()
        except OSError:
            pass
        print(f"[{self.addr[0]}:{self.addr[1]}] session closed", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="ESP-Mosaico relay (frame protocol v1)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8780)
    # 设备靠 UDP 广播找中继（见 start_discovery）。关掉它不影响已有部署：
    # 设备仍然直连编译期写死的地址。
    ap.add_argument("--discover-port", type=int, default=DISCOVER_PORT)
    ap.add_argument("--no-discovery", action="store_true")
    # 中继口令：设备首帧 hello 里的 "tok" 必须跟这里一致。
    # 局域网部署可以留空；**放到公网上必须设**，否则谁扫到 8780 都能用你的
    # DeepSeek 额度。默认从 MOSAICO_RELAY_TOKEN 取，不写进仓库。
    ap.add_argument("--token", default=os.environ.get("MOSAICO_RELAY_TOKEN", ""),
                    help="中继口令；空=不校验（仅适合局域网）")
    # 翻译后端：official=DeepSeek 官方 API（默认），local=自建 OpenAI 兼容端点
    # （168 TensorFold / vLLM / 公司网关），不需要云端密钥。
    # 密钥走环境变量 MOSAICO_MT_KEY 或 relay/mt_secret.local，**绝不进仓库**
    # （发布前跑 projects/mosaico_interp/tools/security/scan_secrets.py）。
    ap.add_argument(
        "--mt",
        choices=["local", "official"],
        default=None,
        help="翻译后端；不给就用环境变量 MOSAICO_MT_MODE（默认 official）",
    )
    ap.add_argument(
        "--mode",
        choices=["interpret", "echo", "echo-segment", "silent"],
        default="interpret",
        help="interpret=翻译（默认）；echo=逐帧回显只测链路；echo-segment=按句回放",
    )
    ap.add_argument("--src-lang", default="auto",
                    help="源语言（auto=中英双向自动识别切换，默认）")
    ap.add_argument("--dst-lang", default="en", help="目标语言")
    ap.add_argument("--echo-delay-ms", type=int, default=0, help="逐帧回显时人为加延迟")
    ap.add_argument("--pace-ms", type=int, default=40, help="下行每帧节拍，40=16k/40ms 实时")
    ap.add_argument("--pace-prime", type=int, default=3,
                    help="每句开头连发的帧数，用来垫设备的播放队列（默认 3 帧=120ms，"
                         "设备队列 8 帧，留足余量不至于溢出丢帧）")
    ap.add_argument("--pace-gap-ms", type=int, default=150,
                    help="相邻音频帧间隔超过该值就认为换了一句（默认 150ms）")
    ap.add_argument("--no-stream-tts", action="store_true",
                    help="关闭流式 TTS（退回整段合成再发，仅供 A/B 对照）")
    ap.add_argument("--stream-lead-frames", type=int, default=4,
                    help="流式 TTS 每句先攒几帧再交给发送队列（默认 4 帧=160ms，"
                         "跟设备 8 帧播放队列叠起来够 480ms 抖动余量）")
    ap.add_argument("--rms-floor", type=float, default=60.0,
                    help="判语音的绝对下限。实测空场底噪只有 12~13、静默峰值 18，"
                         "所以 60 就已经是很稳的底线，不用怕底噪误触发")
    ap.add_argument("--start-ratio", type=float, default=2.5,
                    help="起句门槛 = 噪声底 × 该系数（默认 2.5）")
    ap.add_argument("--cont-ratio", type=float, default=1.15,
                    help="句中门槛 = 噪声底 × 该系数（默认 1.15，比句首低即滞回）")
    ap.add_argument("--confirm-ratio", type=float, default=4.0,
                    help="二次确认：段内峰值要 ≥ 噪声底 × 该系数，否则当噪声丢掉")
    ap.add_argument("--agc-target", type=float, default=0.35,
                    help="段内自动增益的目标峰值（满量程的比例，0.35≈-9 dBFS）")
    ap.add_argument("--agc-max-gain", type=float, default=16.0,
                    help="自动增益上限（16≈24 dB）。再往上就是把底噪也放大成人声")
    ap.add_argument("--no-agc", action="store_true", help="关闭段内自动增益（仅供对照）")
    ap.add_argument("--no-eager-subtitle", action="store_true",
                    help="关掉「译完即上屏」，退回字幕跟首帧音频同批推（仅排查用）")
    ap.add_argument("--submit-mute", action="store_true",
                    help="段一提交就关麦（旧行为）。默认不关——ASR/MT/TTS 那 2.5 s 里"
                         "用户接着说的一半话会被整段丢掉，现场症状是长句只译出前半句")
    ap.add_argument("--pair", default="",
                    help="语言对，双向自动：「zh:en」「zh:ja」「zh:yue」。留空则按 "
                         "--src-lang/--dst-lang 推导（老配置照样能跑）。"
                         "设备可以发 set_pair 事件在运行时换，不用重启")
    ap.add_argument("--pairs", default="",
                    help="下发给设备做菜单的语言对，逗号分隔；留空=注册表里全部")
    ap.add_argument("--silence-frames", type=int, default=25,
                    help="连续多少静音帧算一句结束（25=1000 ms）。短了会把长句在停顿处切断——"
                         "中文句子中间「说一句、喘一下、接着说」很常见，必须给足。"
                         "20(800 ms) 时真人一句话仍会被切成两段；25 起才稳。"
                         "代价是每句多等 200 ms，但半句话被切成两段要付的是两次 ASR+"
                         "MT+TTS，反而更慢更乱")
    ap.add_argument("--min-segment-frames", type=int, default=8,
                    help="短于这个帧数的段直接丢弃（8=320 ms）。碎片送进 ASR 只会换回幻觉或空结果")
    ap.add_argument("--dump-dir", default="",
                    help="把每一段原始 PCM 落成 wav 到该目录，用于核对电平与断句位置")
    ap.add_argument("--mute-guard-ms", type=int, default=350,
                    help="播报结束后再多关麦多久（毫秒）。设备喇叭有播放队列，尾音会晚一点回来")
    ap.add_argument("--mute-max-s", type=float, default=20.0,
                    help="单次关麦的上限（秒）。流水线卡死时兜底解闸，避免永久收不到话")
    ap.add_argument("--no-mute", action="store_true",
                    help="关闭播报关麦（软件 AEC）。只为对照实验，正常必须开着")
    ap.add_argument("--max-segment-seconds", type=float, default=8.0,
                    help="一段最长攒多久（秒，按墙钟算）。帧数上限管不住"
                         "「帧来得慢」：上行丢帧时 120 帧可能要走十几秒，屏幕却"
                         "一直显示正在采集。到点无条件切，绝不允许无限采样")
    ap.add_argument("--max-segment-frames", type=int, default=120,
                    help="一句最长多少帧（120=4.8 s）。正常靠静音断句，这只是兜底上限。"
                         "原来是 175（7 s）：英文长句一口气十几秒不带停顿，撞上限后"
                         "第一段要等 7 s 才切、再加 1.6 s 识别，用户说长句时会有近 "
                         "10 s 完全没反应，观感就是「长句捕捉不到」。改成 4.8 s 后第一"
                         "段出得早，代价是长句会被切成几段分别翻译（同传本来就是逐段翻）")
    ap.add_argument(
        "--startup-tone-ms",
        type=int,
        default=0,
        help="连上后播一段 440 Hz 自测音（毫秒，0=关闭），用来验证下行播放通路",
    )
    ap.add_argument(
        "--idle-timeout-s",
        type=float,
        default=15.0,
        help="多久收不到任何字节就判为僵尸会话（设备重启不发 FIN）",
    )
    ap.add_argument(
        "--demo-subtitle",
        default="",
        metavar="ZH|EN",
        help="每 5 秒给设备发一条假字幕（格式：原文|译文），用来验证屏幕渲染而不必真说话",
    )
    # 首次运行向导。不给 --setup 时，只在**没有任何配置文件**且当前是交互终端
    # （或能开窗口）才会弹一次；无人值守启动一律跳过，退回默认值，绝不卡住。
    ap.add_argument(
        "--setup",
        action="store_true",
        help="打开设置向导（填模型端点 / API key），保存后正常启动",
    )
    ap.add_argument(
        "--no-setup",
        action="store_true",
        help="跳过首次运行向导，直接用默认值或已有配置启动",
    )
    args = ap.parse_args()

    # 必须在任何 relay_pipeline 导入之前完成：那里的 URL/模型是模块级常量。
    if args.setup or (not args.no_setup and not appconfig.is_configured()):
        import setup_wizard
        if args.setup or setup_wizard.can_gui() or setup_wizard.can_console():
            chosen = setup_wizard.run()
            if chosen:
                path = appconfig.save(chosen)
                print(f"config saved: {path}", flush=True)
            elif args.setup:
                print("setup cancelled", flush=True)
                return
        else:
            print("未找到配置，也开不了窗口/终端，先用默认值启动。"
                  "要指定模型端点请加 --setup，或写 ~/.mosaico/config.json", flush=True)
    appconfig.bootstrap()

    # --mt 是环境变量的等价写法，方便"在外临时切官方 API"：写进 os.environ 后，
    # 后面每次构造 Translator 都会读到（Session 每连接新建，无需重启进程）。
    if args.mt:
        os.environ["MOSAICO_MT_MODE"] = args.mt
    # 启动时把当前后端打出来，但**绝不打印密钥**——这条日志会被 journald 收走。
    try:
        from relay_pipeline import (MT_MODE as _mt_mode, ASR_PROVIDER as _asr_prov,
                                    ASR_URL as _asr_url, ASR_MODEL as _asr_model,
                                    ASR_KEY as _asr_key, mt_endpoint as _mt_ep)
        _url, _model, _key = _mt_ep()
        print(f"mt backend: {_mt_mode} model={_model} url={_url} "
              f"key={'yes' if _key else 'no'}", flush=True)
        print(f"asr: {_asr_prov} url={_asr_url}"
              + (f" model={_asr_model}" if _asr_model else "")
              + (f" key={'yes' if _asr_key else 'no'}" if _asr_prov != "local" else ""),
              flush=True)
        if _mt_mode == "official" and not _key:
            print("mt: official 模式但没找到 API key，翻译会全部失败。"
                  "跑 `python relay/relay_server.py --setup` 填一下，"
                  "或设 MOSAICO_MT_KEY", flush=True)
        if _asr_prov != "local" and not _asr_key:
            print(f"asr: {_asr_prov} 是云端服务但没有 key，识别会全部失败。"
                  "跑 `--setup` 补一下，或设 MOSAICO_ASR_KEY", flush=True)
    except Exception as exc:  # 打印失败不该挡住服务
        print(f"mt backend: unknown ({exc!r})", flush=True)
    if args.pair:
        args.pair = "%s:%s" % parse_pair(args.pair)
    elif args.src_lang in ("auto", ""):
        args.pair = "zh:%s" % args.dst_lang
    else:
        args.pair = "%s:%s" % (args.src_lang, args.dst_lang)
    known = [p["id"] for p in PAIRS]
    if args.pair not in known:
        known.append(args.pair)
    args.pairs_available = (
        [p.strip() for p in args.pairs.split(",") if p.strip()] if args.pairs else known
    )

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(4)
    print(f"relay listening on {args.host}:{args.port} mode={args.mode} "
          f"token={'set' if args.token else 'none'}", flush=True)
    if not args.no_discovery:
        start_discovery(args.port, args.discover_port)

    try:
        while True:
            conn, addr = srv.accept()
            print(f"connect from {addr[0]}:{addr[1]}", flush=True)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                Session(conn, addr, args).start()
            except Exception as exc:  # 单个会话出错不许拖垮整个服务
                print(f"[{addr[0]}:{addr[1]}] session setup failed: {exc!r}", flush=True)
                try:
                    conn.close()
                except OSError:
                    pass
    except KeyboardInterrupt:
        print("relay stopped", flush=True)
    finally:
        srv.close()


if __name__ == "__main__":
    main()
