# -*- coding: utf-8 -*-
"""假设备：不用板子、不用人说话，直接把一段音频灌给中继并量延迟。

它严格按帧协议 v1 当一台设备：发 hello、按 40 ms 节拍推上行 PCM、
接收下行 PCM 与事件。最后给出"说完 → 听到译文"的端到端毫秒数，
以及把下行音频存成 wav，可以直接听译文对不对。

    # 让 piper 合成一句中文当"说话人"，跑完整链路
    python3 relay_client_test.py --text "这个件的交期是下周五。"
    # 用现成的 16k 单声道 wav
    python3 relay_client_test.py --wav /tmp/in.wav
"""

import argparse
import io
import json
import json as _json
import os
import socket
import struct
import sys
import threading
import time
import wave

import relay_pipeline as rp

MAGIC = 0x4D
VERSION = 1
FRAME_MS = 40
FRAME_BYTES = rp.SR * 2 * FRAME_MS // 1000  # 1280 B


def read_wav_16k(path):
    with wave.open(path, "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit(f"{path}: need mono 16-bit wav")
        if w.getframerate() != rp.SR:
            raise SystemExit(f"{path}: need {rp.SR} Hz, got {w.getframerate()}")
        return w.readframes(w.getnframes())


def synth_zh(text, how="edge"):
    """造一段"说话人"音频，16 kHz 单声道 s16。

    默认走 edge-tts：piper 的 zh_CN-huayan 音色发音不准（实测"件的交期"
    被读成"件得较气"，ASR 随即听错），拿它当测试输入会误判成 ASR 的问题。
    生产的 TTS 仍然用 piper（只合成英文），这里只是造输入。
    """
    if how == "piper":
        return rp.TtsEngine().synthesize(text, "zh")["pcm"]
    import asyncio

    import av
    import edge_tts

    # 纯 ASCII 当英文处理，其余当中文；只为选一个像样的"说话人"音色
    voice = "en-US-AriaNeural" if text.isascii() else "zh-CN-XiaoxiaoNeural"

    async def run():
        buf = bytearray()
        async for chunk in edge_tts.Communicate(text, voice).stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
        return bytes(buf)

    mp3 = asyncio.run(run())
    resampler = av.AudioResampler(format="s16", layout="mono", rate=rp.SR)
    out = bytearray()
    with av.open(io.BytesIO(mp3), mode="r") as container:
        for frame in container.decode(audio=0):
            for rframe in resampler.resample(frame):
                out.extend(bytes(rframe.planes[0]))
        for rframe in resampler.resample(None):
            out.extend(bytes(rframe.planes[0]))
    return bytes(out)


def trim_silence(pcm, thresh=300, max_trim_frames=100):
    """掐掉尾部静音：TTS 输出常带半秒空白，不掐掉会让"说完时刻"算晚。"""
    frame = FRAME_BYTES
    frames = [pcm[i:i + frame] for i in range(0, len(pcm), frame)]
    while len(frames) > 1 and max_trim_frames > 0 and rp.pcm_rms(frames[-1]) < thresh:
        frames.pop()
        max_trim_frames -= 1
    return b"".join(frames)


def encode(ftype, seq, payload=b"", flags=0):
    return struct.pack(">BBBBHH", MAGIC, VERSION, ftype, flags,
                       len(payload), seq & 0xFFFF) + payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--text", default="这个件的交期是下周五。")
    ap.add_argument("--wav")
    ap.add_argument("--out", default="/tmp/downlink.wav")
    ap.add_argument("--silence-ms", type=int, default=1200,
                    help="段尾补多少静音（默认 1200 ms）。必须大于中继的 --silence-frames"
                         "（现役 25 帧=1000 ms），否则永远凑不满断句条件、一条译文都不出。"
                         "真机是持续推流的，不需要这个尾巴；这个参数只为测试客户端用")
    ap.add_argument("--wait-s", type=float, default=12.0, help="说完后继续收多久")
    ap.add_argument("--synth", choices=["edge", "piper"], default="edge",
                    help="造测试输入用哪个 TTS（默认 edge，发音更准）")
    ap.add_argument("--token", default=os.environ.get("MOSAICO_RELAY_TOKEN", ""),
                    help="中继口令；局域网中继不校验，留空")
    args = ap.parse_args()

    pcm = read_wav_16k(args.wav) if args.wav else synth_zh(args.text, args.synth)
    pcm = trim_silence(pcm)
    speech_s = len(pcm) / 2 / rp.SR
    print(f"uplink: {speech_s:.2f}s (已掐尾静音)  "
          f"({args.text if not args.wav else args.wav})")
    if speech_s > 2.9:
        print("  !! 超过 2.9 s 会被中继的 max_segment_frames 硬切，延迟口径不准")

    t_start = time.monotonic()
    sock = socket.create_connection((args.host, args.port), timeout=10)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    rx_audio = bytearray()
    events = []
    stop = threading.Event()
    first_audio_at = [None]
    t_lock = threading.Lock()

    def reader():
        buf = bytearray()
        sock.settimeout(0.5)
        while not stop.is_set():
            try:
                chunk = sock.recv(4096)
                if not chunk:
                    break
            except socket.timeout:
                continue
            except OSError:
                break
            buf.extend(chunk)
            while len(buf) >= 8:
                magic, ver, ftype, flags, plen, seq = struct.unpack_from(">BBBBHH", buf, 0)
                if magic != MAGIC or ver != VERSION:
                    del buf[:1]
                    continue
                if len(buf) < 8 + plen:
                    break
                payload = bytes(buf[8:8 + plen])
                del buf[:8 + plen]
                if ftype in (0x02, 0x03):
                    with t_lock:
                        if first_audio_at[0] is None:
                            first_audio_at[0] = time.monotonic()
                        rx_audio.extend(payload)
                elif ftype == 0x10:
                    events.append((time.monotonic(), _json.loads(payload.decode())))

    th = threading.Thread(target=reader, daemon=True)
    th.start()

    # hello
    hello = {"t": "hello", "proto": 1, "fw": "test-client",
             "lang": ["zh", "en"], "caps": {"opus": False, "aec": False}}
    # 中继搬到公网后要口令；局域网部署的中继不校验，留空即可。
    if args.token:
        hello["tok"] = args.token
    sock.sendall(encode(0x10, 0, json.dumps(hello).encode()))
    time.sleep(0.15)

    # 推上行：40 ms 一帧，40 ms 一拍
    frames = [pcm[i:i + FRAME_BYTES] for i in range(0, len(pcm), FRAME_BYTES)]
    silence = b"\x00" * FRAME_BYTES
    silence_frames = args.silence_ms // FRAME_MS
    seq = 0
    for fr in frames:
        sock.sendall(encode(0x01, seq, fr))
        seq += 1
        time.sleep(FRAME_MS / 1000.0)
    t_last_speech = time.monotonic()
    for _ in range(silence_frames):
        sock.sendall(encode(0x01, seq, silence))
        seq += 1
        time.sleep(FRAME_MS / 1000.0)

    deadline = time.monotonic() + args.wait_s
    while time.monotonic() < deadline:
        time.sleep(0.1)

    stop.set()
    th.join(timeout=2)
    sock.close()

    # 断句点由中继的 status 事件给出，是"模型真正开始干活"的时刻
    t_flush = None
    for at, ev in events:
        if ev.get("t") == "status":
            t_flush = at
            break

    print(f"\n=== events ({len(events)}) ===")
    for at, ev in events:
        rel = (at - t_start) * 1000
        print(f"  +{rel:7.0f} ms  {json.dumps(ev, ensure_ascii=False)[:200]}")

    speech_end_rel = (t_last_speech - t_start) * 1000
    print(f"\nuplink frames={seq}  speech ends at +{speech_end_rel:.0f} ms  "
          f"downlink audio={len(rx_audio) / 2 / rp.SR:.2f}s")
    if first_audio_at[0] is None:
        print("LATENCY: no downlink audio received")
        return 1

    model_ms = 0.0
    for _, ev in events:
        if ev.get("t") == "mt":
            model_ms = (ev.get("asr_ms", 0) + ev.get("mt_ms", 0) + ev.get("tts_ms", 0))

    first_rel = (first_audio_at[0] - t_start) * 1000
    print(f"\n断句(+{(t_flush - t_start) * 1000:.0f} ms) → 首帧译文 = "
          f"{(first_audio_at[0] - t_flush) * 1000:.0f} ms   "
          f"[其中模型 {model_ms:.0f} ms]")
    print(f"说完(+{speech_end_rel:.0f} ms) → 首帧译文 = "
          f"{first_rel - speech_end_rel:.0f} ms   ← 用户感知到的延迟")
    total = first_rel - speech_end_rel
    ok = total < 1500
    print("VERDICT:", "PASS (<1.5s)" if ok else "FAIL")

    if rx_audio:
        with wave.open(args.out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rp.SR)
            w.writeframes(bytes(rx_audio))
        print(f"downlink saved: {args.out}")

    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
