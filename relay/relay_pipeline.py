# -*- coding: utf-8 -*-
"""中继侧翻译流水线：一段 PCM → ASR → 机器翻译 → TTS → 16 kHz PCM。

三段都刻意留在中继（而不是设备）：
- 设备只有一个麦克风一个喇叭，算力留给音频路径；
- 换模型/换音色只动这一处，设备固件不用重刷；
- 首包延迟才是交互延迟，模型可以随时换更快的。

实测（168 / DGX Spark GB10，CPU）：
    ASR  faster-whisper base int8   ~400 ms / 3.4 s 音频
    MT   Qwen3.8-Flash-Next         ~330 ms 整句（首字 60 ms）
    TTS  piper en_US-lessac-medium  ~70 ms / 2.9 s 语音
所以"说完 → 听到译文"的模型侧开销约 0.8 s。
"""

import io
import json
import os
import queue
import struct
import threading
import time
import urllib.request

import av

SR = 16000
FRAME_MS = 40
FRAME_BYTES = SR * 2 * FRAME_MS // 1000  # 1280 B = 40 ms 单声道 s16le

# 换模型只改环境变量，不动代码。
#
# 默认就是 DeepSeek 官方。**别在这里留本地地址**：relay_pipeline 可以被评测脚本
# 单独 import（不走 appconfig），那时这个默认值就是实际生效的值——写成本机
# 8902 会让"以为在跑云端"的人拿到一堆 asr_error。
ASR_URL = os.environ.get("MOSAICO_ASR_URL", "https://api.deepseek.com/v1/tools/asr")
# 下面是**只在 local 模式下才有意义**的双端点机制，云端没有 small/medium 之分，
# 所以默认留空=跟 ASR_URL 同一个。（历史上 8902 跑 small、8901 跑 base/medium。）
#
# 2026-11-30 用 edge 合成带标准答案的长句实测（3 条日语 + 3 条粤语，各跑两轮，
# 第二轮取值）：
#      日语  small  字错率  9.0%  1.5 s   medium 7.3%  3.5 s   ← 换模型不划算
#      粤语  small  字错率 60~63% 2.0 s   medium 31.4% 3.7 s   ← 错字减半，但慢一倍
#
# 粤语这条虽然有收益，**没有上线**：medium 常驻吃 900 MB~1.5 GB，而 DGX Spark 是
# 统一内存，CPU 侧容器占的和 Qwen3.8-Flash-Next 推理用的是同一池 128 GB（可用只剩
# 30 GB），为用户明确要求的"不能影响 QW 3.8 Flash Next"，宁可让粤语继续用 small。
# 粤语用的高精度端点（medium）。**默认留空 = 跟 ASR_URL 同一个**：云端根本没有
# small/medium 之分，写死一个本机 8901 只会让人以为粤语还挂在本地模型上。
# 要跑本地双端点（8902 small / 8901 medium）就显式设 MOSAICO_ASR_URL_HI。
ASR_URL_HI = os.environ.get("MOSAICO_ASR_URL_HI", "")
# 哪些**源语言**走高精度端点，逗号分隔，默认空=全部走 small。
# 别拿语言对来判：`zh:yue`（普→粤）的 ASR 侧说的是普通话，small 就够；
# 只有 `yue:zh`（粤→普）的 ASR 侧是粤语。
ASR_HI_SRC = {x for x in os.environ.get("MOSAICO_ASR_HI_SRC", "").split(",") if x.strip()}

# ---------------------------------------------------------------- 云端识别
#
# 让"必须自己跑 whisper"不再是前提。三种来源：
#   deepseek  DeepSeek 官方 /v1/tools/asr，和翻译同一个 key，¥0.39/小时（五折价）
#             —— **默认**，21 门语言自动判语种
#   local     自己跑 relay/asr_server.py（8902 small / 8901 medium），离线可用
#   openai    任何 OpenAI 兼容的 /audio/transcriptions：Groq（免费额度）、
#             硅基流动、OpenAI 官方……
#
# 代价要说清楚：DeepSeek 这条**不收提示词、不收语言参数**，靠它自己判语种。
# 也就是说本地那套"车间术语表压字错率"的招在它上面用不了。OpenAI 兼容那条
# 能吃 prompt 和 language，保留得更完整。
ASR_PROVIDER = os.environ.get("MOSAICO_ASR_PROVIDER", "deepseek").strip().lower()
ASR_KEY = os.environ.get("MOSAICO_ASR_KEY", "").strip()
ASR_MODEL = os.environ.get("MOSAICO_ASR_MODEL", "").strip()


def _detect_script(text):
    """按字形猜语种，给云端 ASR 用——它不返回判定结果。

    中/日/英/韩靠字形就能分开：有假名是日语，有谚文是韩语，只有汉字是中文，
    全拉丁是英语。纯数字或空串返回空，让调用方退化到上一句的语言。

    韩语必须单独识别：谚文既不是汉字也不是假名，原来的实现会把它当成"没有
    可判特征"放行，于是中文档上来一句韩语也会被当成中文送去翻译。
    """
    kana = hangul = cjk = latin = 0
    for ch in text:
        code = ord(ch)
        if 0x3040 <= code <= 0x30FF:
            kana += 1
        elif 0xAC00 <= code <= 0xD7A3 or 0x1100 <= code <= 0x11FF:
            hangul += 1
        elif 0x4E00 <= code <= 0x9FFF:
            cjk += 1
        elif ch.isascii() and ch.isalpha():
            latin += 1
    if kana:
        return "ja"
    if hangul:
        return "ko"
    if cjk:
        return "zh"
    if latin >= 3:
        return "en"
    return ""


def _cloud_guard(text, language, duration):
    """云端没有 asr_server 那套护栏，这里补三道最基本的。

    本地那套依赖提示词和 whisper 的 no_speech 概率，云端接口不返回这些，
    只能靠"说了多久"和"出现了哪种文字"判。宁可靠边放行，也不要把真话丢掉。

    2026-11-30 用 1297 段真机录音实测，DeepSeek 在噪声段会整段编：一段中文
    会话里冒出「めっちゃいいじゃんミステリだ」，还有一段把远处别人的聊天
    转成「光电化学体系…EMS相关的一些工作」。它是**自动判语种且不接受 language
    参数**的，所以这种跑偏只能在这里拦。
    """
    if not text:
        return text, ""
    script = _detect_script(text)
    if duration >= 0.5:
        # 阈值必须按"字符密度"分档，不能拿中文的尺子去量英文。
        #
        # 中文/日文正常语速 4~6 字/秒，14 已经放得很宽；但英语是拼音文字，
        # 一句话折算成字符是 15~22 字符/秒（一个词约 5 个字母），用 14 去卡，
        # **正常语速就会整段被判成幻觉**。2026-11-30 真机实测：英文段落大多被
        # too_fast 丢掉，用户看到的就是"英文转不了中文、也没有回放"。
        # 拉丁文字单独给 30（≈5.5 词/秒），只有整段编造才够得着。
        limit = 30 if script == "en" else 14
        if len(text) / duration > limit:
            return text, "too_fast"
    if language in ("zh", "yue"):
        # 选的是中文，回来假名 = 被当成日语整段编了。这条实测必然要拦：
        # 日文假名不会在中文口语里自然出现，宁可丢一句。
        if script == "ja":
            return text, "lang_mismatch"
        # 纯拉丁要够长才拦：「OK」「SMC」这类夹在中文里的英文词是正常的
        if script == "en" and len(text) >= 6:
            return text, "lang_mismatch"
    elif language == "ja":
        # 日语可以写成纯汉字（「公差確認」），所以只拦纯英文
        if script == "en" and len(text) >= 6:
            return text, "lang_mismatch"
    elif language == "en":
        if script in ("zh", "ja", "ko"):
            return text, "lang_mismatch"
    elif language == "ko":
        # 韩语档目前只在识别层支持（设备还没有韩文字形），走到这里说明是
        # 别处误配了语言对；按同样规则挡回去，别把汉字当韩语送进翻译。
        if script in ("zh", "ja"):
            return text, "lang_mismatch"
    # 任何语言档里冒出谚文都要拦：DeepSeek 支持 ko，会自己把韩语认出来，
    # 但当前语言对没有韩语，译出来是错的。
    if script == "ko" and language != "ko":
        return text, "lang_mismatch"
    return text, ""
# ---------------------------------------------------------------- 翻译后端
#
# 两种形态，靠环境变量 MOSAICO_MT_MODE 选：
#   official  DeepSeek 官方 API，需要 api key。**默认**——安装向导只问一把 key，
#             笔记本、手机热点、出差路上都能用，不依赖任何自有机器。
#   local     本机/自建 OpenAI 兼容端点（168:8888 的 Qwen3.8-Flash-Next、vLLM、
#             公司网关都算）。断网、数据不能出院时用。
#
# 🔴 密钥绝不写进仓库。按这个顺序找，前两项都不入库：
#     1) 环境变量 MOSAICO_MT_KEY
#     2) relay/mt_secret.local          （.gitignore 已排除）
#     3) ~/.mosaico/mt_key
# 切回自建端点：
#     export MOSAICO_MT_MODE=local
#     export MOSAICO_MT_URL=http://<你的端点>:8888/v1/chat/completions
# 发布/备份/提交前跑项目自带的扫描器：
#     python projects/mosaico_interp/tools/security/scan_secrets.py .
# 它连固件二进制一起扫（--binary build/mosaico_interp.bin），规则也比我这里全。
# 默认 official（DeepSeek 官方）。**别改回 local**：和 ASR 那边同一个理由——
# 评测脚本、单测会绕过 appconfig 直接 import 本模块，那时这个默认值就是实际
# 生效的值；停在本机 8888 只会让人以为"翻译已经上云了"却拿到一堆 connection refused。
MT_MODE = os.environ.get("MOSAICO_MT_MODE", "official").strip().lower()

MT_LOCAL_URL = os.environ.get("MOSAICO_MT_URL", "http://127.0.0.1:8888/v1/chat/completions")
MT_LOCAL_MODEL = os.environ.get("MOSAICO_MT_LOCAL_MODEL", "Qwen3.8-Flash-Next")
MT_OFFICIAL_URL = os.environ.get(
    "MOSAICO_MT_OFFICIAL_URL", "https://api.deepseek.com/v1/chat/completions")
MT_OFFICIAL_MODEL = os.environ.get("MOSAICO_MT_OFFICIAL_MODEL", "deepseek-flash")

_SECRET_FILES = (
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "mt_secret.local"),
    os.path.expanduser("~/.mosaico/mt_key"),
)


def read_mt_key():
    """按 环境变量 > relay/mt_secret.local > ~/.mosaico/mt_key 取密钥。

    只取第一处非空内容，兼容 "MOSAICO_MT_KEY=sk-xxx" 这种 .env 写法。
    找不到返回空串，让调用方报明确错误，而不是带着空 key 去撞 401。
    """
    key = os.environ.get("MOSAICO_MT_KEY", "").strip()
    if key:
        return key
    for path in _SECRET_FILES:
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        line = line.split("=", 1)[1].strip()
                    if line:
                        return line.strip().strip('"').strip("'")
        except OSError:
            continue
    return ""


def mt_endpoint():
    """返回 (url, model, key)。只有 official 模式带 key，local 一定是空串。"""
    if MT_MODE == "official":
        return MT_OFFICIAL_URL, MT_OFFICIAL_MODEL, read_mt_key()
    # local 也允许带 key：自建端点（vLLM/SGLang/公司的网关）经常要鉴权。
    # 但这里**只认显式设过的 MOSAICO_MT_KEY**，不去读 mt_secret.local ——
    # 那个文件是给官方 API 存的，顺手发给别人的端点等于把 key 送出去。
    return MT_LOCAL_URL, MT_LOCAL_MODEL, os.environ.get("MOSAICO_MT_KEY", "").strip()


# 官方端点的识别特征。抽成模块变量，测试里临时改成 127.0.0.1 就能用假服务端
# 验请求体，不必真发一次付费请求。
DS_MT_HOST = "api.deepseek.com"


def mt_thinking_wanted():
    """官方模型要不要开"思考"。默认不要——同传要的是 700 ms 不是 1500 ms。

    单独抽成函数是为了能脱离网络单测：真正决定这一行的是环境变量，
    而不是端点是否可达。
    """
    return os.environ.get("MOSAICO_MT_THINKING", "").strip().lower() in ("1", "true", "yes")


# 兼容旧名字：评测脚本一直按 rp.MT_URL / rp.MT_MODEL 取。它必须跟 mt_endpoint()
# 的口径一致，否则打印出来的"当前翻译端点"是假的（曾经一直显示本机 8888，
# 而实际请求走的是 DeepSeek 官方）。这里不取 key，只对齐 url/model。
MT_URL, MT_MODEL = (
    (MT_OFFICIAL_URL, MT_OFFICIAL_MODEL) if MT_MODE == "official"
    else (MT_LOCAL_URL, MT_LOCAL_MODEL)
)

# piper 音色目录。早先写死过一个绝对路径：换台机器跑中继（笔记本、别人的电脑）
# 就找不到音色，英文朗读会在回退到 piper 时直接抛异常。
# 现在默认跟着本文件走，需要放别处就设 MOSAICO_VOICE_DIR。
VOICE_DIR = os.environ.get("MOSAICO_VOICE_DIR", "").strip() or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "voices")

# 语言注册表已拆到 langs.py（顶层不引 av，echo 模式也能用）。这里 re-export
# 是老脚本的兼容入口：评测脚本一直按 rp.ASR_PROMPT["zh"] 取提示词。
from langs import (  # noqa: E402
    ASR_PROMPT,
    DEFAULT_PAIR,
    LANGS,
    LANG_NAME,
    ONEWAY,
    PAIRS,
    VOICES,
    parse_pair,
)



# 领域提示词的口径（内容见 LANGS 里 zh/ja 的 prompt）。
#
# ⚠️ 2026-11-30 改过一次方向：原来是六句连贯的车间描述（"给整句样例比给名词表
# 管用"），但真机 25 段录音证明它在**没有语音**的段上会被原样背出来——20/25 段
# 吐「这批件的图号件号写在工艺卡上」，而且这些段 no_speech_prob=0.00。所以现在
# 只用术语词表，配合 asr_server 的三条回声判据。
#
# 提示词仍然必须要：有 ground truth 的对照（edge 合成 8 句）显示
#     挂提示词 字错率 6.8%   /   不挂 30.3%
# 不挂时还满屏繁体（主軸轉速、盤鬆了），提示词同时在压简体输出。
#
# 提示词补不掉的同音字错，下面这张表兜：铣床→洗成、螺纹孔→罗文宏/鸯文孔、
# 进给→经济、质检→至简、垫片→电片。只收"车间语境里几乎不可能有别的含义"的，
# 宁可漏也不要把对的改错。
TERM_FIX = (
    ("螺蚊孔", "螺纹孔"),
    ("鸯文孔", "螺纹孔"),
    ("铺纹孔", "螺纹孔"),
    ("罗文孔", "螺纹孔"),
    ("罗文宏", "螺纹孔"),
    ("螺问孔", "螺纹孔"),
    ("外鞋单", "外协单"),
    ("外斜单", "外协单"),
    ("外协担", "外协单"),
    ("龙门喜", "龙门铣"),
    ("龙门洗", "龙门铣"),
    ("龙门先", "龙门铣"),
    ("进几量", "进给量"),
    ("进给亮", "进给量"),
    ("工差", "公差"),
    # 日语 こうさ 的同音字：whisper small 稳定选「交差」（交叉）而不是「公差」，
    # 挂了提示词也一样。中文里"交差"几乎不出现，合并处理没有副作用。
    ("交差", "公差"),
    ("至简", "质检"),
    # 以下是**粤语**方向真机 dump 里的错字。粤语是三种语言里最差的一门：
    # whisper 按 zh 转写会把粤语口语归一化成普通话书面语，同时把术语按粤语读音
    # 找同音字，于是「螺纹孔」出来是「攞文孔」/「鴦銘孔」，「图纸」「公差」「交期」
    # 出来是「陶纸」「工叉」「胶期」。这几条和上面的中文条目同一个道理——
    # 错的写法在车间语境里不可能是别的意思，才敢盲替。
    ("鸯铭孔", "螺纹孔"),
    ("鸯名孔", "螺纹孔"),
    ("攞文孔", "螺纹孔"),
    ("罗问孔", "螺纹孔"),
    ("陶纸", "图纸"),
    ("工叉", "公差"),
    ("胶期", "交期"),
)


def fix_terms(text):
    """把 ASR 的高频同音字错纠回车间术语。

    手写映射而不是让 MT 兜：MT 也会跟着错（实测「鸯文孔」被译成「英文孔」），
    而且错字会进字幕。这里改的是原文，字幕和译文就都对了。
    """
    for bad, good in TERM_FIX:
        if bad in text:
            text = text.replace(bad, good)
    return text

# 同传的口径：短句、口语、宁可直译也不要加解释。
# 最后一句是容错：ASR 必然带同音字错误（是/试、供/工），让模型按语义纠回来，
# 而不是照着错字硬译成荒谬的英文。
MT_SYSTEM = (
    "You are a professional simultaneous interpreter on a factory floor. "
    "Translate the user's text from {src} to {dst}. "
    "Output ONLY the translation — no quotes, no pinyin, no notes, no explanations. "
    "Keep technical identifiers (drawing numbers, part numbers, standards, brand names) "
    "unchanged. Write spoken, concise sentences suitable for text-to-speech. "
    "The text comes from speech recognition and may contain homophone errors; "
    "translate the intended meaning, never a nonsensical literal reading."
)


# ---------------------------------------------------------------- 工具

def s16_bytes(frame):
    """取一帧 s16 PCM 的**有效**字节。

    🔴 不能用 `bytes(frame.planes[0])`：PyAV 的 plane 缓冲按 64 字节对齐，
    fltp→s16 这类转换会多给你一截填充（实测 368 样本的帧取回 416 样本的
    字节，832 而不是 736），填充里是上一块缓冲的残留。

    这个 bug 的后果不是"差几个样本"：拼进下行音频后
      - 每 23 ms 就夹进 2.9 ms 噪声 → 听感是持续的沙沙/嗡嗡；
      - 整段被拉长 24%（3.624 s → 4.482 s）→ 语速拖慢、音调下坠。
    2026-11-29 定位：中文（edge→MP3）明显，英文（piper 直接 s16）几乎看不出来，
    所以之前一直以为是"中文音色不行"。
    """
    need = frame.samples * frame.layout.nb_channels * 2
    return bytes(frame.planes[0])[:need]


def wrap_wav(pcm, sr=SR, channels=1, bits=16):
    return (
        b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, channels, sr,
                      sr * channels * bits // 8, channels * bits // 8, bits)
        + b"data" + struct.pack("<I", len(pcm))
    ) + pcm


def pcm_rms(pcm):
    """16 bit 单声道 RMS，用来判静音与兜底过滤空段。"""
    if not pcm:
        return 0.0
    n = len(pcm) // 2
    if n == 0:
        return 0.0
    total = 0
    for (v,) in struct.iter_unpack("<h", pcm[: n * 2]):
        total += v * v
    return (total / n) ** 0.5


def split_frames(pcm):
    """切成 40 ms 帧；末帧补零，保证每帧等长（设备按固定长度播）。"""
    frames = []
    for off in range(0, len(pcm), FRAME_BYTES):
        chunk = pcm[off:off + FRAME_BYTES]
        if len(chunk) < FRAME_BYTES:
            chunk = chunk + b"\x00" * (FRAME_BYTES - len(chunk))
        frames.append(chunk)
    return frames


def resample_to_16k(pcm, src_rate, channels=1):
    """piper 出 22.05 kHz，设备只吃 16 kHz。"""
    if src_rate == SR and channels == 1:
        return pcm
    layout = "mono" if channels == 1 else "stereo"
    frame = av.AudioFrame(format="s16", layout=layout,
                          samples=len(pcm) // 2 // channels)
    frame.sample_rate = src_rate
    frame.planes[0].update(pcm)
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
    out = bytearray()
    for rframe in resampler.resample(frame):
        out.extend(s16_bytes(rframe))
    for rframe in resampler.resample(None):
        out.extend(s16_bytes(rframe))
    return bytes(out)


def mp3_to_pcm16k(mp3):
    """MP3 → 16 kHz 单声道 s16。用 PyAV 自带解码器，不依赖系统 ffmpeg。"""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
    out = bytearray()
    with av.open(io.BytesIO(mp3), mode="r") as container:
        for frame in container.decode(audio=0):
            for rframe in resampler.resample(frame):
                out.extend(s16_bytes(rframe))
        for rframe in resampler.resample(None):
            out.extend(s16_bytes(rframe))
    return bytes(out)


# ---------------------------------------------------------------- ASR

class AsrClient:
    def __init__(self, url=ASR_URL, url_hi=ASR_URL_HI):
        self.url = url
        # 不给就退回同一个端点，行为与从前完全一致（不会因为配漏了个地址就崩）
        self.url_hi = url_hi or url
        # whisper 对普通话经常输出繁体（"這個間的交期"）。翻译不在乎，但屏显在乎，
        # 所以统一转简体。t2s 是纯映射表，一句话不到 1 ms。
        self._t2s = None

    def _simplify(self, text):
        if self._t2s is None:
            try:
                from opencc import OpenCC

                self._t2s = OpenCC("t2s")
            except Exception:
                self._t2s = False
        return self._t2s.convert(text) if self._t2s else text

    def _cloud(self, pcm, lang_hint, prompt):
        """云端转写。DeepSeek 和 OpenAI 兼容两种，请求体差别只在多几个字段。

        一段最长 7 s（max-segment-frames 兜底），离云端 120 s / 8 MiB 的上限
        还差一个量级，所以不需要分段重传。
        """
        t0 = time.monotonic()
        fields = []
        if ASR_PROVIDER == "openai":
            if ASR_MODEL:
                fields.append(("model", ASR_MODEL))
            # whisper 系只认这几种语言码；yue 不在其中，交给它自己判
            if lang_hint in ("zh", "ja", "en"):
                fields.append(("language", lang_hint))
            # 术语表在云端同样能压字错率，别因为换后端就丢掉
            if prompt:
                fields.append(("prompt", prompt))
            fields.append(("response_format", "json"))

        boundary = "----mosaicoasr"
        body = b""
        for name, value in fields:
            body += (f'--{boundary}\r\nContent-Disposition: form-data; '
                     f'name="{name}"\r\n\r\n{value}\r\n').encode()
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                 f'filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode()
        body += wrap_wav(pcm) + f"\r\n--{boundary}--\r\n".encode()

        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        if ASR_KEY:
            headers["Authorization"] = "Bearer " + ASR_KEY
        req = urllib.request.Request(self.url, data=body, headers=headers)
        duration = len(pcm) / (SR * 2)

        # 云端是网络依赖，超时/抖动比本地常见得多。**不能让它把会话带走**：
        # 丢一句的时间远小于断一次连接重连的代价，所以这里吞掉异常，
        # 用 dropped= 把原因带回段日志。
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
        except Exception as exc:
            print(f"cloud asr failed: {type(exc).__name__}: {exc}", flush=True)
            return {"text": "", "lang": lang_hint, "detected": "", "prob": 1.0,
                    "detect_ms": 0.0, "duration": duration,
                    "dropped": f"asr_error:{type(exc).__name__}", "no_speech": 0.0,
                    "ms": (time.monotonic() - t0) * 1000}

        ms = (time.monotonic() - t0) * 1000
        text = (data.get("text") or "").strip()
        # DeepSeek 不返回判定语种；双向模式靠字形猜，单向模式直接用固定值
        detected = _detect_script(text)
        lang = lang_hint if lang_hint != "auto" else (detected or "auto")
        text, dropped = _cloud_guard(text, lang, duration)
        if dropped:
            text = ""
        elif lang == "zh" and text:
            text = self._simplify(text)
        return {"text": text, "lang": lang, "detected": detected,
                "prob": 0.9 if detected else 0.0, "detect_ms": 0.0,
                "duration": duration, "dropped": dropped, "no_speech": 0.0, "ms": ms}

    def transcribe(self, pcm, lang_hint="auto", prompt="", hint="", prompt_lang="zh",
                   prompts=None, hi=False):
        """lang_hint='auto' 时由服务端先用 tiny 判语言，再用 small 显式转写。

        hint 只在判定置信度太低（极短句/噪声）时兜底，一般填上一句的语言。
        prompts={语言码: 提示词} 给双向多语言用：事前不知道这句是哪种语言，所以
        整张表一起发，服务端判完语言再挑对应那份。加日语后必须有这条路——早先
        固定只发中文提示词，是靠"判出别的语言就丢掉"兜住的，日语永远挂不上自己
        的提示词，实测「公差」会被听成「考察」。

        hi=True 改用高精度端点（medium）。只在**源语言确定为粤语**时用，
        中/日/英一律走 small：那边 medium 换来的 1.7 个百分点不值 2 s 延迟。
        """
        url = self.url_hi if hi else self.url
        if ASR_PROVIDER != "local":
            # 云端不分 small/medium，hi 参数对它没有意义
            return self._cloud(pcm, lang_hint, prompt)
        t0 = time.monotonic()
        boundary = "----mosaicoasr"
        head = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="language"\r\n\r\n'
            f'{lang_hint}\r\n'
            + (f'--{boundary}\r\nContent-Disposition: form-data; '
               f'name="initial_prompt"\r\n\r\n{prompt}\r\n' if prompt else "")
            + (f'--{boundary}\r\nContent-Disposition: form-data; '
               f'name="prompts"\r\n\r\n{json.dumps(prompts, ensure_ascii=False)}\r\n'
               if prompts else "")
            + f'--{boundary}\r\nContent-Disposition: form-data; '
              f'name="prompt_lang"\r\n\r\n{prompt_lang}\r\n'
            + (f'--{boundary}\r\nContent-Disposition: form-data; '
               f'name="hint"\r\n\r\n{hint}\r\n' if hint else "")
            + f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
              f'filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'
        ).encode()
        body = head + wrap_wav(pcm) + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
        ms = (time.monotonic() - t0) * 1000
        text = (data.get("text") or "").strip()
        lang = data.get("language") or lang_hint
        if lang == "zh" and text:
            text = self._simplify(text)
        return {
            "text": text,
            "lang": lang,
            "detected": data.get("detected", ""),
            "prob": data.get("prob", 1.0),
            "detect_ms": data.get("detect_ms", 0.0),
            "duration": data.get("duration", 0.0),
            # 幻觉护栏：服务端判这段是背稿/噪声时会清空 text 并给出原因。
            # 这里原样带上去，让中继的段日志能解释"为什么这句没播"。
            "dropped": data.get("dropped", ""),
            "no_speech": data.get("no_speech", 0.0),
            "ms": ms,
        }


# ---------------------------------------------------------------- MT

class Translator:
    def __init__(self, url=None, model=None, key=None):
        # 三个都留 None：默认值在 import 时就算好，会让"切换后端"必须重启进程且
        # 无法测试。这里每次构造时再解析，环境变量改了立刻生效。
        auto_url, auto_model, auto_key = mt_endpoint()
        self.url = url or auto_url
        self.model = model or auto_model
        self.key = auto_key if key is None else key
        # 官方模式没 key 是配置错误，早报比 401 之后再猜好得多。
        if MT_MODE == "official" and url is None and not self.key:
            raise RuntimeError(
                "MOSAICO_MT_MODE=official 但没有找到 API key："
                "设 MOSAICO_MT_KEY，或写进 relay/mt_secret.local / ~/.mosaico/mt_key")

    def translate(self, text, src_lang, dst_lang):
        body = {
            "model": self.model,
            "messages": [
                {"role": "system",
                 "content": MT_SYSTEM.format(src=LANG_NAME.get(src_lang, src_lang),
                                             dst=LANG_NAME.get(dst_lang, dst_lang))},
                {"role": "user", "content": text},
            ],
            "temperature": 0,
            "max_tokens": 256,
            "stream": False,
        }
        # chat_template_kwargs 是本机 TensorFold 的私有开关；官方 API 不认它，
        # 带上会被判成非法字段，所以只在本地后端里加。
        if MT_MODE != "official" and self.url == MT_LOCAL_URL:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        # DeepSeek 官方**默认开思考**（reasoning_effort=high）。同传场景下这是纯损失：
        # 2026-11-30 实测一句话 1523 ms（思考 310~396 字，输出 23→154 token），
        # 关掉后 707 ms、输出 23 token，译文质量没掉。
        if DS_MT_HOST in (self.url or ""):
            body["thinking"] = {"type": "enabled" if mt_thinking_wanted() else "disabled"}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        req = urllib.request.Request(
            self.url, data=json.dumps(body).encode(), headers=headers,
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
        ms = (time.monotonic() - t0) * 1000
        out = data["choices"][0]["message"]["content"].strip().strip('"').strip()
        return {"text": out, "ms": ms}


# ---------------------------------------------------------------- TTS

class FrameSplitter:
    """把任意长度的 PCM 攒成 40 ms 定长帧。

    流式 TTS 吐出来的块边界跟 40 ms 帧不对齐，必须留尾巴。
    最后不足一帧的补零——设备按定长帧播，短帧会被当成半帧丢。
    """

    def __init__(self):
        self.buf = bytearray()

    def feed(self, chunk):
        self.buf.extend(chunk)
        out = []
        while len(self.buf) >= FRAME_BYTES:
            out.append(bytes(self.buf[:FRAME_BYTES]))
            del self.buf[:FRAME_BYTES]
        return out

    def flush(self):
        if not self.buf:
            return []
        out = [bytes(self.buf) + b"\x00" * (FRAME_BYTES - len(self.buf))]
        self.buf.clear()
        return out


# ---- 把 piper 语言临时改到 edge（云端中继用）------------------------------
#
# 中继搬到弱 CPU 的云主机后，piper 的好处就没了：实测这台 2 核机器上
# 模型**加载 9.5 s**、合成约 1x 实时（2 s 音频要 2 s），而 edge 是 1.1 s 的
# 固定握手成本。piper 真正值钱的是"离线 + 快"，那要在自己的机器上才成立。
#
# 值：逗号分隔的语言码（"en"），或 all / 1 表示所有 piper 语言。
# 默认空 = 行为与从前一致，谁的机器谁决定。
TTS_FORCE_EDGE = {x.strip() for x in
                  os.environ.get("MOSAICO_TTS_FORCE_EDGE", "").split(",") if x.strip()}

# piper 语言被改到 edge 时用的音色。只列英文——其它语言本来就走 edge。
EDGE_FALLBACK = {"en": "en-US-AriaNeural"}


def tts_backend(lang):
    """返回 (backend, voice)。环境变量可以把 piper 语言临时改到 edge。"""
    backend, name = LANGS[lang]["tts"]
    force = lang in TTS_FORCE_EDGE or "all" in TTS_FORCE_EDGE or "1" in TTS_FORCE_EDGE
    if backend == "piper" and force and lang in EDGE_FALLBACK:
        return "edge", EDGE_FALLBACK[lang]
    return backend, name


class TtsEngine:
    """TTS：英文走 piper（快、离线、可懂），中文走 edge-tts（质量好但不稳）。

    piper 的中文音色 zh_CN-huayan-medium 实测不可用：把"交货日期"读成
    "叫货日器"，回灌 ASR 就对不上。英文音色 en_US-lessac-medium 反过来很好，
    回灌 ASR 一字不差。所以这里按语言选后端，而不是一刀切。

    2026-11-29 补：中文不改引擎，改"边合成边下发"。
    edge 的 1.1~1.5 s 是**微软侧连接握手**的固定成本，跟文本长短无关
    （2.5 s 音频 1479 ms、4 s 音频 1378 ms），换本地引擎反而更差：
    MeloTTS fp32 只要 452 ms，但术语读音不合格（螺纹孔→磨损孔、转速→转锁、
    垫片→银片，回灌 ASR 的 CER 20.1% vs edge 11.1%）。
    但它是**固定成本不是固定延迟**——首块 MP3 782 ms 就到，首帧 PCM 785 ms，
    而等全部收完再解码要 1156~1470 ms。所以增量解码能白捡 400~680 ms。
    """

    # 后端与音色都在 LANGS 里（`tts` 字段）。这里保留两个只读视图给评测脚本用，
    # 别在业务分支里再判 `lang == "zh"`——加了日语/粤语之后那种写法必漏。
    EDGE_VOICES = {k: v["tts"][1] for k, v in LANGS.items() if v["tts"][0] == "edge"}
    ZH_BACKEND = LANGS["zh"]["tts"][0]

    def __init__(self, voice_dir=VOICE_DIR):
        self.voice_dir = voice_dir
        self._voices = {}
        self._lock = threading.Lock()

    def _voice(self, lang):
        with self._lock:
            voice = self._voices.get(lang)
            if voice is None:
                backend, name = tts_backend(lang)
                if backend != "piper":
                    # 粤语/日语没有 piper 音色。硬回退只会读到不存在的 onnx，
                    # 不如让调用方看到明确错误，由 stream()/synthesize() 走 edge。
                    raise ValueError(f"no piper voice for language {lang!r}")
                # 延迟导入：只做 ASR/MT 的脚本（评测、单测）不该被迫装 piper
                from piper import PiperVoice

                voice = PiperVoice.load(f"{self.voice_dir}/{name}.onnx")
                self._voices[lang] = voice
            return voice

    def _piper(self, text, lang):
        voice = self._voice(lang)
        pcm = bytearray()
        rate = SR
        for chunk in voice.synthesize(text):
            pcm.extend(chunk.audio_int16_bytes)
            rate = chunk.sample_rate
        return resample_to_16k(bytes(pcm), rate)

    def _piper_stream(self, text, lang):
        """piper 本来就是分块合成的，逐块重采样直接吐，天然流式。"""
        voice = self._voice(lang)
        resampler = None
        for chunk in voice.synthesize(text):
            raw = chunk.audio_int16_bytes
            if not raw:
                continue
            if resampler is None:
                resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
            frame = av.AudioFrame(format="s16", layout="mono", samples=len(raw) // 2)
            frame.sample_rate = chunk.sample_rate
            frame.planes[0].update(raw)
            for rframe in resampler.resample(frame):
                out = s16_bytes(rframe)
                if out:
                    yield out
        if resampler is not None:
            for rframe in resampler.resample(None):
                out = s16_bytes(rframe)
                if out:
                    yield out

    def _edge(self, text, lang):
        import asyncio

        import edge_tts

        voice = tts_backend(lang)[1]

        async def run():
            buf = bytearray()
            async for chunk in edge_tts.Communicate(text, voice).stream():
                if chunk["type"] == "audio":
                    buf.extend(chunk["data"])
            return bytes(buf)

        return mp3_to_pcm16k(asyncio.run(run()))

    def _edge_stream(self, text, lang):
        """边收 MP3 边解码：第一帧 PCM 在 785 ms 就出来，不用等 1.4 s。

        edge_tts 是 async 库，而调用方是同步的句子线程，所以开一个 daemon 线程
        自己跑一个事件循环收流，主线程这边增量解码。队列不设上限，万一生成器
        被提前关掉，生产者线程也不会卡在 put 上变成僵尸。
        """
        import asyncio

        import edge_tts

        voice = tts_backend(lang)[1]
        q = queue.Queue()  # 不设上限：生成器被提前关掉时生产者不能卡死
        sentinel = object()

        def producer():
            async def pump():
                async for chunk in edge_tts.Communicate(text, voice).stream():
                    if chunk["type"] == "audio":
                        q.put(chunk["data"])

            try:
                asyncio.run(pump())
            except Exception as exc:  # 交给消费方决定要不要兜底
                q.put(exc)
            q.put(sentinel)

        threading.Thread(target=producer, daemon=True).start()

        codec = av.CodecContext.create("mp3", "r")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
        while True:
            item = q.get()
            if item is sentinel:
                break
            if isinstance(item, Exception):
                raise item
            for packet in codec.parse(item):
                for frame in codec.decode(packet):
                    for rframe in resampler.resample(frame):
                        out = s16_bytes(rframe)
                        if out:
                            yield out
        for rframe in resampler.resample(None):
            out = s16_bytes(rframe)
            if out:
                yield out

    def stream(self, text, lang):
        """按块产出 16 kHz 单声道 s16 PCM。首块可用即出声。"""
        if tts_backend(lang)[0] == "edge":
            got = False
            try:
                for chunk in self._edge_stream(text, lang):
                    got = True
                    yield chunk
                return
            except Exception as exc:
                print(f"edge-tts stream failed ({exc!r})", flush=True)
                if got:
                    # 已经发出去半句了，再拼一段 piper 会重复半句话，宁可就断这里
                    return
                print("falling back to piper", flush=True)
        # 走 edge 的语言（中文/日语/粤语，或云端被 MOSAICO_TTS_FORCE_EDGE 改过来的
        # 英文）大多没有 piper 音色，_piper_stream 会抛 ValueError。这里接住并
        # 只丢这一句，别让异常冒到会话层把整条链路带下去。
        try:
            yield from self._piper_stream(text, lang)
        except ValueError as exc:
            print(f"no piper fallback for {lang!r}: {exc}", flush=True)

    def synthesize(self, text, lang):
        t0 = time.monotonic()
        pcm = None
        if tts_backend(lang)[0] == "edge":
            try:
                pcm = self._edge(text, lang)
            except Exception as exc:  # 断网/微软侧抖动：退回本地 piper
                print(f"edge-tts failed ({exc!r}); falling back to piper", flush=True)
        if pcm is None:
            pcm = self._piper(text, lang)
        return {"pcm": pcm, "ms": (time.monotonic() - t0) * 1000,
                "total_ms": (time.monotonic() - t0) * 1000}


# ---------------------------------------------------------------- 编排

class Interpreter:
    """一段 PCM 进来，译文 PCM 出去。

    src_lang 三种取值：
      "zh" / "en"  单向硬定，ASR 不做判定（最快，1103 ms）
      "auto"       双向同传：说中文译英文、说英文译中文，自动切（每句多花约
                   200 ms 做 tiny 语言判定）

    auto 模式下绝不能只靠"粘性语言"省这 200 ms：英文音频一旦被按 zh 转写，
    实测 10.3 s 才出来，而且是乱码。判定是硬约束，宁可慢 0.2 s。
    """

    def __init__(self, pair=DEFAULT_PAIR, fixed_src=None, src_lang=None, dst_lang=None):
        """pair="zh:ja" 双向自动；fixed_src 给定则只做单向。

        兼容旧的 `Interpreter("auto", "en")` / `Interpreter("zh", "en")` 写法：
        src_lang 传 "auto" 就当双向，其余按单向处理。
        """
        if src_lang is not None or dst_lang is not None:
            pair = ("zh", dst_lang or "en") if (src_lang in (None, "auto")) else (src_lang, dst_lang or "en")
            fixed_src = None if src_lang in (None, "auto") else src_lang
        self.pair = parse_pair(pair) if isinstance(pair, str) else tuple(pair)
        # 单向语言对（普/粤）：说话方由 pair 的第一个位置写死，不靠文本猜。
        # 粤语按 zh 转写后会被归一化成普通话，文本特征判不出方向（见 langs.PAIRS 注释）。
        if fixed_src:
            self.fixed_src = fixed_src
        elif ONEWAY.get("%s:%s" % self.pair):
            self.fixed_src = self.pair[0]
        else:
            self.fixed_src = ""
        # 上一句的语言：只在判定置信度低时做兜底，不做主判据
        self.last_lang = self.fixed_src or self.pair[0]
        self.asr = AsrClient()
        self.mt = Translator()
        self.tts = TtsEngine()
        self._pair_lock = threading.Lock()

    @property
    def dual(self):
        return not self.fixed_src

    def set_pair(self, pair):
        """运行时换语言对。返回新的一对，非法输入抛 ValueError（调用方要接住）。"""
        new_pair = parse_pair(pair) if isinstance(pair, str) else tuple(pair)
        oneway = ONEWAY.get("%s:%s" % new_pair, False)
        with self._pair_lock:
            self.pair = new_pair
            # 换到单向对（普/粤）要跟着改方向，换回双向对要清掉，否则会一直
            # 卡在上一次的单向里，用户切回来发现方向不可切。
            self.fixed_src = new_pair[0] if oneway else ""
            self.last_lang = self.fixed_src or new_pair[0]
        return new_pair

    def target_for(self, src_lang):
        """这句话该译成哪种语言：语言对里"另一种"。

        src 不在语言对里（比如中日模式下有人说了英文）就译成"对方"的语言，
        也就是 pair[1]，别把整句吞掉。
        """
        a, b = self.pair
        if src_lang == a:
            return b
        if src_lang == b:
            return a
        return b

    def _refine_src(self, src_lang, text):
        """普通话/粤语这一对分不出方向：whisper 把两种话都写成 zh。

        只能看文本特征——粤语口语转写出来会留下「嘅咗唔冇喺哋」这类字，普通话
        基本不会用。命中就判成粤语，否则按普通话。语言对里没有 yue 时原样返回。
        """
        if "yue" not in self.pair or src_lang != "zh":
            return src_lang
        hint = LANGS["yue"].get("yue_hint") or ()
        if any(ch in text for ch in hint):
            return "yue"
        return "zh"

    def run(self, pcm, emit=None, on_audio=None):
        """跑完整条链，返回统计。

        emit(kind, payload)     往设备推事件（asr/mt），MT 一出来就推，不等 TTS
        on_audio(frame_bytes)   流式下发音频帧；不传就退回"整段合成再返回 frames"
        """
        t_start = time.monotonic()
        if self.dual:
            # 双向模式下**事前不知道**这句是哪种语言，所以把语言对里每个语言的
            # 提示词一起发过去，由服务端判定完语言再挑对应那份。早先固定只发中文
            # 提示词是靠"判出别的语言就丢掉"兜住，加日语后那样就永远挂不上日语
            # 提示词，实测「公差」会被听成「考察」。
            prompts = {}
            for code in self.pair:
                # 值可以为空串，但**键必须齐**：服务端拿 prompts 的键当语言检测
                # 的白名单（语言对限定了范围，检测不该判到对外的语言）。
                # 2026-11-30 实测：只放有提示词的那种语言时，中英会话里一句
                # 「我爱你」被判成日语，吐出「おはようございます」。
                prompts[LANGS[code]["asr"]] = ASR_PROMPT.get(code, "")
            asr = self.asr.transcribe(pcm, "auto", prompts=prompts,
                                      hint=self.last_lang)
        else:
            # prompt_lang 必须跟着 fixed_src 走：服务端只有 `language == prompt_lang`
            # 才会采用 initial_prompt，而它默认是 "zh"。不传的话，"固定语言但不是
            # 中文"的单向会话等于从来没挂过提示词。2026-11-30 端到端实测踩到：
            # 日语长句走这条路时提示词没生效，「納期」听成「濃厚」。
            # 目前单向只有 zh:yue / yue:zh 两档（ASR 侧分别是 zh / yue→zh），
            # 恰好都落在默认值上，所以这个坑一直没露头。
            asr = self.asr.transcribe(pcm, LANGS[self.fixed_src]["asr"],
                                      ASR_PROMPT.get(self.fixed_src, ""),
                                      prompt_lang=LANGS[self.fixed_src]["asr"],
                                      hi=self.fixed_src in ASR_HI_SRC)
        src_text = asr["text"]
        if not src_text:
            if emit:
                emit("asr", {"text": "", "ms": round(asr["ms"]), "empty": True,
                             "dropped": asr.get("dropped", ""),
                             "no_speech": asr.get("no_speech", 0.0)})
            return None
        src_text = fix_terms(src_text)

        if self.dual:
            src_lang = asr["lang"] or self.last_lang
            if src_lang == "auto":  # 服务端没判出来（老版本/判定模型缺失）
                src_lang = self.last_lang
            src_lang = self._refine_src(src_lang, src_text)
        else:
            src_lang = self.fixed_src

        switched = False
        if self.dual:
            if src_lang != self.last_lang:
                switched = True
                print(f"lang switch: {self.last_lang} -> {src_lang} "
                      f"(p={asr.get('prob', 0):.2f}, detect={asr.get('detect_ms', 0):.0f} ms)",
                      flush=True)
            self.last_lang = src_lang
        dst_lang = self.target_for(src_lang)

        if emit:
            emit("asr", {"text": src_text[:120], "ms": round(asr["ms"]),
                         "lang": src_lang, "switched": switched})

        mt = self.mt.translate(src_text, src_lang, dst_lang)
        dst_text = mt["text"]
        if not dst_text:
            if emit:
                emit("mt", {"src": src_text, "dst": "", "ms": round(mt["ms"])})
            return None

        # 字幕在 TTS 之前就推出去：TTS 是整条链里最慢的一段（中文 edge 1.3 s
        # 的固定成本），等它合成完才上屏，用户会觉得"半天没反应"。
        # 先出字再出声，观感差别很大。
        if emit:
            emit("mt", {
                "src": src_text[:120], "dst": dst_text[:120],
                "from": src_lang, "to": dst_lang,
                "asr_ms": round(asr["ms"]), "mt_ms": round(mt["ms"]),
            })

        t_tts0 = time.monotonic()
        frames = None
        pcm_bytes = 0
        first_audio_ms = 0.0
        if on_audio is None:
            tts = self.tts.synthesize(dst_text, dst_lang)
            pcm_bytes = len(tts["pcm"])
            frames = split_frames(tts["pcm"])
        else:
            splitter = FrameSplitter()

            def push(chunk):
                nonlocal pcm_bytes, first_audio_ms
                pcm_bytes += len(chunk)
                for fr in splitter.feed(chunk):
                    if not first_audio_ms:
                        first_audio_ms = (time.monotonic() - t_tts0) * 1000
                    on_audio(fr)

            try:
                for chunk in self.tts.stream(dst_text, dst_lang):
                    push(chunk)
            except Exception as exc:
                print(f"tts stream failed: {exc!r}", flush=True)
            if pcm_bytes == 0:
                # 流式一个字都没出来（断网/微软侧 5xx）：退回整段合成，一句不能哑
                push(self.tts.synthesize(dst_text, dst_lang)["pcm"])
            for fr in splitter.flush():
                on_audio(fr)
        tts_ms = (time.monotonic() - t_tts0) * 1000

        total = (time.monotonic() - t_start) * 1000
        return {
            "src_text": src_text,
            "dst_text": dst_text,
            "src_lang": src_lang,
            "dst_lang": dst_lang,
            "frames": frames,
            "audio_s": pcm_bytes / 2 / SR,
            "asr_ms": asr["ms"],
            "detect_ms": asr.get("detect_ms", 0.0),
            "lang_prob": asr.get("prob", 1.0),
            "switched": switched,
            "mt_ms": mt["ms"],
            "tts_ms": tts_ms,
            "first_audio_ms": first_audio_ms,
            "total_ms": total,
        }
