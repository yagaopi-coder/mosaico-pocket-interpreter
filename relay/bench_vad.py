"""造一段"车间底噪 + 两句话"的音频，回归断句滞回。

背景噪声刻意做成**逐帧波动 0.8~1.5 倍**：真实车间的空调/风扇/远处机床就是
这样，也正是这个波动把旧代码的静音计数一帧一帧清零的。纯恒定噪声测不出来。

用法：
    python3 relay/bench_vad.py /tmp/vad_test.wav
    python3 relay/relay_client_test.py --wav /tmp/vad_test.wav

2026-11-30 的对照结果（10.47 s，两句）：
    旧（滞回方向反了）：只切出 1 段 3.32 s，第二句根本没进 ASR
    新：               切出 2 段（2.32 s cut=silence / 1.68 s cut=gate），两句都译了
"""
import asyncio
import io
import sys
import wave

import av
import edge_tts
import numpy as np

from relay_pipeline import s16_bytes

SR = 16000
FRAME = 640  # 40 ms

SENTS = ["这个件的交期是下周五。", "公差超了零点零五毫米，要返工。"]


def synth(text):
    voice = "zh-CN-XiaoxiaoNeural"

    async def run():
        buf = bytearray()
        async for ch in edge_tts.Communicate(text, voice).stream():
            if ch["type"] == "audio":
                buf.extend(ch["data"])
        return bytes(buf)

    mp3 = asyncio.run(run())
    rs = av.AudioResampler(format="s16", layout="mono", rate=SR)
    out = bytearray()
    with av.open(io.BytesIO(mp3), mode="r") as c:
        for f in c.decode(audio=0):
            for rf in rs.resample(f):
                out.extend(s16_bytes(rf))
        for rf in rs.resample(None):
            out.extend(s16_bytes(rf))
    return np.frombuffer(bytes(out), dtype=np.int16).astype(np.float32)


def noise(seconds, rms=80.0, seed=7):
    """逐帧幅度随机波动的底噪，rms 约等于 rms。"""
    rng = np.random.default_rng(seed)
    nframes = int(seconds * SR / FRAME)
    chunks = []
    for _ in range(nframes):
        # 每帧自己一个系数：这正是旧代码被清零的原因
        amp = rms * np.sqrt(3) * rng.uniform(0.8, 1.5)
        chunks.append(rng.uniform(-amp, amp, FRAME).astype(np.float32))
    return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


parts = [noise(1.2)]
for s in SENTS:
    parts.append(synth(s))
    parts.append(noise(1.6))
pcm = np.clip(np.concatenate(parts), -32768, 32767).astype(np.int16)

out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/vad_test.wav"
with wave.open(out, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print(f"wrote {out}: {len(pcm) / SR:.2f}s, peak={int(np.abs(pcm).max())}")
