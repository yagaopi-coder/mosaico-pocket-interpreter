# -*- coding: utf-8 -*-
"""Mosaico 专用 ASR（faster-whisper，CPU int8）。

与 ERP 那个 :8900 的区别只有一处，但很关键：**不带固定 initial_prompt**。
ERP 版写死了 `initial_prompt="以下是普通话简体中文的ERP系统指令。"`，
实测会把英文语音往中文词上带（同传场景里中英混说是常态，必须干净）。

POST /asr   multipart: file=音频(wav|mp3|webm|flac)
                       language=zh|en|ja|auto
                       initial_prompt=...（仅在语言匹配 prompt_lang 时生效）
                       prompt_lang=zh（默认）
                       hint=zh（auto 模式下低置信度时的兜底语言）
GET  /health

language=auto 的实现（2026-11-29 定版）：
  先用 tiny 跑一遍 `detect_language`（实测 200~215 ms，zh/en 全对 p=0.997），
  拿到语言后再让 small **显式**转写。绝不能直接把 language=None 丢给 small：
    - `language=None` 每句多花 700 ms（1806 ms vs 1103 ms），因为它检测完还要
      重跑一遍解码；
    - 更致命的是猜错的代价——英文音频被按 zh 转写实测 10273 ms，输出还是
      `'他rowed hole is out of tolerance'` 这种乱码。
  所以"自动"必须是"廉价判定 + 显式转写"，而不是 whisper 自带的 auto。

环境变量：
  ASR_MODEL        转写模型（默认 small）
  ASR_DETECT_MODEL 判定模型（默认 tiny；设成空串可关闭，退回 whisper 自带 auto）
  ASR_DETECT_MIN   判定最低置信度（默认 0.5，低于此值用 hint 兜底）
"""

import json
import os
import pathlib
import re
import tempfile
import time
import wave

from fastapi import FastAPI, File, Form, UploadFile
from faster_whisper import WhisperModel

MODEL_SIZE = os.environ.get("ASR_MODEL", "small")
DETECT_MODEL = os.environ.get("ASR_DETECT_MODEL", "tiny")
DETECT_MIN = float(os.environ.get("ASR_DETECT_MIN", "0.5"))
# 解码线程数。实测（7 s 中文、int8、beam_size=1）：
#   默认(0) 1447 ms / 4 线程 1271 ms / 8 线程 1251 ms / 12 线程 2507 ms
# 12 反而崩一半——同机还在跑 TensorFold 和旧 ASR 容器，线程开满就互相抢。
# 所以封顶 8，不是越多越好。
CPU_THREADS = int(os.environ.get("ASR_CPU_THREADS", "8"))
# Silero VAD 前置过滤。中继自己已经做了断句和尾静音裁剪，这里再跑一遍 VAD
# 是重复劳动：实测同一段中文 vad=True 1521~1607 ms，vad=False 1299~1344 ms，
# 省 250 ms，**文本一字不差**（螺纹孔/件/返工都对）。留下开关，真在噪声里
# 出现幻觉再打开。
VAD_FILTER = os.environ.get("ASR_VAD", "0") not in ("", "0", "false", "False")
# 长段一律补跑 VAD。原因不是精度，是**防跑飞**：
#   seg0122（6.9 s，主要是噪声尾巴） plain 10621 ms / vad 1321 ms / no_repeat 1810 ms
#   seg0120（6.9 s）                 plain  1121 ms
#   seg0093（5.8 s 真人）            plain   972 ms / vad 1326 ms
# 也就是说：段一长，whisper 就有概率陷进重复循环，吐出四百多个 token、烧掉十几秒，
# 整条流水线跟着僵住——现场看到的"采集时间过长就开始念预置内容"就是这个。
# 短段开 VAD 要白花 250 ms，长段开 VAD 能把 10.6 s 压回 1.3 s，所以按段长分开。
VAD_LONG_S = float(os.environ.get("ASR_VAD_LONG", "5.0"))

app = FastAPI()
_model = None
_detect_model = None

# ---- 幻觉护栏 -------------------------------------------------------------
# 现场症状：设备会突然念出几句从来没说过的"预置内容"。录音落盘 + 离线复算
# 30 段真机音频后确认，那是 whisper 在**背稿**，不是固件提示音：
#
#   纯背稿（静音/噪声段）  no_speech_prob 0.76~0.94  '这批件的图号件号写在工艺卡上，'
#   真人说话              no_speech_prob 0.08~0.31  '打电话给王二。'
#   视频里的真人声        0.51~0.69                  '把好看的贴纸贴到上面。'
#   7 秒满段被硬切        0.60（唯一漏网的）         '这批件…'
#
# 所以 `no_speech_prob` 是最漂亮的判据：0.75 以上没有一个真人样本，全中。
# 它替代了原来那个 Silero VAD 的作用，还不用多花 250 ms。
NO_SPEECH_DROP = float(os.environ.get("ASR_NO_SPEECH", "0.78"))
# 只在语言白名单里判语言。曾经把噪声判成僧伽罗语(nn)再按 nn 转写，一段跑了
# **16.4 秒**，整条链路当场卡死。
ALLOWED_LANGS = tuple(x for x in os.environ.get("ASR_LANGS", "zh,en,ja").split(",") if x)
# 语言码归一。粤语必须按 zh 转写**不是**妥协，是正解：实测同一段粤语
#   language="yue" -> 12645 ms，输出 'This is.'
#   language="zh"  ->  1443 ms，输出 '这个图纸的公差要确认一下,交期是下个礼拜五。'
# 也就是 whisper 顺手把粤语写成了普通话书面语——"粤语说、普通话播"要的正是这个。
LANG_ALIAS = {"yue": "zh", "cmn": "zh", "zh-hk": "zh", "zh-tw": "zh"}
# whisper 在非语音上最常背的几句：视频尾板 + 字幕组。出现就直接丢。
HALLU_PHRASES = (
    "点赞", "订阅", "转发", "打赏", "明镜", "点点栏目", "请不吝",
    "谢谢观看", "感谢收看", "字幕由", "字幕提供", "amara", "subtitle",
)
# 满段（7 s 上限）判定：到这个长度还和提示词撞车，就是硬切掉的尾巴在背稿
LONG_SEG_S = float(os.environ.get("ASR_LONG_SEG", "6.0"))
# 与提示词连续相同的字数达到这个值就当背稿丢掉。
#
# 定 10 而不是 7：日语提示词必须给句子（词表对日语无效），而句子里必然包含
# 「主軸回転数と送り量」这种真实也会说的搭配。阈值 7 时，一句正常的
# 「主軸回転数と送り量を工程表どおりに設定します」被当成背稿丢掉了
# （2026-11-30 实测，真话被误杀）。中文词表回声的公共串是 11~13 字，10 仍抓得住。
PROMPT_ECHO_RUN = int(os.environ.get("ASR_PROMPT_ECHO_RUN", "10"))
# 公共串必须占输出的这个比例以上才算回声。
#
# 只看"撞了多长"是错的，它不管这段长串在整句里占多大份额。2026-12-01 实测：
#   ref  この図面の寸法は公差の範囲に入っていますが、タップ穴の位置が少しずれて
#        いるので、削り直してから検査に出してください。   （9.86 s 真话）
# 与提示词里的「削り直してから検査に出します」撞了 11 个字（阈值 10），
# 整句被判 prompt_echo 丢掉，接口返回 text="" —— 用户听到的就是"日语没翻译"。
# 但这 11 个字只占全句 20%：真话是在某个短语上和提示词重合，回声是**整段**在抄。
# 加上覆盖率后，中文词表回声（公共串 11~13 字 / 整句 12~16 字 = 0.8~1.0）照样拦得住。
PROMPT_ECHO_COVER = float(os.environ.get("ASR_PROMPT_ECHO_COVER", "0.5"))
# 术语堆判定：文本里 ≥85% 的字来自提示词术语、且命中 ≥3 个，判为回声。
# 用有标准答案的合成语音实测，真人说话的术语密度在 0.15~0.5 之间。
TERM_DENSITY = float(os.environ.get("ASR_TERM_DENSITY", "0.85"))
# 术语重复堆判据只在这个字数以内生效（真机那例 16 字，正常一句话 20 字以上
# 出现重复术语反而是合理的，比如「这个螺纹孔和那个螺纹孔」）
TERM_REPEAT_MAX = int(os.environ.get("ASR_TERM_REPEAT_MAX", "20"))
# 配合"术语重复"用的密度线。真人句里术语占比 0.35~0.5，术语堆 0.62 以上。
TERM_DENSITY_REP = float(os.environ.get("ASR_TERM_DENSITY_REP", "0.55"))


def get_model():
    global _model
    if _model is None:
        _model = WhisperModel(
            MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            download_root="/data",
            cpu_threads=CPU_THREADS,
        )
    return _model


def get_detect_model():
    """tiny 只用来判语言。单独一个实例，不跟 small 抢同一个对象。"""
    global _detect_model
    if _detect_model is None:
        if not DETECT_MODEL:
            return None
        _detect_model = WhisperModel(
            DETECT_MODEL,
            device="cpu",
            compute_type="int8",
            download_root="/data",
            cpu_threads=max(1, CPU_THREADS // 2),
        )
    return _detect_model


@app.on_event("startup")
def preload():
    get_model()
    get_detect_model()


@app.get("/health")
def health():
    return {
        "ok": True,
        "loaded": _model is not None,
        "model": MODEL_SIZE,
        "detect_model": DETECT_MODEL if _detect_model is not None else "",
        "cpu_threads": CPU_THREADS,
        "vad_filter": VAD_FILTER,
        "vad_long_s": VAD_LONG_S,
        "langs": list(ALLOWED_LANGS),
        "no_speech_drop": NO_SPEECH_DROP,
    }


def _detect(audio, hint, allowed=None):
    """返回 (语言, 置信度, 耗时毫秒)。判定失败就退回 hint，绝不抛异常。

    `allowed` 是**当前语言对**允许的 ASR 语言码。给定时以它为准，而不是全局
    ALLOWED_LANGS——2026-11-30 实测：中文对英文的会话里，一句「我爱你」被判成
    日语（`おはようございます`），因为全局白名单放行了 ja。语言对已经把可选
    范围收窄了，检测不该越界。
    """
    model = get_detect_model()
    if model is None:
        return None, 0.0, 0.0
    allow = tuple(allowed) if allowed else ALLOWED_LANGS
    t0 = time.monotonic()
    try:
        lang, prob, _ = model.detect_language(audio)
    except Exception:
        return None, 0.0, (time.monotonic() - t0) * 1000
    ms = (time.monotonic() - t0) * 1000
    lang = LANG_ALIAS.get(lang, lang)
    if lang not in allow:
        # 噪声/串音会被判成 nn(僧伽罗)、bo(藏)、ii(彝) 这类。按它去转写不光
        # 输出垃圾，还会把编码器拉进长循环——真机日志里见过 asr=16482 ms。
        # 再退一步：判出来的语言不在本语言对里，同样退回上一句的语言。
        return (hint or allow[0]), prob, ms
    if prob < DETECT_MIN and hint:
        # 极短句（"OK"）、纯噪声、两人同时说话时置信度会掉下来。
        # 这时沿用上一句的语言，比赌一个 0.3 的猜测稳。
        return hint, prob, ms
    return lang, prob, ms


def _script_ok(text):
    """文本用的字形是不是我们支持的那几种文字。

    只用来抓"语言判歪了/模型在乱编"（僧伽罗、藏文、彝文那种），不是做字符集
    洁癖。**假名必须在白名单里**——2026-11-30 这条判据把一整句日语判成乱码丢
    掉了（`drop='script'`），因为当时只放行了 U+4E00~U+9FFF，而平假名/片假名
    在 U+3040~U+30FF。以后再加语言先来这里加区间。
    """
    odd = 0
    for c in text:
        if c.isascii():
            continue
        o = ord(c)
        if (
            0x4E00 <= o <= 0x9FFF      # CJK 基本区
            or 0x3400 <= o <= 0x4DBF   # CJK 扩展 A
            or 0xF900 <= o <= 0xFAFF   # CJK 兼容
            or 0x3040 <= o <= 0x30FF   # 平假名 + 片假名（含 ー）
            or 0x3000 <= o <= 0x303F   # CJK 标点（、。「」『』々）
            or 0xFF00 <= o <= 0xFFEF   # 全角字母数字/标点
            or 0xAC00 <= o <= 0xD7AF   # 谚文（万一以后加韩语）
        ):
            continue
        odd += 1
    return odd <= max(2, len(text) * 0.15)


def _longest_run(a, b):
    """a、b 的最长连续公共子串长度（按字符）。

    用来抓"背提示词"：回声是把提示词原样抄回来，必然产生一长串完全相同的字；
    真人说话只会零星撞上几个术语，凑不出长串。
    """
    if not a or not b:
        return 0
    best = 0
    prev = [0] * (len(b) + 1)
    for ch in a:
        cur = [0] * (len(b) + 1)
        for j, bc in enumerate(b, 1):
            if ch == bc:
                v = prev[j - 1] + 1
                cur[j] = v
                if v > best:
                    best = v
        prev = cur
    return best


def _norm(s):
    """只留字母数字 —— 标点和空格会把公共串切断，比较前先统一去掉。"""
    return "".join(c for c in s if c.isalnum())


def _term_stats(text, prompt):
    """文本里有多大比例的字落在提示词术语上，以及命中了几个术语。

    用来抓"术语堆"式回声：模型没听到内容时会把词表里的词倒出来，比如
    「封门, 装备, 车床, 铣床, 车床, 铣床, 打磨」（2026-11-30 真机实测，
    原音频只有一句「我愛你」）。这种文本术语密度接近 1，而真人说话
    中间夹着动词和虚词，密度上不去。
    """
    terms = [t.strip() for t in re.split(r"[,，、;；]", prompt) if t.strip()]
    body = _norm(text)
    if not body or not terms:
        return 0.0, 0, 0
    hit = [t for t in terms if t in body]
    # 计入重复次数：术语堆是「车床, 铣床, 车床, 铣床」这样循环吐，
    # 真人重复说同一个术语时不会同时堆满这么高的占比。
    dens = sum(len(t) * body.count(t) for t in hit) / len(body)
    reps = max((body.count(t) for t in hit), default=0)
    return dens, len(hit), reps


def _lang_mismatch(text, language):
    """这门语言不该整句吐出别的文字。

    2026-12-01 实测：粤语一段 5 s 的「听日下昼三点前要出货，你哋执好啲纸箱…」，
    whisper small 直接吐成英文——`明天, 3 p.m., you have to take some painkillers,
    and check if there is any go to the毛刺.` `_script_ok` 抓不到它，因为那条
    判据对 ASCII 一律放过（`if c.isascii(): continue`），一整句英文等于没有任何
    越界字形。这种段播出去就是"设备说了没人说过的话"，是同传里最伤信任的失败。

    判据：非英文语言下，拉丁字母多于汉字/假名就算语言判歪了。留 6 个字的下限，
    免得「OK」「VMC850」这类正常夹杂被误杀。
    """
    if language in ("en", "", "auto", None):
        return False
    cjk = lat = 0
    for c in text:
        o = ord(c)
        if (0x4E00 <= o <= 0x9FFF       # 汉字
                or 0x3040 <= o <= 0x30FF  # 假名
                or 0xAC00 <= o <= 0xD7AF):  # 谚文
            cjk += 1
        elif c.isascii() and c.isalpha():
            lat += 1
    return (cjk + lat) >= 6 and lat > cjk


def _why_drop(text, prompt, max_ns, dur, language=None):
    """这段文本该不该整段丢掉，返回原因（空串=保留）。

    宁可丢掉一整段，也不能让设备念出一句谁都没说过的话——那是同传里最伤
    信任的失败模式：老板会以为设备在自作主张。
    """
    if not text:
        return ""
    if max_ns >= NO_SPEECH_DROP:
        return "no_speech"
    low = text.lower()
    for w in HALLU_PHRASES:
        if w in low:
            return "hallucination"
    if not _script_ok(text):
        return "script"
    if _lang_mismatch(text, language):
        return "lang_mismatch"
    # 背稿判定。**不能靠 no_speech_prob**：2026-11-30 用 25 段真实录音实测，
    # 挂了提示词的无语音段 no_speech_prob 是 0.00（提示词把模型带得"确信有语音"），
    # 原来那条 `dur>=6 且 ns>=0.45` 的条件一段都没拦住。改用公共子串：
    # 回声会把提示词原样抄回来，连续撞 PROMPT_ECHO_RUN 个字；真人说话撞不出这么长。
    if prompt:
        body = _norm(text)
        run = _longest_run(body, _norm(prompt))
        if run >= PROMPT_ECHO_RUN and run >= PROMPT_ECHO_COVER * len(body):
            return "prompt_echo"
        # 术语堆：词序被打乱时公共子串抓不到（「车床, 铣床, 车床, 铣床」最长只连
        # 2 个字），但密度会露馅。留着长度下限，免得「焊接」「打磨」这种两三个字
        # 的正常短句被误判。
        dens, cnt, reps = _term_stats(text, prompt)
        if dens >= TERM_DENSITY and cnt >= 3 and len(body) >= 10:
            return "prompt_echo"
        # 术语被**重复**倒出来：模型没听到内容时会把词表里的词循环吐，
        # 真机那例是「封门, 装备, 车床, 铣床, 车床, 铣床, 打磨」——车床、铣床各两次。
        # 光看"重复"不够：真人说「这个螺纹孔和那个螺纹孔都要返工」也重复，
        # 但那种句子术语占比只有 0.5，术语堆能到 0.62。
        if (reps >= 2 and cnt >= 3 and dens >= TERM_DENSITY_REP
                and len(body) <= TERM_REPEAT_MAX):
            return "prompt_echo"
    return ""


@app.post("/asr")
async def asr(
    file: UploadFile = File(...),
    language: str = Form("zh"),
    initial_prompt: str = Form(""),
    prompt_lang: str = Form("zh"),
    hint: str = Form(""),
    prompts: str = Form(""),
):
    suffix = pathlib.Path(file.filename or "a.wav").suffix or ".wav"
    data = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(data)
        path = f.name
    try:
        auto = language in ("auto", "")
        detect_ms = 0.0
        prob = 1.0
        detected = ""
        audio = None
        text = ""
        drop = ""
        max_ns = 0.0
        # prompts 的键就是当前语言对的 ASR 语言码（中继保证含齐，值可为空串），
        # 拿它当检测白名单：语言对已经限定范围了，检测不该判到对外的语言上去。
        pair_langs = ()
        if prompts:
            try:
                pair_langs = tuple(json.loads(prompts).keys())
            except Exception:
                pair_langs = ()

        if auto:
            # 先解码一次，判定和转写共用同一份数组，避免重复解码。
            from faster_whisper import decode_audio

            audio = decode_audio(path, sampling_rate=16000)
            guess, prob, detect_ms = _detect(audio, hint, allowed=pair_langs or None)
            if guess:
                detected = guess
                language = guess
            else:
                audio = None  # 没有判定模型：把 auto 原样交给 whisper

        # 领域提示词只对匹配的语言生效：挂错了会把别的语言硬拽过来。
        # 两种给法：
        #   initial_prompt + prompt_lang  老的单提示词（单向模式）
        #   prompts={语言码: 提示词}       双向多语言，判定完语言再挑对应那份
        prompt = ""
        if prompts:
            try:
                prompt = (json.loads(prompts) or {}).get(language, "") or ""
            except Exception:
                prompt = ""
        if not prompt and initial_prompt and language == prompt_lang:
            prompt = initial_prompt

        # 段长决定要不要补跑 VAD（防跑飞，见文件头的实测数据）。auto 模式下已经
        # 有解码好的数组，直接数样本；非 auto 模式读一次 wav 头，比再解码便宜。
        if audio is not None:
            dur_s = len(audio) / 16000.0
        else:
            try:
                with wave.open(path) as wf:
                    dur_s = wf.getnframes() / float(wf.getframerate() or 16000)
            except Exception:
                dur_s = 0.0
        use_vad = VAD_FILTER or dur_s >= VAD_LONG_S

        # condition_on_previous_text=False：断句之间不互相"提词"，
        # 否则上一句的猜测会被带进下一句，同传里表现为越译越离谱。
        segments, info = get_model().transcribe(
            audio if audio is not None else path,
            language=None if language in ("auto", "") else language,
            vad_filter=use_vad,
            beam_size=1,
            condition_on_previous_text=False,
            without_timestamps=True,
            initial_prompt=prompt or None,
        )
        # segments 是生成器，必须在循环里把 no_speech_prob 一起收走——
        # 它是判"这段到底有没有人说话"的唯一可靠信号（见文件头那张表）。
        parts = []
        max_ns = 0.0
        for seg in segments:
            parts.append(seg.text)
            max_ns = max(max_ns, seg.no_speech_prob)
        text = "".join(parts).strip()
        drop = _why_drop(text, prompt, max_ns, info.duration, language)
        if drop:
            text = ""
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return {
        "text": text,
        "language": info.language,
        "detected": detected,
        "prob": round(prob, 3),
        "detect_ms": round(detect_ms),
        "duration": round(info.duration, 2),
        "no_speech": round(max_ns, 3),
        "dropped": drop,
    }
