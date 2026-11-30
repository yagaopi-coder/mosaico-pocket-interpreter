# -*- coding: utf-8 -*-
"""语言注册表：加一门语言只动这一个文件。

从 relay_pipeline.py 里拆出来的原因有两个：
1. 中继的 echo 模式要在没装 av/piper 的机器上也能跑，而 relay_pipeline 顶层
   import av。语言表和这些重依赖没关系，不该被拖累。
2. 加语言时要改的东西应该集中在一处。2026-11-30 之前语言散在五个地方
   （VOICES / LANG_NAME / ASR_PROMPT / Interpreter.PAIR / TtsEngine 的 if），
   加一门要改五遍，漏一处就是运行时怪现象。

每门语言需要准备的东西：ASR 语言码 + 领域提示词、MT 显示名、TTS 后端与音色，
以及（如果这门语言在设备屏上要显示）对应的字形。
"""

# ---------------------------------------------------------------- 语言注册表
#
# 加一门语言只该动这一张表，别处不该再出现 `if lang == "zh"` 这种分支——2026-11-30
# 之前语言是散在五处的（VOICES / LANG_NAME / ASR_PROMPT / Interpreter.PAIR /
# TtsEngine 里的 if），加一门要改五遍，改漏一处就是运行时怪现象。
#
# 字段说明：
#   asr      送给 whisper 的语言码。**粤语是 "zh" 不是 "yue"**，见下面 LANGS["yue"]
#   name     给 MT 看的语言名（MT_SYSTEM 里的 {src}/{dst}）
#   label    日志和屏显用的短名
#   prompt   ASR 领域提示词；空串=不挂。小模型才吃得出领域词的好处（zh 实测
#            CER 19.2% → 8.9%），但挂错了会把别的语言硬拽过来，所以按语言分开
#   tts      后端 + 音色。piper 只有中英音色，日语/粤语没有 → 只能 edge
#   yue_hint 只有粤语用：ASR 出来的普通话文本里出现这些字，说明原话是粤语
LANGS = {
    "zh": {
        "asr": "zh",
        "name": "Simplified Chinese",
        "label": "中文",
        "tts": ("edge", "zh-CN-XiaoxiaoNeural"),
        # ⚠️ 必须是**术语词表**，不能是通顺的完整句子。
        # 2026-11-30 用 25 段真实录音实测：原来那份六句连贯的车间描述，在**没有人声**
        # 的段上会被原样背出来（20/25 段吐「这批件的图号件号写在工艺卡上」），而且
        # 这些段的 no_speech_prob 是 0.00——提示词把模型带得"确信有语音"，护栏失效。
        # 换成词表后，就算被回声也只是吐几个术语，不会形成一句谁都没说过的话。
        "prompt": (
            "龙门铣, 铣床, 车床, 磨床, 钻床, 加工中心, 主轴转速, 进给量, 切削参数, "
            "工艺卡, 刀片, 换刀, 夹具, 卡盘, 找正, 螺纹孔, 螺栓, 螺母, 垫片, 图纸, "
            "公差, 超差, 返工, 质检, 入库, 发货, 图号, 件号, 交期, 客户, 验货, "
            "倒角, 攻丝, 去毛刺, 外协, 热处理, 板厚, 折弯, 焊接, 打磨"
        ),
    },
    "en": {
        "asr": "en",
        "name": "English",
        "label": "English",
        "tts": ("piper", "en_US-lessac-medium"),
        # 英文方向必须留空：挂中文提示词会把英文硬拽成中文（ERP 那台踩过）
        "prompt": "",
    },
    "ja": {
        "asr": "ja",
        "name": "Japanese",
        "label": "日本語",
        "tts": ("edge", "ja-JP-NanamiNeural"),
        # 2026-11-30 实测：不挂提示词时「公差」会听成「考察」、「納期」听成「おき」，
        # 所以日语必须有自己的一份，不能借中文的（中日同形词太多，借了更乱）。
        # 日语是三种语言里唯一**必须给句子**的：纯术语词表对日语不管用，
        # 2026-11-30 实测词表版下「公差」照样被听成「考察」。所以用短句。
        #
        # ⚠️ 但句式必须**跟真实会说的话错开**：第一版写了「図面の公差を確認して
        # ください」，结果用户一说这句，就被"连续 7 字公共子串"判成背稿丢掉
        # （test_pairs 的日语样本当场 FAIL）。改成同义不同语序的表述，
        # 既保留「公差」这类词的上下文，又撞不上真实句子。
        #
        # 2026-11-30 追加**尾部名词并列**：只有 6 句时剩下的错全是词形——
        # 「外注」听成「外中」、「板厚」听成「板圧」、「倒角」听成「頭角」，
        # 这三个词在 6 句里一个都没出现。尾部补一串名词后：
        #     6 句       平均字错率 9.0%
        #     6 句+全量名词         3.4%
        #     6 句+精简名词         3.4%   ← 采用，短 32 字符效果一样
        #     精简名词+6 句         4.0%   （名词放前面会带歪「公差」→「交差」）
        #     纯名词     5.4% 且第二条崩（お送り量/高低表/チグ/新出し）——句式不能丢
        # 3.4% 已经优于 medium 的 7.3%，而 medium 要 3.5 s 且常驻占 900 MB+，
        # 会跟 Qwen3.8-Flash-Next 抢同一池统一内存，所以不值。
        "prompt": (
            "図面を見ながら寸法と公差を確かめます。"
            "タップ穴が図面どおりに開いているか見ます。"
            "来週の金曜日が納期です。"
            "削り直してから検査に出します。"
            "主軸回転数と送り量は工程表で決めます。"
            "治具とチャックは芯出ししてから使います。"
            # 尾部名词并列。名词表本身不是通顺句子，回声风险低于整句；
            # 但**必须跟在句子后面**，单独用会崩（见上面的实测）。
            "外注、板厚、倒角、組立、入荷、図番、数量、面取り、バリ取り、タップ、納期、今日中。"
        ),
    },
    "yue": {
        # 粤语**必须按 zh 转写**。同一段粤语音频实测：
        #   language="yue" -> 12645 ms，输出 'This is.'（等于不支持）
        #   language="zh"  ->  1443 ms，输出 '这个图纸的公差要确认一下,交期是下个礼拜五。'
        # whisper 顺手就把粤语写成了普通话书面语——"粤语说、普通话播"要的正是这个。
        "asr": "zh",
        # 目标方向要的是**口语粤语、简体字**：简体是为了设备字库能小一半，
        # 口语是为了 zh-HK 音色读起来自然（书面语会被读成新闻联播腔）。
        "name": "colloquial Cantonese written in Simplified Chinese characters",
        "label": "粵語",
        "tts": ("edge", "zh-HK-HiuMaanNeural"),
        "prompt": "",  # 复用 zh 的提示词（ASR 那边语言码也是 zh）
        "yue_hint": tuple("嘅咗唔冇喺哋乜嘢睇揾嗰啲佢咁噉嚟攞瞓"),
    },
}

# 粤语没有独立提示词，借用中文那份（ASR 语言码一样），但要在取用时明确指到 zh
for _k in ("yue",):
    LANGS[_k]["prompt_source"] = "zh"

# 兼容旧名字：评测脚本和 asr_server 的提示词都还按 {lang: prompt} 取
LANG_NAME = {k: v["name"] for k, v in LANGS.items()}
ASR_PROMPT = {k: (LANGS[v.get("prompt_source", k)]["prompt"]) for k, v in LANGS.items()}
VOICES = {k: v["tts"][1] for k, v in LANGS.items() if v["tts"][0] == "piper"}

# 支持的语言对。设备 UI 靠这份列表做菜单，所以顺序就是菜单顺序。
PAIRS = [
    {"id": "zh:en", "label": "中 ⇄ 英"},
    {"id": "zh:ja", "label": "中 ⇄ 日"},
    # 普/粤**必须单向**，不能靠猜。whisper 按 zh 转写粤语，会把粤语归一化成
    # 普通话书面语（「外面天气真正好」），文本里一个粤语字都没有，靠"有没有
    # 嘅咗唔"判断方向必然失效 —— 2026-11-30 线上实测：用户说粤语，被当成普通话，
    # 又翻回粤语播出去，等于没翻译。所以拆成两条单向，由用户在屏上明确选。
    {"id": "zh:yue", "label": "普 → 粤", "oneway": True},
    {"id": "yue:zh", "label": "粤 → 普", "oneway": True},
]
DEFAULT_PAIR = "zh:en"
# 单向语言对：第一个永远是"说话方"，不自动判方向。
ONEWAY = {p["id"]: bool(p.get("oneway")) for p in PAIRS}


def parse_pair(text):
    """'zh:ja' -> ('zh','ja')。顺序有意义：第一个是"我方"，第二个是"对方"。"""
    parts = [p.strip() for p in str(text).replace("/", ":").replace("-", ":").split(":") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"bad pair {text!r}, expect 'zh:ja'")
    a, b = parts
    for code in (a, b):
        if code not in LANGS:
            raise ValueError(f"unknown language {code!r}; known: {', '.join(LANGS)}")
    if a == b:
        raise ValueError("pair must be two different languages")
    return a, b
