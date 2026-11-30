#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""中继的本地配置（首次运行向导写出来的那一份）。

设计目标是**不动现有部署**：先写进 os.environ，再让 `relay_pipeline` 按原来的
方式读环境变量。顺序固定为

    命令行参数 / 已显式设置的环境变量  >  ~/.mosaico/config.json  >  代码里的默认值

所以老用法（`export MOSAICO_MT_MODE=official`、`relay/mt_secret.local`）照样生效，
配了文件的人也不用记环境变量名。

配置文件放在用户目录，**不是仓库里**：密钥写在仓库目录里，早晚会被
`git add -A` 或者打包带出去。这里给 0600（Windows 上 chmod 只能管住 ACL 的一部分，
但至少不会是 world-readable）。
"""

from __future__ import annotations

import json
import os
import pathlib
import tempfile

SCHEMA = "mosaico-relay/config/1"

# 两种翻译后端。mode 决定这份 endpoint 填到哪一组环境变量上，
# 而 url/model/key 只有一份——用户不需要理解"本地那套"和"官方那套"的区别。
#
# 2026-11-30 起默认是官方（DeepSeek）：翻译和识别共用一把 key，装上就能用，
# 不必先在中继这台机器上架一个模型。本地/自建成了"高级"里的选项。
MODE_LOCAL = "local"          # 自建 OpenAI 兼容端点（vLLM / SGLang / 公司网关）
MODE_OFFICIAL = "official"    # DeepSeek 官方 API

# 官方后端的预设值，向导选「DeepSeek 官方」时直接填进去。
OFFICIAL_PRESET = {
    "mode": MODE_OFFICIAL,
    "url": "https://api.deepseek.com/v1/chat/completions",
    # ⚠️ deepseek-chat / deepseek-reasoner 已经在 2026-07-24 下线并从模型列表移除，
    # 现在只有 deepseek-flash 和 deepseek-v4-pro。写旧名字会 400。
    "model": "deepseek-flash",
    "key": "",
}

# 自建端点的预设值——只有用户在「高级」里显式选了自定义端点才会用到。
# 指向本机 TensorFold（168:8888 那套）；换 vLLM/SGLang/公司网关改这一份就行。
CUSTOM_PRESET = {
    "mode": MODE_LOCAL,
    "url": "http://127.0.0.1:8888/v1/chat/completions",
    "model": "Qwen3.8-Flash-Next",
    "key": "",
}

DEFAULTS = {
    "schema": SCHEMA,
    "mt": dict(OFFICIAL_PRESET),
    "asr": {
        # deepseek = 用同一个 DeepSeek key 调官方 ASR（默认，¥0.39/小时，不用装模型）
        # local    = 自己跑 relay/asr_server.py（离线，得装 faster-whisper，能吃术语表）
        # openai   = 任何 OpenAI 兼容的 /audio/transcriptions（Groq、硅基流动、OpenAI）
        "provider": "deepseek",
        "url": "https://api.deepseek.com/v1/tools/asr",
        "model": "",
        "key": "",
    },
}


# 语音识别的预设。key 留空表示"沿用翻译那把"（DeepSeek 是同账号同一个 key）。
# 顺序就是向导里的显示顺序：DeepSeek 排第一，因为它不用装任何东西，
# 折后 ¥0.39/小时（1 小时音频 ≈ 3 毛 9），比自己养一个 whisper 容器省事。
ASR_PRESETS = {
    "deepseek": {
        "label": "DeepSeek 官方（用上面那把 key，¥0.39/小时，推荐）",
        "provider": "deepseek",
        "url": "https://api.deepseek.com/v1/tools/asr",
        "model": "",
    },
    "local": {
        "label": "本地模型（离线，不花钱，但得自己跑 asr_server）",
        "provider": "local",
        "url": "http://127.0.0.1:8902/asr",
        "model": "",
    },
    "groq": {
        "label": "Groq（whisper-large-v3-turbo，有免费额度）",
        "provider": "openai",
        "url": "https://api.groq.com/openai/v1/audio/transcriptions",
        "model": "whisper-large-v3-turbo",
    },
    "openai": {
        "label": "其他 OpenAI 兼容端点（硅基流动 / OpenAI / 自建）",
        "provider": "openai",
        "url": "",
        "model": "",
    },
}

# 向导按这个顺序排（dict 顺序在 3.7+ 是有序的，但显式写一份更耐改）
ASR_ORDER = tuple(ASR_PRESETS)


def config_path() -> pathlib.Path:
    """MOSAICO_CONFIG 可以指到别处（测试/多实例用）。"""
    override = os.environ.get("MOSAICO_CONFIG", "").strip()
    if override:
        return pathlib.Path(override).expanduser()
    return pathlib.Path.home() / ".mosaico" / "config.json"


def load() -> dict | None:
    """读配置文件；不存在或坏了都返回 None，不抛异常。

    坏文件不静默删除——用户可能手改错了，向导会重新写一份覆盖它。
    """
    path = config_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        return None
    return raw


def merged(cfg: dict | None = None) -> dict:
    """把读到的配置叠在默认值上，缺字段不会 KeyError。"""
    base = json.loads(json.dumps(DEFAULTS))  # 深拷贝
    cfg = cfg if cfg is not None else load()
    if not cfg:
        return base
    mt = cfg.get("mt") if isinstance(cfg.get("mt"), dict) else {}
    for field in ("mode", "url", "model", "key"):
        value = mt.get(field)
        if isinstance(value, str) and (value.strip() or field == "key"):
            base["mt"][field] = value.strip() if field != "key" else value
    asr = cfg.get("asr") if isinstance(cfg.get("asr"), dict) else {}
    for field in ("provider", "url", "model", "key"):
        value = asr.get(field)
        if isinstance(value, str) and (value.strip() or field == "key"):
            base["asr"][field] = value.strip() if field != "key" else value
    if base["asr"]["provider"] not in ("local", "deepseek", "openai"):
        # 认不出的值退回默认（DeepSeek），别退成 local —— 那台机器上
        # 大概率根本没跑 asr_server，退过去等于每句话都识别失败。
        base["asr"]["provider"] = DEFAULTS["asr"]["provider"]
    # DeepSeek 的 ASR 和翻译是同一个账号、同一把 key。用户只填一次就够了，
    # 这里把翻译那把接过去，省得同一个人填两遍还填漏。
    if base["asr"]["provider"] == "deepseek" and not base["asr"]["key"]:
        base["asr"]["key"] = base["mt"]["key"]
    if base["mt"]["mode"] not in (MODE_LOCAL, MODE_OFFICIAL):
        # 认不出的值退回默认（官方），别退成一个这台机器上未必存在的自建端点
        base["mt"]["mode"] = DEFAULTS["mt"]["mode"]
    return base


def save(cfg: dict) -> pathlib.Path:
    """原子写入 + 0600。返回写到的路径。

    Windows 上 os.chmod 只认只读位，文件会落成 0666 —— 这不是漏洞：配置住在
    `%USERPROFILE%\\.mosaico\\`，NTFS 给个人目录的 ACL 本来就只允许本人和
    Administrators 读。POSIX 上则是实打实的 0600。
    """
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(cfg, ensure_ascii=False, indent=2) + "\n"

    # 先写临时文件再换名：中途崩了不会留下半截 JSON，导致下次启动读不出配置。
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".config-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def is_configured() -> bool:
    return load() is not None


def bootstrap(cfg: dict | None = None) -> dict:
    """把配置灌进 os.environ，**不覆盖已经显式设好的变量**。

    必须在 `import relay_pipeline` 之前调用：那边的 URL/模型都是模块级常量，
    导入时就定型了。
    """
    cfg = merged(cfg)
    mt = cfg["mt"]
    pairs = (
        (("MOSAICO_MT_MODE", mt["mode"]),
         ("MOSAICO_MT_KEY", mt["key"]),
         ("MOSAICO_MT_URL", mt["url"]),
         ("MOSAICO_MT_LOCAL_MODEL", mt["model"]))
        if mt["mode"] == MODE_LOCAL else
        (("MOSAICO_MT_MODE", mt["mode"]),
         ("MOSAICO_MT_KEY", mt["key"]),
         ("MOSAICO_MT_OFFICIAL_URL", mt["url"]),
         ("MOSAICO_MT_OFFICIAL_MODEL", mt["model"]))
    )
    for name, value in pairs:
        if name in os.environ:      # 显式设置优先
            continue
        if value or name == "MOSAICO_MT_KEY":
            os.environ[name] = value
    asr_env = (
        ("MOSAICO_ASR_PROVIDER", cfg["asr"]["provider"]),
        ("MOSAICO_ASR_URL", cfg["asr"]["url"]),
        ("MOSAICO_ASR_MODEL", cfg["asr"]["model"]),
        ("MOSAICO_ASR_KEY", cfg["asr"]["key"]),
    )
    for name, value in asr_env:
        if name in os.environ:
            continue
        os.environ[name] = value
    return cfg


def describe(cfg: dict | None = None) -> str:
    """给启动日志用的一行摘要。**不含密钥内容**，只说有没有。"""
    cfg = merged(cfg)
    mt = cfg["mt"]
    asr = cfg["asr"]
    return (f"mode={mt['mode']} model={mt['model']} url={mt['url']} "
            f"key={'yes' if mt['key'] else 'no'} "
            f"asr={asr['provider']} {asr['url']} key={'yes' if asr['key'] else 'no'}")
