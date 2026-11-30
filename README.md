# Mosaico Pocket Interpreter — Relay

Server-side program for the **随声译 / Pocket Interpreter** app for Mosaico.

The device (ESP32-S3) is a thin terminal: microphone, speaker, screen and Wi-Fi.
Everything that needs real compute happens here — voice activity detection,
sentence segmentation, speech recognition, machine translation and
text-to-speech. The device only streams 16 kHz PCM up and plays PCM back.

```
  ┌──────────────┐   16 kHz PCM, 40 ms/frame     ┌─────────────────┐
  │   device     │ ───────────────────────────▶  │  relay (this)   │
  │  mic + screen│                               │                 │
  │  speaker     │ ◀───────────────────────────  │  VAD / 断句     │
  └──────────────┘   16 kHz PCM, paced 40 ms     │  ASR → MT → TTS │
                                                 └────────┬────────┘
                                                          │ HTTPS
                                                 ┌────────▼────────┐
                                                 │  DeepSeek API   │
                                                 │  ASR + chat     │
                                                 └─────────────────┘
```

Speech recognition and translation both go to the DeepSeek API by default, so
the relay itself is lightweight and can run on a small VPS, a laptop, or any
machine on the same LAN as the device. `asr_server.py` is included for people
who prefer a fully offline setup with a local Whisper model.

---

## 1. Requirements

- Python **3.10+** (tested on 3.10 / 3.12 / 3.13)
- Outbound HTTPS to `api.deepseek.com` (ASR + translation)
- Outbound HTTPS/WSS to Microsoft's speech endpoint when speaking Chinese,
  Japanese or Cantonese (via `edge-tts`)
- A DeepSeek API key — one key covers both ASR and translation

## 2. Install

```bash
git clone <this-repo>
cd <this-repo>
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`piper-tts` in `requirements.txt` is optional. It provides offline English
speech and is ~34 MB plus a 63 MB voice model. If you prefer not to install it,
set `MOSAICO_TTS_FORCE_EDGE=en` and English will use `edge-tts` instead.

## 3. Configure the API key

Two ways, pick one.

**A. Environment variables** (simplest):

```bash
export MOSAICO_MT_KEY=sk-xxxxxxxx        # translation (and ASR, see below)
export MOSAICO_ASR_KEY=$MOSAICO_MT_KEY   # optional, defaults to MT key
```

**B. Config file** `~/.mosaico/config.json` (created by the built-in setup
wizard, or write it yourself):

```json
{
  "schema": "mosaico-relay/config/1",
  "mt":  { "mode": "official",
           "url": "https://api.deepseek.com/v1/chat/completions",
           "model": "deepseek-flash",
           "key": "sk-xxxxxxxx" },
  "asr": { "provider": "deepseek",
           "url": "https://api.deepseek.com/v1/tools/asr",
           "model": "",
           "key": "sk-xxxxxxxx" }
}
```

Run `python relay/relay_server.py --setup` to open a small GUI (or a console
fallback) that writes this file for you. The file is created with mode `0600`.
**Never commit it** — it holds your key.

## 4. Run

```bash
python relay/relay_server.py --host 0.0.0.0 --port 8780 --mode interpret \
    --src-lang auto --dst-lang en --silence-frames 25
```

- TCP **8780** — frame protocol v1, the device connects here
- UDP **8781** — optional LAN discovery: the relay answers a broadcast from the
  device so the device does not need a hard-coded address on the same subnet
  (disable with `--no-discovery`)

Open both ports if the relay is on a different machine than the device.

### Exposing it to the internet

The device can be anywhere (e.g. tethered to a phone), so the relay can live on
a public host. In that case **set a token** — port 8780 is plain TCP and
without a token anyone who scans it can spend your API credits:

```bash
export MOSAICO_RELAY_TOKEN=<32-hex-chars>
python relay/relay_server.py --host 0.0.0.0 --port 8780 --token "$MOSAICO_RELAY_TOKEN"
```

## 5. Device side

The firmware reads the relay address from `main/relay_config.h`; put your own
values in `main/relay_config.local.h` (git-ignored) and rebuild:

```c
#define APP_RELAY_HOST "relay.example.com"   // your relay's host
#define APP_RELAY_PORT 8780
#define APP_RELAY_TOKEN "<same token as the relay>"  // "" = no auth, LAN only
```

If you run the relay in the same LAN as the device you can leave the token
empty; the device will also find the relay through the UDP 8781 broadcast after
two failed direct connections, so a LAN deployment needs no rebuild at all.

## 6. Language pairs

Built-in pairs: `zh:en`, `zh:ja`, `zh:yue`, `yue:zh`. `--src-lang auto` means
"listen and decide": Chinese in → English out, English in → Chinese out, with
about 200 ms extra per sentence for language detection.

Adding a language means editing `relay/langs.py` only — one entry with the ASR
language code, a domain prompt, and a TTS backend + voice.

## 7. Speech synthesis notes

| Language | Backend | Why |
|---|---|---|
| Chinese, Japanese, Cantonese | `edge-tts` | good prosody; ~1.1 s fixed handshake cost |
| English | `piper` (offline) | ~70 ms, no network |

`edge-tts` is synthesised incrementally, so the first audio frame is emitted
while the rest is still arriving. On a weak CPU (e.g. a 2-vCPU VPS) `piper` is
slower than `edge-tts` because loading the ONNX model takes ~10 s and
synthesis runs at roughly 1× real time — set `MOSAICO_TTS_FORCE_EDGE=en` there.

## 8. Measured latency

Numbers from a real device over a phone hotspot, relay on a public VPS,
DeepSeek ASR + translation:

| | p50 | best | worst |
|---|---|---|---|
| sentence end → first audio frame | 601 ms | 251 ms | 1594 ms |
| sentence end → audio complete | 2508 ms | 2035 ms | 5351 ms |

Segmentation is adaptive: the threshold follows the measured noise floor, so it
works with a quiet desk and a loud workshop alike.

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Device shows `RELAY DOWN` | nothing is listening at the configured host:port, or the device has no IP yet |
| Device shows `RELAY FAULT` | repeated connection failures — typically the relay address is unreachable from the device's network |
| Relay log: `hello rejected: bad token` | `APP_RELAY_TOKEN` and `--token` do not match |
| No audio, but `mt` events arrive | TTS failed — check outbound access to the `edge-tts` endpoint, or the `piper` voice path |
| `ModuleNotFoundError: av` | `pip install -r requirements.txt` inside the venv |
| English speech is very slow | `piper` on a weak CPU — set `MOSAICO_TTS_FORCE_EDGE=en` |

Useful flags: `--mode echo` (loop the device's audio back, tests the link
without any model call), `--dump-dir DIR` (save each detected segment as WAV),
`--demo-subtitle "中|英"` (push a fixed subtitle pair to the screen).

## 10. Files

| File | Purpose |
|---|---|
| `relay/relay_server.py` | TCP server, frame protocol, segmentation, pacing, discovery |
| `relay/relay_pipeline.py` | ASR → MT → TTS orchestration, guard rails, TTS engines |
| `relay/langs.py` | language registry (ASR codes, prompts, TTS voices) |
| `relay/appconfig.py` | config file + environment variable bootstrap |
| `relay/setup_wizard.py` | first-run GUI/console setup |
| `relay/asr_server.py` | optional local Whisper ASR service (offline setups) |
| `relay/relay_client_test.py` | command-line fake device for testing |

## License

Apache-2.0 — see [LICENSE](LICENSE).
