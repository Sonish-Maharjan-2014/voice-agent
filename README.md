# Real-time Speech-to-Speech (Whisper → Qwen → Chatterbox-Turbo)

Local voice assistant optimized for Apple Silicon. Everything runs on-device.

```
mic ─► Silero VAD ─► Whisper large-v3-turbo (MLX, 4-bit) ─► Qwen 3.5 (Ollama, streaming)
                                                               │ sentence chunks
speaker ◄─ gap-free player ◄─ Chatterbox-Turbo (MLX, 4-bit, streamed) ◄─┘
```

Why it's fast:
- **VAD endpointing**: transcription starts 500 ms after you stop talking.
- **MLX everywhere**: Whisper and Chatterbox-Turbo run natively on the Apple GPU. Chatterbox's PyTorch/MPS build was ~4–5× slower in testing.
- **Streaming LLM + sentence pipelining**: the first sentence is spoken while Qwen is still generating the rest.
- **Streaming TTS**: audio plays in ~0.6 s chunks before the whole sentence is synthesized.
- Qwen thinking is disabled, the model stays loaded in Ollama (`keep_alive`), and every model is warmed up at startup.

## Quick start

```bash
./run.sh          # installs anything missing, builds the app, starts Ollama, serves http://localhost:8765
./run.sh dev      # backend + hot-reload frontend on http://localhost:5173
./run.sh cli      # terminal-only client
./run.sh help     # all modes and environment overrides (PORT, S2S_LLM, NO_OPEN, ...)
```

## Setup

```bash
uv venv -p 3.11 .venv
uv pip install -p .venv -r requirements.txt
ollama pull qwen3.5:4b
cd web && npm install && cd ..        # React app (Node 20+)
```

## Web app (React)

```
browser mic ─► AudioWorklet (16 kHz PCM) ─► WebSocket ─► server.py: VAD → Whisper → Qwen → Chatterbox
browser speaker ◄─ Web Audio scheduler ◄─ WebSocket ◄─ streamed TTS chunks + live transcript/metrics
```

**Development** (hot reload; Vite proxies `/api` and `/ws` to the backend):

```bash
.venv/bin/uvicorn server:app --port 8765     # terminal 1 (models load in ~10-30 s)
cd web && npm run dev                        # terminal 2 -> open http://localhost:5173
```

**Production** (one process, FastAPI serves the built app):

```bash
cd web && npm run build && cd ..
.venv/bin/uvicorn server:app --port 8765     # open http://localhost:8765
```

Features: hands-free conversation with server-side VAD, live streaming transcript, per-turn latency
(STT / first token / first audio / total), barge-in toggle (or **Esc** / "Stop reply" to interrupt),
adjustable end-of-speech pause, typed messages, and voice cloning by uploading or recording a 5–15 s sample.

Backend configuration via environment variables: `S2S_WHISPER`, `S2S_LLM`, `S2S_TTS`, `S2S_LANGUAGE`,
`S2S_TTS_STREAM_INTERVAL`, `OLLAMA_HOST`. Example: `S2S_LLM=qwen3.5:2b .venv/bin/uvicorn server:app --port 8765`.

Notes:
- The browser's echo cancellation is on, but barge-in defaults to **off**. While the bot talks, the mic is gated so it
  can't hear itself. Turn barge-in on when using headphones.
- The microphone requires a secure context: `localhost` works; for other machines serve over HTTPS.
- All browser tabs share one model instance, so turns from multiple tabs queue behind each other. The voice setting is global.

## Terminal client

```bash
.venv/bin/python s2s.py                          # default
.venv/bin/python s2s.py --voice my_voice.wav      # clone a voice (>5 s reference clip)
.venv/bin/python s2s.py --barge-in                # interrupt the bot by speaking (use headphones!)
.venv/bin/python s2s.py --llm qwen3.5:2b --whisper mlx-community/whisper-small-mlx   # max speed
```

The first run downloads the models. Each turn prints `end-of-speech -> first audio` latency.
macOS will ask for microphone permission for your terminal the first time.

| Option | Default | Notes |
|---|---|---|
| `--llm` | `qwen3.5:4b` | `qwen3.5:2b` is faster, `qwen3.5:9b` gives better answers |
| `--whisper` | `mlx-community/whisper-large-v3-turbo-q4` | any mlx-whisper repo |
| `--tts` | `mlx-community/chatterbox-turbo-4bit` | `-8bit` / `-fp16` give higher quality but are slower |
| `--tts-stream-interval` | `0.6` | seconds per TTS audio chunk; `0` = whole sentences |
| `--language` | `en` | `auto` to detect (Chatterbox-Turbo speaks English only) |
| `--silence-ms` | `500` | lower = snappier, but may cut you off |

**Performance tip:** the three models need ~7 GB of unified memory. If macOS is swapping
(`sysctl vm.swapusage`), latency gets several times worse, so close heavy apps first.

