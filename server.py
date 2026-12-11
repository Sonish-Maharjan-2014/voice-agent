"""Web backend for the speech-to-speech pipeline: FastAPI + WebSocket.

Browser -> server (WebSocket):
  binary  : 16 kHz mono int16 PCM microphone audio (any frame size)
  json    : {"type": "settings", "barge_in": bool, "silence_ms": int, "vad_threshold": float}
            {"type": "text", "text": str}      typed message (skips STT)
            {"type": "interrupt"}              stop the current reply
            {"type": "reset"}                  clear conversation history
Server -> browser:
  binary  : 4-byte little-endian turn id + int16 PCM TTS audio at `sample_rate`
  json    : hello | vad | status | user | assistant_delta | metrics | assistant_end | interrupt | error

Run:  .venv/bin/uvicorn server:app --port 8765
"""

from __future__ import annotations

import os

os.environ.setdefault("TQDM_DISABLE", "1")  # must be set before any library imports tqdm

import asyncio
import io
import json
import logging
import struct
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import ollama
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from silero_vad import load_silero_vad

from s2s import MIC_SR, STT, SYSTEM_PROMPT, TTS, VAD_FRAME, SentenceChunker

log = logging.getLogger("s2s")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
torch.set_num_threads(1)

CONFIG = {
    "whisper": os.getenv("S2S_WHISPER", "mlx-community/whisper-large-v3-turbo-q4"),
    "llm": os.getenv("S2S_LLM", "qwen3.5:4b"),
    "tts": os.getenv("S2S_TTS", "mlx-community/chatterbox-turbo-4bit"),
    "language": os.getenv("S2S_LANGUAGE", "en"),
    "tts_stream_interval": float(os.getenv("S2S_TTS_STREAM_INTERVAL", "0.6")),
    "ollama_host": os.getenv("OLLAMA_HOST") or None,
}
MAX_HISTORY = 20
MAX_UTTERANCE_S = 30
FRAME_MS = VAD_FRAME * 1000 / MIC_SR  # 32 ms

# MLX models must not run concurrently from several threads: funnel all of it through one worker.
_mlx = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")


async def on_mlx(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(_mlx, fn, *args)


class Models:
    stt: STT
    tts: TTS
    llm: ollama.AsyncClient
    default_conds = None
    voice = "default"


M = Models()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    t = time.time()
    lang = None if CONFIG["language"] == "auto" else CONFIG["language"]
    log.info("Loading Whisper %s", CONFIG["whisper"])
    M.stt = await on_mlx(STT, CONFIG["whisper"], lang)
    log.info("Loading Chatterbox %s", CONFIG["tts"])
    M.tts = await on_mlx(TTS, CONFIG["tts"], None, CONFIG["tts_stream_interval"])
    M.default_conds = M.tts.model._conds
    log.info("Warming up %s", CONFIG["llm"])
    M.llm = ollama.AsyncClient(host=CONFIG["ollama_host"]) if CONFIG["ollama_host"] else ollama.AsyncClient()
    await M.llm.chat(model=CONFIG["llm"], messages=[{"role": "user", "content": "hi"}],
                     think=False, keep_alive="1h", options={"num_predict": 1})
    log.info("All models ready in %.1fs", time.time() - t)
    yield


app = FastAPI(lifespan=lifespan)


def public_config() -> dict:
    return {"whisper": CONFIG["whisper"], "llm": CONFIG["llm"], "tts": CONFIG["tts"],
            "language": CONFIG["language"], "voice": M.voice, "sample_rate": M.tts.sr}


@app.get("/api/health")
async def health():
    return {"ok": True, **public_config()}


def _read_wav(data: bytes) -> tuple[np.ndarray, int]:
    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getsampwidth() != 2:
                raise ValueError("only 16-bit PCM WAV is supported")
            sr, ch = w.getframerate(), w.getnchannels()
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    except (wave.Error, EOFError) as e:
        raise ValueError(f"invalid WAV file ({str(e) or type(e).__name__}); upload 16-bit PCM WAV") from e
    audio = pcm.astype(np.float32).reshape(-1, ch).mean(axis=1) / 32768.0
    return audio, sr


@app.post("/api/voice")
async def set_voice(file: UploadFile = File(...)):
    try:
        audio, sr = _read_wav(await file.read())
    except ValueError as e:
        raise HTTPException(400, str(e))
    if len(audio) / sr < 5.0:
        raise HTTPException(400, "reference audio must be longer than 5 seconds")
    audio = audio[: sr * 20]  # Chatterbox only uses the first ~15 s
    await on_mlx(lambda: M.tts.model.prepare_conditionals(audio, sample_rate=sr))
    M.voice = file.filename or "custom"
    return public_config()


@app.delete("/api/voice")
async def reset_voice():
    M.tts.model._conds = M.default_conds
    M.voice = "default"
    return public_config()


class Session:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.history: list[dict] = []
        self.send_lock = asyncio.Lock()
        self.turn_id = 0
        self.task: asyncio.Task | None = None
        # settings
        self.barge_in = False
        self.threshold = 0.5
        self.silence_frames = int(500 / FRAME_MS)
        self.min_speech_frames = int(250 / FRAME_MS)
        self.barge_in_frames = int(200 / FRAME_MS)
        self.pre_roll = int(300 / FRAME_MS)
        # VAD state
        self.vad = load_silero_vad()
        self.pending = np.zeros(0, dtype=np.float32)
        self.ring: list[np.ndarray] = []
        self.speech: list[np.ndarray] = []
        self.speaking = False
        self.silence = 0
        self.voiced = 0

    # ---------------------------------------------------------------- transport
    async def send(self, **msg):
        async with self.send_lock:
            await self.ws.send_text(json.dumps(msg))

    async def send_audio(self, turn: int, audio: np.ndarray):
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        async with self.send_lock:
            await self.ws.send_bytes(struct.pack("<I", turn) + pcm)

    # ---------------------------------------------------------------- input handling
    async def on_message(self, msg: dict):
        kind = msg.get("type")
        if kind == "settings":
            self.barge_in = bool(msg.get("barge_in", self.barge_in))
            if "silence_ms" in msg:
                self.silence_frames = max(3, int(int(msg["silence_ms"]) / FRAME_MS))
            if "vad_threshold" in msg:
                self.threshold = min(0.95, max(0.1, float(msg["vad_threshold"])))
        elif kind == "text" and str(msg.get("text", "")).strip():
            await self.start_turn(text=str(msg["text"]).strip())
        elif kind == "interrupt":
            await self.interrupt()
        elif kind == "reset":
            await self.interrupt()
            self.history.clear()

    async def on_audio(self, data: bytes):
        pcm = np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        self.pending = np.concatenate([self.pending, pcm])
        n = len(self.pending) // VAD_FRAME
        if not n:
            return
        frames = list(self.pending[: n * VAD_FRAME].reshape(n, VAD_FRAME))
        self.pending = self.pending[n * VAD_FRAME:]
        # Run VAD off the event loop so a slow (e.g. swapping) machine can't stall websocket traffic.
        probs = await asyncio.to_thread(self._vad_probs, frames)
        for frame, p in zip(frames, probs):
            await self.on_frame(frame, p)

    def _vad_probs(self, frames: list[np.ndarray]) -> list[float]:
        with torch.no_grad():
            return [self.vad(torch.from_numpy(f), MIC_SR).item() for f in frames]

    async def on_frame(self, frame: np.ndarray, p: float):
        if not self.speaking:
            self.ring = (self.ring + [frame])[-self.pre_roll:]
            if p >= self.threshold:
                self.speaking, self.speech, self.silence, self.voiced = True, list(self.ring), 0, 1
                await self.send(type="vad", speaking=True)
            return
        self.speech.append(frame)
        if p >= self.threshold - 0.15:
            self.silence = 0
            self.voiced += 1
            if self.barge_in and self.voiced == self.barge_in_frames:
                await self.interrupt()
        else:
            self.silence += 1
        too_long = len(self.speech) * FRAME_MS >= MAX_UTTERANCE_S * 1000
        if self.silence >= self.silence_frames or too_long:
            self.speaking = False
            self.vad.reset_states()
            await self.send(type="vad", speaking=False)
            if self.voiced >= self.min_speech_frames:
                await self.start_turn(audio=np.concatenate(self.speech))
            self.ring, self.speech = [], []

    # ---------------------------------------------------------------- turns
    async def interrupt(self):
        if self.task and not self.task.done():
            self.task.cancel()
        await self.send(type="interrupt", turn=self.turn_id)

    async def start_turn(self, audio: np.ndarray | None = None, text: str | None = None):
        if self.task and not self.task.done():
            self.task.cancel()
        self.turn_id += 1
        self.task = asyncio.create_task(self.run_turn(self.turn_id, audio, text))

    async def run_turn(self, turn: int, audio: np.ndarray | None, text: str | None):
        t0 = time.perf_counter()
        ms = lambda: round((time.perf_counter() - t0) * 1000)  # noqa: E731
        metrics: dict[str, int] = {}
        reply: list[str] = []
        try:
            if audio is not None:
                await self.send(type="status", state="transcribing", turn=turn)
                text = await on_mlx(M.stt.transcribe, audio)
                metrics["stt_ms"] = ms()
                if len(text.strip(" .,!?")) < 2:
                    await self.send(type="status", state="idle", turn=turn)
                    return
            await self.send(type="user", turn=turn, text=text, **metrics)
            await self.send(type="status", state="thinking", turn=turn)
            self.history.append({"role": "user", "content": text})
            messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self.history[-MAX_HISTORY:]

            sentences: asyncio.Queue[str | None] = asyncio.Queue()

            async def produce():
                chunker = SentenceChunker()
                try:
                    stream = await M.llm.chat(model=CONFIG["llm"], messages=messages, stream=True,
                                              think=False, keep_alive="1h",
                                              options={"temperature": 0.7, "num_predict": 300})
                    async for chunk in stream:
                        piece = chunk["message"]["content"]
                        if not piece:
                            continue
                        if not reply:
                            metrics["llm_first_token_ms"] = ms()
                        reply.append(piece)
                        await self.send(type="assistant_delta", turn=turn, text=piece)
                        for s in chunker.feed(piece):
                            sentences.put_nowait(s)
                    for s in chunker.flush():
                        sentences.put_nowait(s)
                    metrics["llm_ms"] = ms()
                finally:
                    sentences.put_nowait(None)

            producer = asyncio.create_task(produce())
            try:
                while (sentence := await sentences.get()) is not None:
                    gen = M.tts.synth(sentence)
                    while (chunk := await on_mlx(next, gen, None)) is not None:
                        if "first_audio_ms" not in metrics:
                            metrics["first_audio_ms"] = ms()
                            await self.send(type="status", state="speaking", turn=turn)
                            await self.send(type="metrics", turn=turn, **metrics)
                        await self.send_audio(turn, chunk)
                await producer  # surface LLM errors
            finally:
                producer.cancel()
            metrics["total_ms"] = ms()
            await self.send(type="assistant_end", turn=turn, **metrics)
            log.info("turn %d: %s", turn, metrics)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # keep the session alive on a single bad turn
            log.exception("turn %d failed", turn)
            await self.send(type="error", turn=turn, message=str(e))
        finally:
            if reply:
                self.history.append({"role": "assistant", "content": "".join(reply)})


@app.websocket("/ws")
async def websocket(ws: WebSocket):
    await ws.accept()
    session = Session(ws)
    await session.send(type="hello", **public_config())
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                await session.on_audio(msg["bytes"])
            elif msg.get("text"):
                await session.on_message(json.loads(msg["text"]))
    except WebSocketDisconnect:
        pass
    finally:
        if session.task:
            session.task.cancel()


_dist = Path(__file__).parent / "web" / "dist"
if _dist.is_dir():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="web")
