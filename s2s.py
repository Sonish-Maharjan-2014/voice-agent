"""Real-time speech-to-speech pipeline: Whisper (STT) -> Qwen (LLM) -> Chatterbox-Turbo (TTS).

Latency tricks:
  * Silero VAD detects end-of-utterance so we transcribe as soon as you stop talking.
  * mlx-whisper and Chatterbox-Turbo (mlx-audio, 4-bit) run natively on the Apple GPU via MLX.
  * The LLM response is streamed and split into sentences; each sentence is synthesized
    while the LLM keeps generating, and TTS audio is itself streamed in ~0.6 s chunks.
  * All models are loaded and warmed up before the first turn.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import queue
import re
import sys
import threading
import time
import warnings

os.environ.setdefault("TQDM_DISABLE", "1")  # mlx-audio progress bars clutter the console

import numpy as np
import sounddevice as sd
import torch

warnings.filterwarnings("ignore")

MIC_SR = 16000
VAD_FRAME = 512  # Silero VAD requires 512 samples @16kHz (32 ms)

SYSTEM_PROMPT = (
    "You are a friendly voice assistant in a real-time spoken conversation. "
    "Reply in short, natural, conversational sentences (usually 1-3 sentences). "
    "Never use markdown, lists, emojis, code, or special symbols; your text is spoken aloud."
)


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- STT
class STT:
    def __init__(self, model: str, language: str | None):
        import mlx_whisper

        self._mw = mlx_whisper
        self.model = model
        self.language = language
        self.transcribe(np.zeros(MIC_SR, dtype=np.float32))  # load + warm up

    def transcribe(self, audio: np.ndarray) -> str:
        out = self._mw.transcribe(
            audio,
            path_or_hf_repo=self.model,
            language=self.language,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return out["text"].strip()


# --------------------------------------------------------------------------- LLM
class LLM:
    def __init__(self, model: str, host: str | None, max_history: int = 20):
        import ollama

        self.client = ollama.Client(host=host) if host else ollama.Client()
        self.model = model
        self.history: list[dict] = []
        self.max_history = max_history
        # Load the model into memory and keep it resident.
        self.client.chat(model=model, messages=[{"role": "user", "content": "hi"}],
                         think=False, keep_alive="1h", options={"num_predict": 1})

    def stream(self, user_text: str, cancel: threading.Event):
        self.history.append({"role": "user", "content": user_text})
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self.history[-self.max_history:]
        reply = []
        for chunk in self.client.chat(model=self.model, messages=messages, stream=True,
                                      think=False, keep_alive="1h",
                                      options={"temperature": 0.7, "num_predict": 300}):
            if cancel.is_set():
                break
            piece = chunk["message"]["content"]
            if piece:
                reply.append(piece)
                yield piece
        self.history.append({"role": "assistant", "content": "".join(reply)})


_SENT_END = re.compile(r"(?<=[.!?;:])\s+|\n+")
_CLEAN = re.compile(r"[*_#`>\[\]]|https?://\S+")


class SentenceChunker:
    """Incrementally groups streamed tokens into speakable chunks.
    The first chunk is kept short to cut latency; later ones are merged to give TTS reasonable inputs."""

    def __init__(self, first_min_chars: int = 20, min_chars: int = 60):
        self.first_min_chars = first_min_chars
        self.min_chars = min_chars
        self.buf = ""
        self.first = True

    def feed(self, tok: str) -> list[str]:
        self.buf += tok
        parts = _SENT_END.split(self.buf)
        if len(parts) < 2:
            return []
        ready, self.buf = " ".join(parts[:-1]), parts[-1]
        if len(ready) >= (self.first_min_chars if self.first else self.min_chars):
            self.first = False
            return [ready]
        self.buf = ready + " " + self.buf
        return []

    def flush(self) -> list[str]:
        rest, self.buf = self.buf.strip(), ""
        return [rest] if rest else []


def sentence_chunks(tokens, first_min_chars: int = 20, min_chars: int = 60):
    chunker = SentenceChunker(first_min_chars, min_chars)
    for tok in tokens:
        yield from chunker.feed(tok)
    yield from chunker.flush()


# --------------------------------------------------------------------------- TTS
class TTS:
    """Chatterbox-Turbo running on MLX (Apple GPU); several times faster than the PyTorch/MPS build."""

    def __init__(self, model: str, voice: str | None, stream_interval: float):
        from mlx_audio.tts.utils import load

        self.model = load(model)
        if voice:
            self.model.prepare_conditionals(voice)  # compute voice embedding once
        self.sr = self.model.sample_rate
        self.stream_interval = stream_interval
        for _ in self.synth("Warming up the voice."):
            pass

    def synth(self, text: str):
        """Yield float32 audio chunks for `text` as soon as they are decoded."""
        text = _CLEAN.sub("", text).strip()
        if not text:
            return
        gen = self.model.generate(text, stream=self.stream_interval > 0,
                                  streaming_interval=self.stream_interval, split_pattern=None)
        while True:
            # mlx-audio prints progress on every chunk; keep the console clean.
            with contextlib.redirect_stdout(io.StringIO()):
                r = next(gen, None)
            if r is None:
                return
            yield np.asarray(r.audio, dtype=np.float32).reshape(-1)


# --------------------------------------------------------------------------- Audio out
class Player:
    """Plays queued audio chunks gap-free through one continuous output stream."""

    def __init__(self, sr: int):
        self.sr = sr
        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self.buf = np.zeros(0, dtype=np.float32)
        self.lock = threading.Lock()
        self.stream = sd.OutputStream(samplerate=sr, channels=1, dtype="float32",
                                      blocksize=1024, callback=self._cb)
        self.stream.start()

    def _cb(self, out, frames, _t, _s):
        with self.lock:
            while len(self.buf) < frames:
                try:
                    self.buf = np.concatenate([self.buf, self.q.get_nowait()])
                except queue.Empty:
                    break
            n = min(frames, len(self.buf))
            out[:n, 0] = self.buf[:n]
            out[n:, 0] = 0
            self.buf = self.buf[n:]

    def play(self, audio: np.ndarray):
        self.q.put(audio)

    def busy(self) -> bool:
        return len(self.buf) > 0 or not self.q.empty()

    def stop(self):
        with self.lock:
            self.buf = np.zeros(0, dtype=np.float32)
            while not self.q.empty():
                self.q.get_nowait()


# --------------------------------------------------------------------------- Mic + VAD
class Listener:
    """Yields complete utterances (float32 @16 kHz) using Silero VAD endpointing."""

    def __init__(self, threshold: float, silence_ms: int, min_speech_ms: int, pre_roll_ms: int = 300):
        from silero_vad import load_silero_vad

        self.vad = load_silero_vad()
        self.threshold = threshold
        self.silence_frames = int(silence_ms / 32)
        self.min_speech_frames = int(min_speech_ms / 32)
        self.pre_roll = int(pre_roll_ms / 32)
        self.frames: queue.Queue[np.ndarray] = queue.Queue()
        self.on_speech_start = None
        self.muted = threading.Event()
        self.stream = sd.InputStream(samplerate=MIC_SR, channels=1, dtype="float32",
                                     blocksize=VAD_FRAME, callback=self._cb)

    def _cb(self, indata, frames, _t, _s):
        self.frames.put(indata[:, 0].copy())

    def utterances(self):
        self.stream.start()
        ring: list[np.ndarray] = []
        speech: list[np.ndarray] = []
        speaking = False
        silence = 0
        voiced = 0
        while True:
            frame = self.frames.get()
            if self.muted.is_set():
                ring.clear(); speech.clear(); speaking = False; silence = voiced = 0
                self.vad.reset_states()
                continue
            with torch.no_grad():
                p = self.vad(torch.from_numpy(frame), MIC_SR).item()
            if not speaking:
                ring = (ring + [frame])[-self.pre_roll:]
                if p >= self.threshold:
                    speaking, speech, silence, voiced = True, list(ring), 0, 1
                    if self.on_speech_start:
                        self.on_speech_start()
                continue
            speech.append(frame)
            if p >= self.threshold - 0.15:
                silence = 0
                voiced += 1
            else:
                silence += 1
                if silence >= self.silence_frames:
                    speaking = False
                    self.vad.reset_states()
                    if voiced >= self.min_speech_frames:
                        yield np.concatenate(speech)
                    ring.clear()


# --------------------------------------------------------------------------- Orchestration
class Pipeline:
    def __init__(self, args):
        t = time.time()
        log("Loading STT...");  self.stt = STT(args.whisper, args.language)
        log("Loading LLM...");  self.llm = LLM(args.llm, args.ollama_host)
        log("Loading TTS...");  self.tts = TTS(args.tts, args.voice, args.tts_stream_interval)
        log(f"Models ready in {time.time() - t:.1f}s")
        self.player = Player(self.tts.sr)
        self.listener = Listener(args.vad_threshold, args.silence_ms, args.min_speech_ms)
        self.barge_in = args.barge_in
        self.cancel = threading.Event()
        self.turn: threading.Thread | None = None
        if self.barge_in:
            self.listener.on_speech_start = self.interrupt

    def interrupt(self):
        if (self.turn and self.turn.is_alive()) or self.player.busy():
            log("  [interrupted]")
            self.cancel.set()
            self.player.stop()

    def respond(self, user_audio: np.ndarray, t_end: float):
        cancel = self.cancel
        text = self.stt.transcribe(user_audio)
        t_stt = time.time()
        if not text or len(text) < 2:
            return
        log(f"\nYou: {text}   (stt {t_stt - t_end:.2f}s)")
        print("Bot: ", end="", flush=True)

        sentences: queue.Queue[str | None] = queue.Queue()

        def produce():
            try:
                for s in sentence_chunks(self.llm.stream(text, cancel)):
                    if cancel.is_set():
                        break
                    sentences.put(s)
            finally:
                sentences.put(None)

        threading.Thread(target=produce, daemon=True).start()
        first = True
        while (s := sentences.get()) is not None:
            if cancel.is_set():
                break
            print(s, end=" ", flush=True)
            for audio in self.tts.synth(s):
                if cancel.is_set():
                    break
                if first:
                    log(f"\n  [latency: end-of-speech -> first audio {time.time() - t_end:.2f}s]")
                    first = False
                self.player.play(audio)
        print(flush=True)

        if not self.barge_in:
            while self.player.busy() and not cancel.is_set():
                time.sleep(0.05)
            time.sleep(0.25)  # let speaker tail die out before re-opening the mic
            self.listener.muted.clear()

    def run(self):
        log("\nListening... speak now (Ctrl+C to quit)."
            + ("" if self.barge_in else " Mic is muted while the bot talks; use --barge-in with headphones."))
        for utt in self.listener.utterances():
            t_end = time.time()
            if self.turn and self.turn.is_alive():
                self.cancel.set()
                self.turn.join()
            self.cancel = threading.Event()
            if not self.barge_in:
                self.listener.muted.set()
            self.turn = threading.Thread(target=self._safe_respond, args=(utt, t_end), daemon=True)
            self.turn.start()

    def _safe_respond(self, utt, t_end):
        try:
            self.respond(utt, t_end)
        except Exception as e:  # keep the conversation alive on a single bad turn
            log(f"  [error: {e}]")
        finally:
            if not self.barge_in:
                self.listener.muted.clear()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--whisper", default="mlx-community/whisper-large-v3-turbo-q4",
                   help="mlx-whisper model repo (e.g. mlx-community/whisper-small-mlx for more speed)")
    p.add_argument("--language", default="en", help="STT language code, or 'auto'")
    p.add_argument("--llm", default="qwen3.5:4b", help="Ollama Qwen model tag")
    p.add_argument("--ollama-host", default=None)
    p.add_argument("--voice", default=None, help="Reference WAV (>5s) for voice cloning")
    p.add_argument("--tts", default="mlx-community/chatterbox-turbo-4bit",
                   help="MLX Chatterbox-Turbo repo (-4bit fastest, -8bit/-fp16 higher quality)")
    p.add_argument("--tts-stream-interval", type=float, default=0.6,
                   help="Seconds of audio per streamed TTS chunk (0 = synthesize whole sentences)")
    p.add_argument("--barge-in", action="store_true", help="Allow interrupting the bot (use headphones)")
    p.add_argument("--vad-threshold", type=float, default=0.5)
    p.add_argument("--silence-ms", type=int, default=500, help="Silence that ends an utterance")
    p.add_argument("--min-speech-ms", type=int, default=250)
    args = p.parse_args()
    if args.language == "auto":
        args.language = None
    try:
        Pipeline(args).run()
    except KeyboardInterrupt:
        log("\nBye!")


if __name__ == "__main__":
    main()
