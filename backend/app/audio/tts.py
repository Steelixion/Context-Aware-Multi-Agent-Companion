"""Streaming speech output: Pocket TTS (Kyutai, CPU, offline) behind push_text / flush / cancel.

Pocket TTS reads its whole text prompt before it generates any audio (the text conditions the
model as a prefix), so it cannot consume text incrementally: it has streaming OUTPUT (audio
frames as they are decoded) but no streaming INPUT. Streaming input is built around it here:

  1. a Chunker cuts the LLM's text into speakable pieces as it arrives: the first piece of a turn
     at the first clause boundary (a fast start), later pieces at sentence ends;
  2. one worker thread synthesizes the pieces in order with Pocket's streamed output, writing
     each 80 ms frame into a preallocated ring buffer, and starts the next piece as soon as the
     previous one is generated, so synthesis runs ahead of playback;
  3. the audio callback plays from the ring: a prebuffer before the first sample of a turn, and
     a jitter buffer after any underrun so playback does not stutter on and off.

Each piece is a separate Pocket prompt from the same voice state, which is also how Pocket
itself handles long text (it splits on sentences). A clause cut ends with falling intonation
(Pocket turns a trailing comma into a period), which is why only the first piece is cut there.

Thread model: push_text / flush / cancel are cheap and called from the asyncio thread; the
worker thread owns the model; the audio callback (or, without a speaker, a paced clock thread)
only copies from the ring. Events (speaking on/off, per-turn metrics) go to `on_event`, called
from those threads: the caller hops them onto its own loop.
"""
from __future__ import annotations

import logging
import os
import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Protocol

import numpy as np

# ------------------------------------------------------------------ chunking


@dataclass(frozen=True)
class ChunkPolicy:
    first_min_words: int        # first piece: cut at a clause boundary once it has this many words
    first_max_words: int        # first piece: cut at a word boundary at this many, boundary or not
    clause_min_words: int       # later pieces: cut at a clause boundary only past this many words
    max_words: int              # any piece: hard cut at a word boundary
    idle_flush_s: float         # LLM stalled this long with enough words pending: speak them
    turn_timeout_s: float       # no text and no flush for this long: end the turn

    @classmethod
    def from_cfg(cls, c: dict) -> "ChunkPolicy":
        return cls(int(c["first_min_words"]), int(c["first_max_words"]), int(c["clause_min_words"]),
                   int(c["max_words"]), float(c["idle_flush_s"]), float(c["turn_timeout_s"]))


_SENTENCE = re.compile(r"[.!?…]+[\"'”’)\]]*(?=\s)")
_CLAUSE = re.compile(r"(?:[,;:]|\s[–—-])(?=\s)")
_ABBREV = {"mr", "mrs", "ms", "dr", "st", "vs", "etc", "e.g", "i.e", "approx"}
_MARKUP = re.compile(r"[*_#`~<>\[\]{}|\\]+|[\U0001F000-\U0001FFFF☀-➿️]")


def clean(text: str) -> str:
    """What the voice should read: no markdown or bracket noise, single spaces."""
    return " ".join(_MARKUP.sub(" ", text).split())


class Chunker:
    """Cuts streamed text into pieces to synthesize. Only complete words are ever emitted: a
    boundary counts once whitespace follows it, so '3.5' or a half-streamed word is never cut."""

    def __init__(self, policy: ChunkPolicy):
        self.p = policy
        self.buf = ""
        self.first = True
        self.t_last = 0.0

    def reset(self) -> None:
        self.buf, self.first = "", True

    @property
    def pending(self) -> bool:
        return bool(self.buf.strip())

    def push(self, text: str, now: float) -> list[str]:
        self.buf += text
        self.t_last = now
        out = []
        while True:
            cut = self._cut()
            if cut is None:
                return out
            piece, self.buf = self.buf[:cut], self.buf[cut:]
            if re.search(r"\w", piece):
                out.append(piece.strip())
                self.first = False

    def flush(self) -> list[str]:
        piece, self.buf = self.buf.strip(), ""
        return [piece] if re.search(r"\w", piece) else []

    def poll(self, now: float) -> list[str]:
        """Speak complete words that have waited idle_flush_s for a boundary that is not coming."""
        if not self.pending or now - self.t_last < self.p.idle_flush_s:
            return []
        need = self.p.first_min_words if self.first else self.p.clause_min_words
        end = self.buf.rstrip().rfind(" ") if not self.buf[-1:].isspace() else len(self.buf)
        if end <= 0 or len(self.buf[:end].split()) < need:
            return []
        piece, self.buf = self.buf[:end], self.buf[end:]
        self.first = False
        return [piece.strip()]

    def _cut(self) -> int | None:
        b = self.buf
        for m in _SENTENCE.finditer(b):
            word = b[:m.start()].rsplit(None, 1)[-1].lower() if b[:m.start()].strip() else ""
            if m.group(0).startswith(".") and word.rstrip(".") in _ABBREV:
                continue
            return m.end()
        clause_need = self.p.first_min_words if self.first else self.p.clause_min_words
        for m in _CLAUSE.finditer(b):
            if len(b[:m.start()].split()) >= clause_need:
                return m.end()
        limit = self.p.first_max_words if self.first else self.p.max_words
        words = list(re.finditer(r"\S+(?=\s)", b))           # complete words only
        if len(words) >= limit:
            return words[limit - 1].end()
        return None


# ------------------------------------------------------------------ ring buffer


class RingBuffer:
    """Preallocated float32 ring, one writer and one reader. The writer blocks (backpressure)
    while the ring is full, which bounds how far synthesis runs ahead of playback."""

    def __init__(self, capacity: int):
        self.cap = int(capacity)
        self.buf = np.zeros(self.cap, np.float32)
        self.r = 0                      # total samples read
        self.w = 0                      # total samples written
        self.cond = threading.Condition()

    def available(self) -> int:
        return self.w - self.r

    def write(self, x: np.ndarray, stop: threading.Event, gain: float = 1.0) -> bool:
        """Copy x in (scaled by gain, clipped). False if `stop` was set before it all fit."""
        i = 0
        n = len(x)
        while i < n:
            with self.cond:
                while self.cap - (self.w - self.r) == 0 and not stop.is_set():
                    self.cond.wait(0.1)
                if stop.is_set():
                    return False
                k = min(n - i, self.cap - (self.w - self.r))
                pos = self.w % self.cap
                first = min(k, self.cap - pos)
                seg = self.buf[pos:pos + first]
                np.multiply(x[i:i + first], gain, out=seg)
                if k > first:
                    np.multiply(x[i + first:i + k], gain, out=self.buf[:k - first])
                if gain != 1.0:
                    np.clip(seg, -1.0, 1.0, out=seg)
                    np.clip(self.buf[:max(0, k - first)], -1.0, 1.0, out=self.buf[:max(0, k - first)])
                self.w += k
                i += k
        return True

    def read_into(self, out: np.ndarray) -> int:
        with self.cond:
            k = min(len(out), self.w - self.r)
            pos = self.r % self.cap
            first = min(k, self.cap - pos)
            out[:first] = self.buf[pos:pos + first]
            if k > first:
                out[first:k] = self.buf[:k - first]
            self.r += k
            self.cond.notify_all()
            return k

    def clear(self) -> None:
        with self.cond:
            self.r = self.w
            self.cond.notify_all()


# ------------------------------------------------------------------ engines


class Engine(Protocol):
    name: str
    sample_rate: int

    def load(self) -> None: ...
    def stream(self, text: str, stop: threading.Event) -> Iterator[np.ndarray]: ...


class PocketEngine:
    """Kyutai Pocket TTS on the CPU, loaded from local files only (HF_HUB_OFFLINE)."""

    name = "pocket-tts"

    def __init__(self, cfg: dict, root: Path):
        self.cfg = cfg
        self.dir = Path(cfg["model_dir"]) if Path(cfg["model_dir"]).is_absolute() else root / cfg["model_dir"]
        self.sample_rate = 24000
        self.model = None
        self.voice = None

    def files(self) -> dict[str, Path]:
        return {k: self.dir / self.cfg[k] for k in ("weights", "tokenizer", "voice")}

    def _config_file(self) -> Path:
        """Pocket's packaged config for the language, pointed at the local files."""
        import yaml
        from pocket_tts.models import tts_model
        src = Path(tts_model.CONFIGS_DIR) / f"{self.cfg['language']}.yaml"
        c = yaml.safe_load(src.read_text(encoding="utf-8"))
        f = self.files()
        c["weights_path"] = str(f["weights"])
        c["weights_path_without_voice_cloning"] = None
        c["flow_lm"]["lookup_table"]["tokenizer_path"] = str(f["tokenizer"])
        out = self.dir / f"{self.cfg['language']}.local.yaml"
        text = yaml.safe_dump(c, sort_keys=False)
        if not out.exists() or out.read_text(encoding="utf-8") != text:
            out.write_text(text, encoding="utf-8")
        return out

    def load(self) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"                  # never reach the network at runtime
        missing = [str(p) for p in self.files().values() if not p.exists()]
        if missing:
            raise FileNotFoundError("Pocket TTS files missing (python scripts/download_models.py --only tts): "
                                    + ", ".join(missing))
        import torch
        threads = int(self.cfg["threads"])
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)          # only settable before torch's first parallel work
        except RuntimeError:
            pass
        logging.getLogger("pocket_tts").setLevel(logging.WARNING)
        from pocket_tts import TTSModel
        temp = self.cfg.get("temperature")
        self.model = TTSModel.load_model(config=str(self._config_file()), quantize=bool(self.cfg["quantize"]),
                                         temp=None if temp is None else float(temp))
        self.model.has_voice_cloning = False                # the public weights; voices are precomputed states
        self.voice = self.model.get_state_for_audio_prompt(self.files()["voice"])
        self.sample_rate = int(self.model.sample_rate)
        for _ in self.stream(self.cfg["warmup_text"], threading.Event()):   # first-call allocations
            pass

    def stream(self, text: str, stop: threading.Event) -> Iterator[np.ndarray]:
        for t in self.model.generate_audio_stream(self.voice, text, copy_state=True, stop=stop):
            yield t.numpy().astype(np.float32, copy=False)


class SilentEngine:
    """No speaker (tests, benchmarks of the rest of the app): silence as long as the text would
    take to say, so everything that waits for speech to end still behaves."""

    name = "silent"

    def __init__(self, sample_rate: int = 24000, words_per_s: float = 2.6):
        self.sample_rate, self.words_per_s = sample_rate, words_per_s

    def load(self) -> None:
        pass

    def stream(self, text: str, stop: threading.Event) -> Iterator[np.ndarray]:
        n = int(max(1, len(text.split())) / self.words_per_s * self.sample_rate)
        frame = self.sample_rate * 2 // 25                    # 80 ms, like Pocket's frames
        for i in range(0, n, frame):
            if stop.is_set():
                return
            yield np.zeros(min(frame, n - i), np.float32)


# ------------------------------------------------------------------ audio sinks


class SoundDeviceSink:
    """The speaker: a PortAudio output stream whose callback pulls blocks. Open only while there
    is something to say (closed after close_after_s idle), so an idle app runs no callback."""

    def __init__(self, sample_rate: int, block: int, latency):
        self.sr, self.block, self.latency = sample_rate, block, latency
        self.stream = None

    @property
    def running(self) -> bool:
        return self.stream is not None

    def open(self, fill: Callable[[np.ndarray, float, float], None]) -> None:
        import sounddevice as sd

        def cb(outdata, frames, t, status):
            try:
                delay = max(0.0, t.outputBufferDacTime - t.currentTime) if t.currentTime else 0.0
                fill(outdata[:, 0], time.monotonic(), delay)
            except Exception as e:  # noqa: BLE001 - raising here would abort the stream
                outdata[:] = 0
                print(f"[tts] audio callback error: {type(e).__name__}: {e}", flush=True)

        self.stream = sd.OutputStream(samplerate=self.sr, channels=1, dtype="float32", blocksize=self.block,
                                      latency=self.latency, callback=cb)
        self.stream.start()

    def close(self) -> None:
        if self.stream is not None:
            s, self.stream = self.stream, None
            s.stop()
            s.close()


class ClockSink:
    """A speaker stand-in that consumes blocks in real time from a paced thread (no device).
    Used when the speaker is disabled and by the benchmark; its timing matches a real device
    with zero output latency."""

    def __init__(self, sample_rate: int, block: int):
        self.sr, self.block = sample_rate, block
        self._t: threading.Thread | None = None
        self._stop = threading.Event()
        self.out = np.zeros(block, np.float32)

    @property
    def running(self) -> bool:
        return self._t is not None

    def open(self, fill) -> None:
        self._stop.clear()

        def run():
            period, nxt = self.block / self.sr, time.monotonic()
            while not self._stop.is_set():
                fill(self.out, time.monotonic(), 0.0)
                nxt += period
                self._stop.wait(max(0.0, nxt - time.monotonic()))
        self._t = threading.Thread(target=run, name="tts-clock-sink", daemon=True)
        self._t.start()

    def close(self) -> None:
        if self._t is not None:
            self._stop.set()
            self._t.join(1)
            self._t = None


# ------------------------------------------------------------------ the service


@dataclass
class Turn:
    """One utterance: everything pushed between a turn's first text and its flush."""
    id: int
    gain: float
    t_text: float                                   # first text pushed
    stop: threading.Event = field(default_factory=threading.Event)
    text: str = ""
    flushed: bool = False
    synth_done: bool = False
    cancelled: bool = False
    queued_behind: bool = False                      # another turn was still playing when this began
    start_pos: int | None = None                     # ring position of its first sample
    end_pos: int | None = None
    t_first_piece: float | None = None
    t_first_frame: float | None = None               # first audio generated
    t_first_audio: float | None = None               # first sample handed to the device
    device_delay_s: float = 0.0
    t_end: float | None = None
    pieces: list = field(default_factory=list)
    underruns: int = 0                               # synthesis fell behind playback
    underrun_s: float = 0.0
    starved: int = 0                                 # playback waited for the LLM's text
    starved_s: float = 0.0

    def summary(self, sr: int) -> dict:
        synth = sum(p["synth_s"] for p in self.pieces)
        audio = sum(p["audio_s"] for p in self.pieces)
        ttfa = None if self.t_first_audio is None else self.t_first_audio - self.t_text
        return dict(
            turn=self.id, text=self.text.strip(), pieces=len(self.pieces), cancelled=self.cancelled,
            queued_behind=self.queued_behind, audio_s=round(audio, 3), synth_s=round(synth, 3),
            rtf=round(synth / audio, 3) if audio else None,
            ttfa_s=None if ttfa is None else round(ttfa, 3),
            ttfa_audible_s=None if ttfa is None else round(ttfa + self.device_delay_s, 3),
            first_piece_wait_s=None if self.t_first_piece is None else round(self.t_first_piece - self.t_text, 3),
            first_frame_after_piece_s=None if self.t_first_frame is None or self.t_first_piece is None
            else round(self.t_first_frame - self.t_first_piece, 3),
            underruns=self.underruns, underrun_s=round(self.underrun_s, 3),
            starved=self.starved, starved_s=round(self.starved_s, 3),
            piece_detail=self.pieces)


class StreamingTTS:
    """push_text / flush / cancel over an Engine, a ring buffer and a sink."""

    IDLE, BUFFERING, PLAYING = "idle", "buffering", "playing"

    def __init__(self, engine: Engine, cfg: dict, sink_factory: Callable[[int, int], object],
                 on_event: Callable[[str, dict], None] | None = None):
        self.engine, self.cfg = engine, cfg
        self.policy = ChunkPolicy.from_cfg(cfg["chunking"])
        self.sink_factory = sink_factory
        self.on_event = on_event or (lambda kind, data: None)
        self.chunker = Chunker(self.policy)
        self.q: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.error: str | None = None
        self.sink = None
        self.ring: RingBuffer | None = None
        self._turn: Turn | None = None                  # the turn text is being pushed into
        self._turns: deque[Turn] = deque()              # turns with audio still to play
        self._ids = 0
        self._busy = 0                                  # pieces queued or being synthesized
        self._state = self.IDLE
        self._need = 0
        self._last_activity = 0.0
        self._speaking = False
        self._last_fill = 0.0                           # when the audio callback last ran
        self._worker: threading.Thread | None = None

    # ---- lifecycle ----
    def start(self) -> None:
        self._worker = threading.Thread(target=self._run, name="tts-worker", daemon=True)
        self._worker.start()

    def close(self) -> None:
        self.cancel()
        self.q.put(("quit",))
        if self._worker:
            self._worker.join(5)
        if self.sink is not None:
            self.sink.close()

    @property
    def sample_rate(self) -> int:
        return self.engine.sample_rate

    # ---- the interface ----
    def push_text(self, text: str, gain: float = 1.0) -> None:
        if not text:
            return
        now = time.monotonic()
        with self.lock:
            t = self._turn
            if t is None or t.flushed:
                self._ids += 1
                t = self._turn = Turn(self._ids, gain, now, queued_behind=bool(self._turns))
                self._turns.append(t)
                self.chunker.reset()
                self.q.put(("open",))
            t.text += text
            for piece in self.chunker.push(text, now):
                self._enqueue(t, piece, now)

    def flush(self) -> None:
        """No more text for this turn: speak whatever is left."""
        with self.lock:
            t = self._turn
            if t is None or t.flushed:
                return
            for piece in self.chunker.flush():
                self._enqueue(t, piece, time.monotonic())
            t.flushed = True
            self.q.put(("end", t))

    def drop_partial(self) -> None:
        """End the turn being written without its unfinished fragment: pieces already handed to
        synthesis are still spoken. For a reply that was cut off before the LLM finished it, so
        the next reply is not glued onto half a sentence."""
        with self.lock:
            t = self._turn
            if t is None or t.flushed:
                return
            self.chunker.reset()
            t.flushed = True
            self.q.put(("end", t))

    def cancel(self) -> None:
        """Stop now: drop queued text and audio; playback goes silent within one block."""
        with self.lock:
            turns = list(self._turns)
            for t in turns:
                t.stop.set()
                t.cancelled = True
            self._turn = None
            self._turns.clear()
            self.chunker.reset()
            try:
                while True:
                    self.q.get_nowait()
            except queue.Empty:
                pass
            self._busy = 0
            if self.ring is not None:
                self.ring.clear()
            self._state = self.IDLE
        for t in turns:
            self._finish(t)
        self._set_speaking(False)

    def say(self, text: str, gain: float = 1.0) -> None:
        self.push_text(text, gain)
        self.flush()

    @property
    def speaking(self) -> bool:
        """Audio of a turn is being played (from its first sample until it drained)."""
        return self._speaking

    @property
    def idle(self) -> bool:
        """Nothing pending: no text waiting, nothing being synthesized, nothing left to play."""
        with self.lock:
            return not self._turns and self._busy == 0

    # ---- internals: caller side ----
    def _enqueue(self, t: Turn, piece: str, now: float) -> None:
        piece = clean(piece)
        if not re.search(r"\w", piece):
            return
        if t.t_first_piece is None:
            t.t_first_piece = now
        self._busy += 1
        self.q.put(("piece", t, piece, now))

    def _finish(self, t: Turn) -> None:
        if t.t_end is None:
            t.t_end = time.monotonic()
            self.on_event("turn", t.summary(self.sample_rate))

    def _set_speaking(self, on: bool, text: str = "") -> None:
        if on != self._speaking:
            self._speaking = on
            self.on_event("speaking", dict(speaking=on, text=text))

    # ---- worker thread ----
    def _run(self) -> None:
        try:
            self.engine.load()
            sink_factory = self.sink_factory
        except Exception as e:  # noqa: BLE001
            # No voice (model files missing, no audio device...): say so, then keep the timing of
            # speech with silence so nothing that waits for the companion to finish hangs.
            self.error = f"{type(e).__name__}: {e}"
            self.on_event("error", dict(error=self.error))
            self.engine = SilentEngine()
            sink_factory = ClockSink
        sr = self.engine.sample_rate
        self.ring = RingBuffer(int(float(self.cfg["ring_s"]) * sr))
        self._prebuffer = int(float(self.cfg["prebuffer_ms"]) / 1000 * sr)
        self._jitter = int(float(self.cfg["jitter_ms"]) / 1000 * sr)
        self.ring_rate, self.block_samples = sr, int(float(self.cfg["block_ms"]) / 1000 * sr)
        try:
            self.sink = sink_factory(sr, self.block_samples)
        except Exception as e:  # noqa: BLE001
            self.error = f"audio output: {type(e).__name__}: {e}"
            self.on_event("error", dict(error=self.error))
            self.sink = ClockSink(sr, self.block_samples)
        self.ready.set()
        self.on_event("ready", dict(engine=self.engine.name, sample_rate=sr))
        close_after = float(self.cfg["close_after_s"])
        stall_s = float(self.cfg["stall_restart_s"])
        while True:
            with self.lock:
                writing = self._turn is not None and not self._turn.flushed
            # while a reply is still being written, wake often enough to honour idle_flush_s
            timeout = (self.policy.idle_flush_s / 2 if writing
                       else min(close_after, stall_s) if self.sink.running else None)
            try:
                try:
                    msg = self.q.get(timeout=timeout)
                except queue.Empty:
                    self._poll(close_after, stall_s)
                    continue
                if msg[0] == "quit":
                    return
                self._handle(msg)
            except Exception as e:  # noqa: BLE001 - this thread must survive: it is the only voice
                print(f"[tts] worker error: {type(e).__name__}: {e}", flush=True)

    def _handle(self, msg: tuple) -> None:
        kind = msg[0]
        if kind == "open":
            self._ensure_sink()
        elif kind == "piece":
            self._synth(*msg[1:])
        elif kind == "end":
            t = msg[1]
            with self.lock:
                done = False
                if not t.cancelled:
                    t.synth_done = True
                    t.end_pos = self.ring.w
                    done = t.start_pos is None                  # nothing speakable in this turn
                    if done and t in self._turns:
                        self._turns.remove(t)
                nothing_left = not self._turns
            if done:
                self._finish(t)
                if nothing_left:
                    self._set_speaking(False)

    def _poll(self, close_after: float, stall_s: float) -> None:
        now = time.monotonic()
        with self.lock:
            t = self._turn
            if t is not None and not t.flushed:
                for piece in self.chunker.poll(now):
                    self._enqueue(t, piece, now)
                if now - self.chunker.t_last > self.policy.turn_timeout_s:
                    for piece in self.chunker.flush():
                        self._enqueue(t, piece, now)
                    t.flushed = True
                    self.q.put(("end", t))
            idle = not self._turns and self._busy == 0
            stalled = (self.sink.running and self.ring.available() > 0 and now - self._last_fill > stall_s)
        if stalled:                       # the device stopped asking for audio (unplugged, reset)
            print(f"[tts] audio output stalled for {stall_s:.1f} s; reopening it", flush=True)
            self._close_sink()
            self._ensure_sink()
        elif idle and self.sink.running and now - self._last_activity > close_after:
            self._close_sink()

    def _ensure_sink(self) -> None:
        if not self.sink.running:
            self._last_fill = time.monotonic()
            try:
                self.sink.open(self._fill)
            except Exception as e:  # noqa: BLE001 - no usable output device: keep the timing, silently
                self.error = f"audio output: {type(e).__name__}: {e}"
                self.on_event("error", dict(error=self.error))
                self.sink = ClockSink(self.ring_rate, self.block_samples)
                self.sink.open(self._fill)
        self._last_activity = time.monotonic()

    def _close_sink(self) -> None:
        try:
            self.sink.close()
        except Exception as e:  # noqa: BLE001 - a dead device may fail to close
            print(f"[tts] closing the audio output failed: {e}", flush=True)

    def _synth(self, t: Turn, piece: str, emitted: float) -> None:
        if t.stop.is_set():
            return
        self._ensure_sink()
        t0 = time.monotonic()
        first = None
        n = 0
        ok = True
        try:
            for frame in self.engine.stream(piece, t.stop):
                if first is None:
                    first = time.monotonic()
                    with self.lock:
                        if t.stop.is_set():
                            ok = False
                            break
                        if t.start_pos is None:
                            t.start_pos = self.ring.w
                            t.t_first_frame = first
                if not self.ring.write(frame, t.stop, t.gain):
                    ok = False
                    break
                n += len(frame)
        except Exception as e:  # noqa: BLE001
            print(f"[tts] synthesis failed: {e}", flush=True)
        t1 = time.monotonic()
        with self.lock:
            if not t.cancelled:                 # cancel() already reset the count to zero
                self._busy = max(0, self._busy - 1)
            if ok and not t.cancelled:
                t.pieces.append(dict(text=piece, words=len(piece.split()), queued_s=round(t0 - emitted, 3),
                                     first_frame_s=None if first is None else round(first - t0, 3),
                                     synth_s=round(t1 - t0, 3), audio_s=round(n / self.sample_rate, 3)))
        self._last_activity = t1

    # ---- audio thread ----
    def _fill(self, out: np.ndarray, now: float, delay: float) -> None:
        """Called once per block by the sink: plays, prebuffers, and accounts for gaps."""
        ring, n, events = self.ring, len(out), []
        self._last_fill = time.monotonic()
        with self.lock:
            self._retire(events)
            if self._state == self.IDLE and ring.available() > 0:
                self._state, self._need = self.BUFFERING, self._prebuffer
            if self._state == self.BUFFERING:
                more = self._more()
                if ring.available() >= self._need or (ring.available() > 0 and not more):
                    self._state = self.PLAYING
                else:
                    out[:] = 0
                    cur = self._turns[0] if self._turns else None
                    if cur is not None and cur.t_first_audio is not None and more:
                        self._account_gap(cur, n)
                    if not self._turns:
                        self._state = self.IDLE
            if self._state == self.PLAYING:
                r0 = ring.r
                got = ring.read_into(out)
                if got < n:
                    out[got:] = 0
                for t in self._turns:                    # a turn's first sample in this block
                    if t.start_pos is not None and t.t_first_audio is None and r0 <= t.start_pos < r0 + max(got, 1):
                        t.t_first_audio = now + (t.start_pos - r0) / self.sample_rate
                        t.device_delay_s = delay
                        events.append(("on", t))
                self._retire(events)
                if got < n:
                    if self._more():
                        self._state, self._need = self.BUFFERING, self._jitter
                        cur = self._turns[0]
                        if cur.t_first_audio is not None:
                            self._account_gap(cur, n - got, new=True)
                    else:
                        self._state = self.IDLE
            still = bool(self._turns)
        for kind, t in events:
            if kind == "on":
                self._set_speaking(True, t.text)
            else:
                self._finish(t)
        if not still:                            # also after a turn removed by the worker
            self._set_speaking(False)

    def _more(self) -> bool:
        """More audio is coming for what is queued (a turn still being synthesized)."""
        return any(not t.synth_done for t in self._turns)

    def _retire(self, events: list) -> None:
        """Drop turns whose audio has been fully played."""
        r = self.ring.r
        while self._turns and self._turns[0].synth_done and self._turns[0].end_pos is not None                 and r >= self._turns[0].end_pos:
            events.append(("done", self._turns.popleft()))

    def _account_gap(self, t: Turn, samples: int, new: bool = False) -> None:
        """A silent block inside a turn: synthesis behind (underrun) or waiting for text (starved)."""
        s = samples / self.sample_rate
        if self._busy > 0 or t.flushed:
            t.underruns += int(new)
            t.underrun_s += s
        else:
            t.starved += int(new)
            t.starved_s += s


def make_tts(cfg: dict, root: Path, speaker: bool, on_event=None) -> StreamingTTS:
    """The runtime's speech output: Pocket TTS to the speaker, or (speaker off) the silent
    engine on a real-time clock, so turn timing stays honest without sound."""
    if speaker:
        engine: Engine = PocketEngine(cfg, root)
        sink = lambda sr, block: SoundDeviceSink(sr, block, cfg["device_latency"])  # noqa: E731
    else:
        engine = SilentEngine()
        sink = lambda sr, block: ClockSink(sr, block)  # noqa: E731
    return StreamingTTS(engine, cfg, sink, on_event)
