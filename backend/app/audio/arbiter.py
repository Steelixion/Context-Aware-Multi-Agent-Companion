"""Audio arbiter: the one voice. Agents stream text into it; it speaks through StreamingTTS
(push_text / flush / cancel) and reports speaking on/off and per-turn TTS metrics on the bus.

Safety warnings preempt: they cancel whatever is being said and mute chat for a while.
"""
from __future__ import annotations

import asyncio
import time

from ..bus import Bus
from ..state import Session
from .tts import StreamingTTS


class AudioArbiter:
    def __init__(self, bus: Bus, session: Session, tts: StreamingTTS, chat_mute_seconds: float = 10.0):
        self.bus, self.session, self.tts = bus, session, tts
        self.chat_mute = chat_mute_seconds
        self.loop: asyncio.AbstractEventLoop | None = None
        self.last_turn: dict | None = None

    async def start(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.tts.on_event = self._from_tts_thread
        self.tts.start()                  # loads the voice model on its own thread

    async def stop(self) -> None:
        await asyncio.get_running_loop().run_in_executor(None, self.tts.close)

    # ---- the interface the agents use ----
    def push_text(self, text: str, gain: float = 1.0) -> None:
        """Streamed reply text, any granularity (LLM tokens). Muted during a safety hold."""
        if not self.session.safety_active:
            self.tts.push_text(text, gain)

    def flush(self) -> None:
        """The reply is complete: speak what is left."""
        self.tts.flush()

    def drop_partial(self) -> None:
        """The reply was cut off: keep what is already being spoken, drop its unfinished end."""
        self.tts.drop_partial()

    async def say(self, text: str, lang: str = "en", gain: float = 1.0) -> None:
        """A whole line (English; `lang` is kept for the callers' signature)."""
        self.push_text(text, gain)
        self.flush()

    def cancel(self) -> None:
        """Barge-in or a new turn: stop speaking now and drop anything queued."""
        self.tts.cancel()

    async def preempt(self, text: str, lang: str = "en") -> None:
        """Stop everything, mute chat for chat_mute_seconds, speak the warning."""
        self.session.safety_hold_until = time.time() + self.chat_mute
        self.tts.cancel()
        self.tts.say(text)

    @property
    def speaking(self) -> bool:
        return self.tts.speaking

    @property
    def idle(self) -> bool:
        """Nothing playing, being synthesized or waiting to be said."""
        return self.tts.idle

    @property
    def engine_name(self) -> str:
        return self.tts.engine.name

    # ---- events from the TTS threads ----
    def _from_tts_thread(self, kind: str, data: dict) -> None:
        if self.loop is None:
            return
        try:
            self.loop.call_soon_threadsafe(self._on_tts, kind, data)
        except RuntimeError:              # loop closed during shutdown
            pass

    def _on_tts(self, kind: str, data: dict) -> None:
        if kind == "speaking":
            self.bus.publish("audio", dict(speaking=data["speaking"], text=data.get("text", "")))
        elif kind == "turn":
            self.last_turn = {k: v for k, v in data.items() if k != "piece_detail"}
            self.bus.publish("tts", dict(kind="turn", **self.last_turn))
            if data.get("pieces"):
                print(f"[tts] turn {data['turn']}: ttfa {data['ttfa_s']} s, rtf {data['rtf']}, "
                      f"{data['pieces']} piece(s), underruns {data['underruns']} ({data['underrun_s']} s)"
                      + (" (cancelled)" if data["cancelled"] else ""), flush=True)
        elif kind == "ready":
            print(f"[tts] {data['engine']} ready ({data['sample_rate']} Hz)", flush=True)
            self.bus.publish("tts", dict(kind="ready", **data))
        elif kind == "error":
            print(f"[tts] unavailable: {data['error']}", flush=True)
            self.bus.publish("tts", dict(kind="error", **data))
