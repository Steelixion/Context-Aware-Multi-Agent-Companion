"""Wires everything together. All coordination is asyncio; heavy work lives in other
processes (vision, LLM server) or executor threads (STT/TTS/embeddings/LanceDB)."""
from __future__ import annotations

import asyncio
import multiprocessing as mp
import queue
import threading
import time
from dataclasses import dataclass, field

from . import settings as app_settings
from .agents.companion import CompanionAgent
from .agents.memory import MemoryAgent
# Deterministic Safety Agent: DISABLED. The LLM (Wake Agent) is the only responder to drowsiness.
# The module stays in the tree; a deterministic layer comes back through app/safety/extension.py.
# from .agents.safety import SafetyAgent, all_alert_lines
from .agents.wake import WakeAgent
from .audio.arbiter import AudioArbiter
from .audio.emotion import EmotionClassifier
from .audio.stt import SpeechListener
from .audio.tts import make_tts
from .bus import Bus
from .config import Config
from .db.relational import Database
from .db.vector_store import MemoryStore
from .drowsiness.window import Baseline
from .llm.client import LLMClient
from .memory.embeddings import Embedder
from .safety.extension import make_safety_layer
from .state import Session
from .vision import worker as vision_worker


@dataclass
class Runtime:
    cfg: Config
    bus: Bus = field(default_factory=Bus)
    tasks: list = field(default_factory=list)
    ui_frames: bool = False          # the Slint UI: camera previews through shared memory
    http_previews: bool = True       # the web dashboard / evaluation API: JPEG previews on the bus

    async def start(self) -> None:
        cfg = self.cfg
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        self.settings = app_settings.load()
        self.settings["_root"] = str(app_settings.ROOT)
        self.settings["_data_dir"] = str(cfg.data_dir)
        loop = asyncio.get_running_loop()
        self.loop = loop

        self.db = Database(cfg.sqlite_path)
        await self.db.open()
        user = await self.db.first_user()
        uid = user["user_id"] if user else await self.db.create_user("Driver")
        user = await self.db.get_user(uid)
        rid = await self.db.start_record(uid)
        self.session = Session(user_id=uid, record_id=rid, name=user["display_name"], lang="en")
        self.profile = await self.db.latest_profile(uid)   # driver's last enrollment, if any
        baseline = Baseline.from_dict(self.profile)          # None for a missing or old-style profile
        self.calibration: dict = dict(state="calibrated" if baseline else "not_calibrated",
                                      progress=1.0 if baseline else 0.0, stored=baseline is not None,
                                      source=baseline.source if baseline else {})

        self.embedder = await loop.run_in_executor(None, Embedder, cfg.embed_model)
        self.store = await loop.run_in_executor(None, MemoryStore, str(cfg.lance_path), self.embedder)
        self.llm = LLMClient(cfg.llm_url, cfg.llm_model, self.settings["llm"]["request_extra"])
        self.llm_online = False
        # Pocket TTS to the speaker; with the speaker off, the same streaming path on silence
        self.tts = make_tts(self.settings["tts"], app_settings.ROOT, speaker=cfg.enable_speaker)
        self.arbiter = AudioArbiter(self.bus, self.session, self.tts, cfg.chat_mute_seconds)
        await self.arbiter.start()

        self.companion = CompanionAgent(self.bus, self.session, self.llm, self.store, self.arbiter)
        # self.safety = SafetyAgent(cfg, self.bus, self.session, self.arbiter, self.db,
        #                           self.companion.cancel, nudge=self.nudge_companion)
        self.safety_layer = make_safety_layer(self.settings)   # extension point, disabled by default
        self.wake = WakeAgent(self.settings, self.bus, self.session, self.llm, self.arbiter, self.db,
                              decide=self.episode_decision, cancel_companion=self.companion.cancel)
        self.companion.wake = self.wake                        # driver speech goes to it during episodes
        self.memory = MemoryAgent(cfg, self.bus, self.session, self.llm, self.store)
        for coro, name in [(self.wake.run(), "wake"), (self.companion.run(), "companion"),
                           (self.memory.run(), "memory"),
                           (self._telemetry(), "telemetry"),
                           # (self.safety.run(), "safety"),       # Safety Agent disabled
                           (self._vision_events(), "vision-events"), (self._llm_watch(), "llm-watch"),
                           (self._driver_voice(), "driver-voice")]:
            self.tasks.append(asyncio.create_task(coro, name=name))

        # vision runs in a separate process; daemon threads bridge its queues to the bus
        ctx = mp.get_context("spawn")
        self.vq, self.pq, self.rq, self.cq, self.eq = (ctx.Queue(maxsize=8), ctx.Queue(maxsize=2),
                                                      ctx.Queue(maxsize=2), ctx.Queue(), ctx.Queue())
        self.frames = None
        if self.ui_frames:
            from .ui.frames import FrameChannel
            u = self.settings["ui"]
            self.frames = FrameChannel(u["preview_width"], u["preview_height"], create=True)
        vcfg = cfg.vision_dict() | dict(settings=self.settings,
                                        baseline=baseline.to_dict() if baseline else None,
                                        http_previews=self.http_previews,
                                        frame_channel=None if self.frames is None else dict(
                                            name=self.frames.name, width=self.frames.width,
                                            height=self.frames.height))
        self.vproc = ctx.Process(target=vision_worker.main,
                                 args=(self.vq, self.pq, self.cq, self.eq, vcfg, self.rq),
                                 daemon=True, name="vision")
        self.vproc.start()
        self._stop = threading.Event()
        for q, topic in ((self.vq, "telemetry"), (self.pq, "frame"), (self.rq, "frame_raw"),
                         (self.eq, "vision_event")):
            threading.Thread(target=self._bridge, args=(q, topic), daemon=True).start()

        self.listener = None
        if cfg.enable_mic:
            self.listener = SpeechListener(self.bus, loop, self.arbiter, self.session,
                                           cfg.asr_model_dir, EmotionClassifier(cfg.ser_model),
                                           cfg.asr_threads, cfg.vad_model, cfg.vad_threshold,
                                           cfg.mic_source)
            self.listener.start()

    def _bridge(self, q, topic: str) -> None:
        while not self._stop.is_set():
            try:
                item = q.get(timeout=0.5)
            except queue.Empty:
                continue
            except (EOFError, OSError):   # vision process gone; the safety watchdog reports it
                return
            try:
                self.loop.call_soon_threadsafe(self.bus.publish, topic, item)
            except RuntimeError:          # event loop closed during shutdown
                return

    async def _vision_events(self) -> None:
        """Events from the vision process: enrollment (store the baseline, tell the UI) and
        drowsiness episodes (to the safety extension point, then the Wake Agent via the bus)."""
        q = self.bus.subscribe("vision_event", maxsize=512)
        while True:
            ev = await q.get()
            kind = ev.get("type")
            try:
                if kind == "drowsiness":
                    await self.safety_layer.on_drowsiness(ev["event"])
                    self.bus.publish("drowsiness", ev)
                elif kind == "enrollment_progress":
                    self.calibration = dict(state="enrolling", progress=ev.get("progress", 0.0),
                                            hint=ev.get("hint", ""), stored=self.profile is not None)
                    self.bus.publish("calibration", self.calibration)
                elif kind == "enrollment":
                    await self._enrolled(ev)
            except Exception as e:  # noqa: BLE001 - one bad event must not stop the bridge
                print(f"[runtime] vision event {kind} failed: {e}", flush=True)

    async def _enrolled(self, ev: dict) -> None:
        b = ev["baseline"]
        if ev.get("ok"):
            try:
                await self.db.save_profile(self.session.user_id,
                                           dict(b, created_at=time.time(), frames=ev.get("frames", 0)))
                self.profile = b
            except Exception as e:  # noqa: BLE001
                print(f"[runtime] could not save the baseline: {e}", flush=True)
        self.calibration = dict(state="calibrated" if ev.get("ok") else "failed", progress=1.0,
                                frames=ev.get("frames", 0), source=b.get("source", {}),
                                stored=self.profile is not None, ts=time.time())
        self.bus.publish("calibration", self.calibration)

    async def _telemetry(self) -> None:
        """Keep the session's view of the driver current (the companion's tone uses it), feed the
        safety extension point and publish the compact state for the UI."""
        q = self.bus.subscribe("telemetry", maxsize=8)
        last_state = None
        while True:
            tel = await q.get()
            self.session.telemetry = tel
            await self.safety_layer.on_telemetry(tel)
            state = (tel.get("state"), tel.get("drowsiness_level"), (tel.get("position") or {}).get("state"))
            if state != last_state:
                last_state = state
                self.bus.publish("state", dict(state=state[0], level=state[1], position=state[2],
                                               episode=tel.get("episode")))

    async def _driver_voice(self) -> None:
        """The VAD's speaking on/off: the Wake Agent waits while the driver answers."""
        q = self.bus.subscribe("vad", maxsize=64)
        while True:
            msg = await q.get()
            self.wake.on_driver_voice(bool(msg.get("speaking")))

    async def _llm_watch(self, every: float = 10.0) -> None:
        """Keep the LLM server's availability current (dashboard chip) without blocking requests."""
        while True:
            online = await self.llm.available()
            if online != self.llm_online:
                self.llm_online = online
                self.bus.publish("llm", dict(online=online))
            await asyncio.sleep(every)

    def set_sim(self, mode: str) -> None:
        self.cq.put({"type": "sim", "mode": mode})

    def nudge_companion(self, prompt: str) -> None:
        self.bus.publish("speech", dict(text=prompt, lang="en", emotion="neutral", source="safety"))

    def calibrate(self) -> None:
        """Start enrollment: the driver stands in front of the camera (see app/drowsiness/enrollment.py)."""
        self.calibration = dict(self.calibration, state="enrolling", progress=0.0)
        self.cq.put({"type": "enroll"})
        self.bus.publish("calibration", self.calibration)

    # ---- commands from the UI (app/ui/presenter.py BackendPort) ----
    def start_enrollment(self) -> None:
        self.calibrate()

    def cancel_enrollment(self) -> None:
        self.cq.put({"type": "cancel_enroll"})
        baseline = Baseline.from_dict(self.profile)
        self.calibration = dict(state="calibrated" if baseline else "not_calibrated",
                                progress=1.0 if baseline else 0.0, stored=baseline is not None,
                                source=baseline.source if baseline else {})
        self.bus.publish("calibration", self.calibration)

    def cancel_speech(self) -> None:
        """The driver pressed "stop talking": drop the reply in progress and anything queued."""
        self.companion.cancel()
        if self.wake.turn and not self.wake.turn.done():
            self.wake.turn.cancel()
        self.arbiter.cancel()

    def clear_memory(self) -> None:
        async def go():
            for m in await self.store.list(self.session.user_id):
                await self.store.delete(self.session.user_id, m["memory_id"])
            self.bus.publish("memory", dict(cleared=True))
        self.tasks.append(asyncio.create_task(go(), name="clear-memory"))

    def episode_decision(self, episode_id: str, action: str) -> None:
        """The Wake Agent's decision on a candidate: 'dismiss' (false positive) or 'confirm'."""
        self.cq.put({"type": "episode", "action": action, "episode_id": episode_id})

    async def stop(self) -> None:
        self._stop.set()
        if self.listener:
            self.listener.stop()
        try:
            await self.memory.flush()
        except Exception:  # noqa: BLE001
            pass
        # cancel an in-flight reply and every agent, and wait for them, before closing the
        # LLM client and the database they use
        self.companion.cancel()
        if self.wake.ep is not None:
            try:
                await self.db.episode_update(self.wake.ep.episode_id, ended_at=time.time(), end_reason="shutdown")
            except Exception:  # noqa: BLE001
                pass
        running = [t for t in (*self.tasks, self.companion.task, self.wake.turn) if t is not None]
        for t in running:
            t.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        await self.arbiter.stop()
        if self.vproc.is_alive():
            self.vproc.terminate()
            await asyncio.get_running_loop().run_in_executor(None, self.vproc.join, 5)
        await self.db.end_record(self.session.record_id)
        await self.llm.close()
        await self.db.close()
        if self.frames is not None:
            self.frames.close()
