"""Watches the running app: samples what the CPU budget cares about, sheds or restores load
(budget.Governor), restarts a vision process that stopped reporting, re-checks the hardware, and
publishes the numbers on the "metrics" topic (the debug overlay; DC_METRICS_LOG=<file> also
appends them as JSON lines, which eval/load_test.py reads)."""
from __future__ import annotations

import asyncio
import json
import os
import time
from collections import deque

from . import hardware
from .budget import Governor, fmt_cpus, log_line, plan as make_plan


def percentile(values, q: float) -> float | None:
    v = sorted(values)
    return None if not v else v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


class VisionStats:
    """Frame rate and processing time from the vision process's telemetry. The frame counter
    makes the rate right even when the bus drops telemetry the app was too busy to read."""

    def __init__(self, window_s: float):
        self.window = window_s
        self.samples: deque = deque()          # (time, frame counter, processing ms)
        self.last_at: float | None = None

    def add(self, now: float, frame_n: int | None, proc_ms: float | None) -> None:
        self.last_at = now
        if frame_n is None:
            return
        if self.samples and frame_n < self.samples[-1][1]:
            self.samples.clear()               # the vision process was restarted
        self.samples.append((now, frame_n, proc_ms))
        while self.samples and now - self.samples[0][0] > self.window:
            self.samples.popleft()

    def read(self, now: float) -> tuple[float | None, float | None]:
        """(frames per second, p95 processing ms) over the window; None until half of it is filled."""
        if len(self.samples) < 2 or now - self.samples[0][0] < self.window / 2:
            return None, None
        t0, n0, _ = self.samples[0]
        n1 = self.samples[-1][1]
        # measured up to now, so a stalled vision process shows a falling rate
        fps = (n1 - n0) / max(1e-6, now - t0)
        return fps, percentile([p for _, _, p in self.samples if p is not None], 0.95)


class ResourceMonitor:
    def __init__(self, runtime, cfg: dict, frame_budget_ms: float, log=log_line):
        self.rt, self.cfg, self.log = runtime, cfg, log
        g, w = cfg["governor"], cfg["watchdog"]
        self.sample_s = float(g["sample_s"])
        self.governor = Governor(g, frame_budget_ms)
        self.vision = VisionStats(float(g["window_s"]))
        self.frame_budget_ms = frame_budget_ms
        self.watchdog = w
        self.clock_probe = hardware.ClockProbe()
        self.loop_lag_s = 0.0
        self.vision_started_at = time.monotonic()
        self.vision_restarts = 0
        self.stt_last_s: float | None = None
        self._procs: dict = {}
        self._jsonl = os.getenv("DC_METRICS_LOG") or None
        self._out = None
        self.latest: dict = {}

    # ---- feeds ----
    async def watch_telemetry(self) -> None:
        q = self.rt.bus.subscribe("telemetry", maxsize=64)
        while True:
            tel = await q.get()
            self.vision.add(time.monotonic(), tel.get("frame_n"), tel.get("proc_ms"))

    async def watch_speech(self) -> None:
        q = self.rt.bus.subscribe("speech", maxsize=16)
        while True:
            msg = await q.get()
            if msg.get("stt_s") is not None:
                self.stt_last_s = msg["stt_s"]
                self.record(dict(event="transcript", ts=time.time(), stt_s=msg["stt_s"],
                                 audio_s=msg.get("audio_s")))

    async def watch_replies(self) -> None:
        """When the voice starts and each finished turn's numbers, for the metrics log."""
        q = self.rt.bus.subscribe("audio", maxsize=64)
        while True:
            msg = await q.get()
            if msg.get("speaking"):
                self.record(dict(event="voice_on", ts=time.time()))

    async def watch_chat(self) -> None:
        """Who answered what (companion or wake agent), for the metrics log only."""
        q = self.rt.bus.subscribe("chat", maxsize=64)
        while True:
            msg = await q.get()
            if msg.get("final"):
                self.record(dict(event="chat", ts=time.time(), role=msg.get("role"),
                                 by=msg.get("source") or "companion", interrupted=bool(msg.get("interrupted")),
                                 text=str(msg.get("text", ""))[:200]))

    async def watch_turns(self) -> None:
        q = self.rt.bus.subscribe("tts", maxsize=64)
        while True:
            msg = await q.get()
            if msg.get("kind") == "turn":
                self.record(dict(msg, event="turn", ts=time.time()))

    def record(self, row: dict) -> None:
        if self._out:
            self._out.write(json.dumps(row) + "\n")
            self._out.flush()

    # ---- sampling ----
    def _usage(self, pids: dict) -> dict:
        """CPU % (100 = one logical CPU, since the last sample) and resident MB per process."""
        import psutil
        out = {}
        for name, pid in pids.items():
            if not pid:
                continue
            try:
                p = self._procs.get(name)
                if p is None or p.pid != pid:
                    p = self._procs[name] = psutil.Process(pid)
                    p.cpu_percent()
                out[name] = dict(cpu=round(p.cpu_percent(), 1), rss_mb=p.memory_info().rss // 2**20)
            except psutil.Error:
                self._procs.pop(name, None)
        return out

    def sample(self, now: float) -> dict:
        rt = self.rt
        fps, p95 = self.vision.read(now)
        server = rt.llm_server
        tts = rt.arbiter.last_turn or {}
        data = dict(ts=time.time(), plan=None, vision_fps=None if fps is None else round(fps, 2),
                    vision_p95_ms=None if p95 is None else round(p95, 1), loop_lag_ms=round(self.loop_lag_s * 1000, 1),
                    processes=self._usage(dict(app=os.getpid(), vision=rt.vision_pid,
                                               llm=server.pid if server else None)),
                    clock=self.clock_probe.sample(), load_level=self.governor.level,
                    load_steps=self.governor.active, vision_restarts=self.vision_restarts,
                    llm_mode=server.mode if server else "off", llm_restarts=server.restarts if server else 0,
                    stt_last_s=self.stt_last_s, llm_last=rt.llm.last_stats,
                    tts_last={k: tts.get(k) for k in ("turn", "ttfa_s", "rtf", "underruns", "underrun_s")} if tts else None,
                    audio_dropped_s=rt.listener.dropped_audio_s if rt.listener else 0.0)
        if rt.plan is not None:
            data["plan"] = rt.plan.to_dict()
        return data

    def lines(self, d: dict) -> list[str]:
        """The debug overlay's text."""
        def n(v, fmt="{:.0f}"):
            return "—" if v is None else fmt.format(v)
        out = []
        p = self.rt.plan
        if p is not None:
            t = p.threads
            out.append(f"budget: tier {p.tier}, {p.cpus} CPUs | threads llm {t['llm']}, stt {t['stt']}, tts {t['tts']}")
            out.append(f"CPUs: vision {fmt_cpus(p.affinity['vision'])} | llm {fmt_cpus(p.affinity['llm'])} | "
                       f"app {fmt_cpus(p.affinity['main'])}")
        out.append(f"vision: {n(d['vision_fps'], '{:.1f}')} fps, p95 {n(d['vision_p95_ms'])} ms "
                   f"(limit {self.frame_budget_ms:.0f})")
        out.append("CPU %: " + ", ".join(f"{k} {v['cpu']:.0f}" for k, v in d["processes"].items()) + " (100 = 1 CPU)")
        out.append("RAM MB: " + ", ".join(f"{k} {v['rss_mb']}" for k, v in d["processes"].items()))
        tts = d["tts_last"] or {}
        out.append(f"speech: to text {n(d['stt_last_s'], '{:.1f} s')} | voice rtf {n(tts.get('rtf'), '{:.2f}')}, "
                   f"first audio {n(tts.get('ttfa_s'), '{:.1f} s')}, gaps {n(tts.get('underruns'))}")
        llm = d["llm_last"] or {}
        out.append(f"llm: {d['llm_mode']} | first token {n(llm.get('ttft_s'), '{:.1f} s')}, "
                   f"{n(llm.get('tok_s'))} tok/s | restarts {d['llm_restarts']}")
        clock = d["clock"]
        extra = f", {clock['temp_c']:.0f} °C" if clock.get("temp_c") is not None else ""
        if clock.get("throttle_events"):
            extra += f", {clock['throttle_events']} throttle events"
        out.append(f"clock {n(clock.get('clock_pct'), '{:.0f} %')}{extra} | loop lag {d['loop_lag_ms']:.0f} ms | "
                   f"vision restarts {d['vision_restarts']}")
        if self.governor.level:
            out.append(f"load shedding {self.governor.level}: {', '.join(self.governor.active)} ({self.governor.reason})")
        return out

    # ---- watchdog ----
    def vision_stalled(self, now: float) -> str | None:
        if not self.rt.vision_alive():
            return "the vision process exited"
        started = self.vision_started_at
        if self.vision.last_at is None or self.vision.last_at < started:
            grace = float(self.watchdog["vision_start_grace_s"])
            return f"no telemetry {grace:.0f} s after starting" if now - started > grace else None
        limit = float(self.watchdog["vision_timeout_s"])
        return f"no telemetry for {limit:.0f} s" if now - self.vision.last_at > limit else None

    def check_vision(self, now: float) -> None:
        why = self.vision_stalled(now)
        if why is None or self.vision_restarts >= int(self.watchdog["max_restarts"]):
            return
        self.vision_restarts += 1
        self.log(f"[watchdog] {why}: restarting the vision process (restart {self.vision_restarts})")
        self.vision_started_at = now
        self.vision.samples.clear()
        self.rt.restart_vision()
        if self.vision_restarts >= int(self.watchdog["max_restarts"]):
            self.rt.bus.publish("agent_error", dict(error="vision_failed"))

    # ---- the loops ----
    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        next_recheck = loop.time() + float(self.cfg["recheck_s"])
        self._out = open(self._jsonl, "a", encoding="utf-8") if self._jsonl else None
        try:
            while True:
                t0 = loop.time()
                await asyncio.sleep(self.sample_s)
                self.loop_lag_s = max(0.0, loop.time() - t0 - self.sample_s)
                now = time.monotonic()
                try:
                    self.check_vision(now)
                    fps, p95 = self.vision.read(now)
                    if self.governor.update(now, p95, fps, self.loop_lag_s):
                        self.log(f"[budget] load shedding level {self.governor.level} "
                                 f"{self.governor.active}: {self.governor.reason}")
                        self.rt.apply_load(self.governor.active)
                    if loop.time() >= next_recheck:
                        next_recheck = loop.time() + float(self.cfg["recheck_s"])
                        await self.recheck()
                    data = await loop.run_in_executor(None, self.sample, now)
                    self.latest = data
                    self.rt.bus.publish("metrics", dict(lines=self.lines(data), data=data))
                    self.record(data)
                except Exception as e:  # noqa: BLE001 - the watchdog must outlive its own mistakes
                    self.log(f"[budget] monitor error: {type(e).__name__}: {e}")
        finally:
            if self._out:
                self._out.close()
                self._out = None

    async def recheck(self) -> None:
        """Look at the machine again; re-plan if the CPUs this app may use changed."""
        if self.rt.plan is None:
            return
        hw = await asyncio.get_running_loop().run_in_executor(None, self.rt.detect_hardware)
        new = make_plan(hw, self.cfg)
        if new.affinity != self.rt.plan.affinity or new.threads != self.rt.plan.threads:
            self.log(f"[budget] the usable CPUs changed; new plan: {new.summary()}")
            self.rt.apply_plan(new)
