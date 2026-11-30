"""The CPU budget: who gets how many threads, which CPUs and what priority.

`plan()` turns the detected hardware (app/system/hardware.py) and the [budget] config into a
Plan; `apply_process()` puts a plan's placement onto a running process; `Governor` decides when
to shed load and when to take it back. docs/threading.md explains the rules and the
measurements behind them.

The app runs as three processes, and CPU placement (affinity) works per process:
  main     UI, agents, speech-to-text and the voice (their libraries own their thread pools)
  vision   MediaPipe + the TCN (MediaPipe has no thread setting: only affinity limits it)
  llm      llama-server
No real-time priority classes are used anywhere.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import asdict, dataclass, field

from .hardware import Hardware

SHARED = ("llm", "stt", "tts", "vision")            # components with a weight / min / max share
PROCESSES = ("main", "vision", "llm")


@dataclass
class Plan:
    cpus: int                                       # CPUs the app may use (affinity, capped by quota)
    tier: str
    threads: dict                                   # llm, llm_batch, stt, tts, vision, tcn, embed
    affinity: dict                                  # process -> logical CPU list
    priority: dict                                  # process -> above_normal | normal | below_normal
    settings: dict                                  # the tier's settings (preview_every, animation_hz...)
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        t, a = self.threads, self.affinity
        return (f"tier {self.tier} ({self.cpus} CPUs): llm {t['llm']}t (batch {t['llm_batch']}t), stt {t['stt']}t, "
                f"tts {t['tts']}t, vision {t['vision']}; CPUs vision={fmt_cpus(a['vision'])} "
                f"llm={fmt_cpus(a['llm'])} main={fmt_cpus(a['main'])}")

    def to_dict(self) -> dict:
        return asdict(self)


def log_line(text: str) -> None:
    """Flushed at once: these lines report failures and restarts, also when stdout is a file."""
    print(text, flush=True)


def fmt_cpus(cpus: list[int]) -> str:
    out, i = [], 0
    s = sorted(cpus)
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[j] + 1:
            j += 1
        out.append(str(s[i]) if i == j else f"{s[i]}-{s[j]}")
        i = j + 1
    return ",".join(out) or "none"


def mask(cpus: list[int]) -> str:
    return hex(sum(1 << c for c in cpus))


def effective_cpus(hw: Hardware) -> int:
    n = len(hw.usable_cpus)
    if hw.cpu_quota:                                # a cgroup quota limits CPU time, not which CPUs
        n = min(n, max(1, math.floor(hw.cpu_quota)))
    return max(1, n)


def pick_tier(tiers: list[dict], cpus: int) -> dict:
    fitting = [t for t in tiers if cpus >= int(t["min_cpus"])]
    if not fitting:
        raise ValueError("[budget] needs a tier with min_cpus = 1")
    return max(fitting, key=lambda t: int(t["min_cpus"]))


def share_threads(cfg: dict, cpus: int) -> dict:
    """threads = round(cpus * weight / sum of weights), clamped to [min, max]; the LLM is also
    capped at llm_max_share of the CPUs, whatever its weight."""
    shares = cfg["shares"]
    total = sum(float(shares[c]["weight"]) for c in SHARED)
    out = {}
    for c in SHARED:
        s = shares[c]
        n = math.floor(cpus * float(s["weight"]) / total + 0.5)
        n = max(int(s["min"]), min(int(s["max"]), n))
        if c == "llm":
            n = min(n, max(1, math.floor(cpus * float(cfg["llm_max_share"]))))
        out[c] = max(1, min(n, cpus))
    return out


def _kind(core: list[int], hw: Hardware) -> str:
    return "efficiency" if core and core[0] in hw.eff_cpus else "performance"


def _cores(hw: Hardware) -> list[list[int]]:
    usable = set(hw.usable_cpus)
    cores = [[c for c in g if c in usable] for g in hw.cores]
    cores = [g for g in cores if g]
    grouped = {c for g in cores for c in g}
    return cores + [[c] for c in hw.usable_cpus if c not in grouped]     # unknown topology: one each


def vision_core(hw: Hardware, prefer: str) -> list[int]:
    """The physical core vision gets to itself: the last core of the preferred kind. An efficiency
    core is only taken when another one is left (for the rest of the app's spill-over)."""
    cores = _cores(hw)
    eff = [g for g in cores if _kind(g, hw) == "efficiency"]
    perf = [g for g in cores if _kind(g, hw) == "performance"]
    if prefer == "efficiency" and len(eff) >= 2:
        return eff[-1]
    return (perf or eff)[-1]


def plan(hw: Hardware, cfg: dict) -> Plan:
    cpus = effective_cpus(hw)
    tier = pick_tier(cfg["tiers"], cpus)
    th = share_threads(cfg, cpus)
    usable = sorted(hw.usable_cpus)
    notes = []

    cores = _cores(hw)
    vision_set, rest = usable, usable
    if tier["vision_exclusive"] and len(cores) >= int(cfg["vision_exclusive_min_cores"]):
        vision_set = vision_core(hw, cfg["vision_prefers"])
        rest = [c for c in usable if c not in vision_set]
    perf = [c for c in rest if c in hw.perf_cpus]
    perf_cores = [g for g in cores if _kind(g, hw) == "performance" and any(c in rest for c in g)]
    # speech runs on the performance cores when there are at least two left (about 2x faster there)
    main_set = perf if hw.eff_cpus and len(perf_cores) >= 2 else rest
    llm_set = rest

    llm_cores = sum(1 for g in cores if any(c in llm_set for c in g))
    threads = dict(llm=min(th["llm"], llm_cores), stt=th["stt"], tts=th["tts"], vision=th["vision"],
                   tcn=1, embed=1)
    # prompt processing scales with cores better than generation does
    threads["llm_batch"] = max(threads["llm"], min(int(cfg["shares"]["llm"]["max"]), llm_cores, cpus))

    if hw.cpu_quota:
        notes.append(f"cgroup quota {hw.cpu_quota:g} CPUs: thread counts follow the quota")
    if sys.platform != "win32" and cfg["priority"].get("vision") == "above_normal":
        notes.append("Linux: raising vision's priority needs CAP_SYS_NICE (root); the others are lowered instead")
    if len(cores) < 2:
        notes.append("one physical core: nothing can be isolated")
    settings = {k: v for k, v in tier.items() if k not in ("name", "min_cpus")}
    return Plan(cpus=cpus, tier=str(tier["name"]), threads=threads,
                affinity=dict(vision=sorted(vision_set), llm=sorted(llm_set), main=sorted(main_set)),
                priority={p: cfg["priority"][p] for p in PROCESSES}, settings=settings, notes=notes)


# --------------------------------------------------------------------------- environment / processes
def thread_env(blas_threads: int) -> dict:
    n = str(max(1, int(blas_threads)))
    return {"OMP_NUM_THREADS": n, "MKL_NUM_THREADS": n, "OPENBLAS_NUM_THREADS": n, "NUMEXPR_NUM_THREADS": n}


def apply_env(cfg: dict) -> list[str]:
    """Cap the BLAS / OpenMP pools. Must run before numpy or torch are imported; child processes
    inherit it. A value the user set wins."""
    done = []
    for k, v in thread_env(cfg["blas_threads"]).items():
        if k not in os.environ:
            os.environ[k] = v
            done.append(f"{k}={v}")
    return done


def apply_process(pid: int, cpus: list[int] | None, priority: str | None) -> list[str]:
    """Put a running process (all its threads) on `cpus` with `priority`. Returns what could not
    be done, in words; it never raises."""
    import psutil
    problems = []
    try:
        proc = psutil.Process(pid)
        if sys.platform == "win32":
            if cpus:
                proc.cpu_affinity(list(cpus))               # Windows: the whole process
            if priority:
                proc.nice({"above_normal": psutil.ABOVE_NORMAL_PRIORITY_CLASS,
                           "normal": psutil.NORMAL_PRIORITY_CLASS,
                           "below_normal": psutil.BELOW_NORMAL_PRIORITY_CLASS}[priority])
        else:
            # Linux: affinity and niceness belong to threads; new threads inherit their creator's
            for t in proc.threads():
                try:
                    if cpus:
                        os.sched_setaffinity(t.id, set(cpus))
                    if priority == "below_normal" and os.getpriority(os.PRIO_PROCESS, t.id) < 5:
                        os.setpriority(os.PRIO_PROCESS, t.id, 5)
                except ProcessLookupError:
                    continue                                # the thread ended meanwhile
                except PermissionError as e:
                    problems.append(f"pid {pid}: {e} (needs root / CAP_SYS_NICE)")
                    break
    except Exception as e:  # noqa: BLE001 - a budget that cannot be applied must not stop the app
        problems.append(f"pid {pid}: {type(e).__name__}: {e}")
    return problems


# --------------------------------------------------------------------------- shedding load
class Governor:
    """Sheds load one step at a time, in the configured order, while the app is overloaded, and
    gives the steps back one at a time after it has been healthy for a while (hysteresis).

    Overload is judged by what matters: vision keeping up with the model's frame rate, and the
    asyncio loop that drives the agents staying responsive. The model's input rate, the gate and
    the wake agent are never touched by any step.
    """

    def __init__(self, cfg: dict, frame_budget_ms: float):
        self.steps: list[str] = list(cfg["steps"])
        self.high_ms = float(cfg["high"]) * frame_budget_ms
        self.low_ms = float(cfg["low"]) * frame_budget_ms
        self.min_fps = float(cfg["min_fps"])
        self.lag_high = float(cfg["loop_lag_high_s"])
        self.up_after = float(cfg["up_after_s"])
        self.down_after = float(cfg["down_after_s"])
        self.level = 0
        self.reason = ""
        self._bad_since: float | None = None
        self._good_since: float | None = None

    @property
    def active(self) -> list[str]:
        return self.steps[:self.level]

    def update(self, now: float, vision_p95_ms: float | None, vision_fps: float | None,
               loop_lag_s: float) -> bool:
        """Feed one sample; True if the level changed."""
        bad = []
        if vision_p95_ms is not None and vision_p95_ms > self.high_ms:
            bad.append(f"vision p95 {vision_p95_ms:.0f} ms > {self.high_ms:.0f} ms")
        if vision_fps is not None and vision_fps < self.min_fps:
            bad.append(f"vision {vision_fps:.1f} fps < {self.min_fps:g}")
        if loop_lag_s > self.lag_high:
            bad.append(f"event loop {loop_lag_s * 1000:.0f} ms late")
        good = (not bad and (vision_p95_ms is None or vision_p95_ms < self.low_ms)
                and loop_lag_s < self.lag_high / 2)
        if bad:
            self._good_since = None
            self._bad_since = now if self._bad_since is None else self._bad_since
            if now - self._bad_since >= self.up_after and self.level < len(self.steps):
                self.level += 1
                self.reason, self._bad_since = "; ".join(bad), now
                return True
        elif good:
            self._bad_since = None
            self._good_since = now if self._good_since is None else self._good_since
            if self.level and now - self._good_since >= self.down_after:
                self.level -= 1
                self.reason, self._good_since = "healthy again", now
                return True
        else:                                       # between the thresholds: hold
            self._bad_since = self._good_since = None
        return False
