"""Choose the Slint backend/renderer for this device: the GPU when there is one that works,
otherwise CPU (software) rendering.

A GPU renderer is tried in a short-lived child process (a broken driver must not take the app
down) that opens a window and renders one frame. The decision is logged and cached per
(GPU list, Slint version, candidates) in data/ui_renderer.json, so normal start-ups skip the probe.
SLINT_BACKEND set by the user always wins.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

PROBE_SLINT = """export component Probe inherits Window { width: 64px; height: 64px; Rectangle { background: #08f; } }"""
PROBE_PY = r"""
import os, sys, tempfile
from datetime import timedelta
import slint
d = tempfile.mkdtemp()
p = os.path.join(d, "probe.slint")
open(p, "w").write(sys.argv[1])
w = slint.load_file(p).Probe()
w.show()
def done():
    try:
        img = w.window.take_snapshot()
        print("PROBE_OK", img.width, img.height, flush=True)
    except Exception as e:
        print("PROBE_SNAPSHOT_FAILED", e, flush=True)
    slint.quit_event_loop()
slint.Timer.single_shot(timedelta(milliseconds=300), done)
slint.run_event_loop()
"""


@dataclass
class RendererChoice:
    backend: str                  # the SLINT_BACKEND value
    gpu: bool                     # a GPU renderer was selected
    reason: str
    probe_s: float = 0.0
    cached: bool = False


def _slint_version() -> str:
    try:
        from importlib.metadata import version
        return version("slint")
    except Exception:  # noqa: BLE001
        return "?"


def probe(backend: str, timeout: float) -> tuple[bool, str]:
    env = dict(os.environ, SLINT_BACKEND=backend)
    try:
        r = subprocess.run([sys.executable, "-c", PROBE_PY, PROBE_SLINT], env=env, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"{backend}: no frame within {timeout:g} s"
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode == 0 and "PROBE_OK" in out and "falling back" not in out:
        return True, f"{backend}: rendered a frame"
    return False, f"{backend}: failed ({out.strip().splitlines()[-1] if out.strip() else 'exit %d' % r.returncode})"


def select(ui_cfg: dict, hw, cache_path: Path | None = None, log=print) -> RendererChoice:
    """hw: app.system.hardware.Hardware. Returns the choice and sets nothing; the caller exports
    SLINT_BACKEND before importing slint."""
    if os.environ.get("SLINT_BACKEND"):
        c = RendererChoice(os.environ["SLINT_BACKEND"], "software" not in os.environ["SLINT_BACKEND"],
                           "SLINT_BACKEND set by the user")
        log(f"[ui] renderer {c.backend} ({c.reason})")
        return c
    mode = ui_cfg.get("renderer", "auto")
    cpu = ui_cfg["cpu_renderer"]
    if mode == "cpu" or (mode == "auto" and not hw.has_gpu):
        c = RendererChoice(cpu, False, "configured: CPU" if mode == "cpu" else "no GPU detected")
        log(f"[ui] renderer {c.backend} ({c.reason})")
        return c
    candidates = list(ui_cfg["gpu_renderers"]) if mode in ("auto", "gpu") else [mode]
    key = dict(gpus=[g.name for g in hw.gpus], slint=_slint_version(), candidates=candidates)
    if cache_path and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("key") == key:
                c = RendererChoice(**cached["choice"])
                c.cached = True
                log(f"[ui] renderer {c.backend} ({c.reason}; cached probe)")
                return c
        except (OSError, ValueError, TypeError):
            pass
    t0 = time.perf_counter()
    reasons = []
    choice = None
    for b in candidates:
        ok, why = probe(b, float(ui_cfg["probe_timeout_s"]))
        reasons.append(why)
        if ok:
            gpu_names = ", ".join(g.name for g in hw.gpus)
            choice = RendererChoice(b, True, f"GPU ({gpu_names}); {why}", time.perf_counter() - t0)
            break
    if choice is None:
        choice = RendererChoice(cpu, False, "GPU renderers failed: " + "; ".join(reasons), time.perf_counter() - t0)
    if cache_path:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(dict(key=key, choice=asdict(choice)), indent=1), encoding="utf-8")
        except OSError:
            pass
    log(f"[ui] renderer {choice.backend} ({choice.reason}; probe {choice.probe_s:.1f} s)")
    return choice
