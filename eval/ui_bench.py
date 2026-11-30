#!/usr/bin/env python3
"""Phase 2: the Slint UI on the GPU and the CPU render paths, one command:

    backend\\.venv\\Scripts\\python eval\\ui_bench.py [--part a|b|both] [--renderers winit-skia,winit-software]

Part A, the UI alone (eval/ui/scene.py), per renderer and screen:
  * "lazy" (what really runs): frames Slint actually draws per second, CPU % and RAM of the UI
    process; idle screens must not redraw at all
  * "full speed" (Slint re-renders continuously): frames per second -> frame time
  The monitoring / alignment scenes get live camera frames from a golden clip at the preview rate.
Part B, the whole app with a golden clip as the camera and real speech streamed into the
microphone input, driven through Slint's MCP server: checks the live feed, states and transcript
render, measures CPU % and RAM per screen (UI + backend process and the vision process), and
times the shutdown after closing the window. Needs llama-server on DC_LLM_URL for replies.

Writes docs/reports/phase2_ui.md / .json and screenshots in docs/reports/phase2_ui/.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend")]
PY = sys.executable
OUT = ROOT / "docs" / "reports"
SHOTS = OUT / "phase2_ui"
CLIP_IDLE = ROOT / "Dataset" / "Testing_Dataset" / "027_glasses_mix.mp4"    # golden test clip, no drowsiness
SPEECH = ROOT / "models" / "stt" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8" / "test_wavs" / "0.wav"
FPS_RE = re.compile(r"average frames per second: (\d+)")


# ------------------------------------------------------------------ measuring a process tree
class Sampler:
    """CPU % (of one core) and RSS of a process and its children, sampled every 0.5 s."""

    def __init__(self, pid: int):
        import psutil
        self.psutil = psutil
        self.root = psutil.Process(pid)
        self.app = None                      # the real interpreter (Windows venv python.exe is a launcher)
        self._born = time.perf_counter()
        self.samples: list[tuple[float, dict]] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _resolve(self):
        """The process doing the work: on Windows the venv's python.exe re-launches the base
        interpreter as its child. Not cached until that child exists (it may not on the first sample)."""
        if self.app is not None:
            return self.app
        try:
            kids = [k for k in self.root.children() if "python" in k.name().lower()]
            if kids:
                self.app = kids[0]
            elif os.name != "nt" or "python" not in self.root.name().lower() or time.perf_counter() - self._born > 10:
                self.app = self.root
            else:
                return self.root
        except self.psutil.Error:
            return self.root
        return self.app

    def _procs(self):
        try:
            app = self._resolve()
            return [app] + app.children(recursive=True)
        except self.psutil.Error:
            return []

    def _run(self):
        prev = {}
        while not self._stop.is_set():
            now, row = time.perf_counter(), {}
            main = self._resolve()
            if main is self.root and self.app is None:          # still only the launcher
                self._stop.wait(0.1)
                continue
            for p in self._procs():
                try:
                    ct = p.cpu_times()
                    t = ct.user + ct.system
                    key = p.pid
                    if key in prev:
                        dt = now - prev[key][0]
                        row[key] = dict(cpu=100 * (t - prev[key][1]) / dt, rss=p.memory_info().rss / 2**20,
                                        name="main" if p.pid == main.pid else "child")
                    prev[key] = (now, t)
                except self.psutil.Error:
                    continue
            if row:
                self.samples.append((now, row))
            self._stop.wait(0.5)

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self._stop.set()
        self._t.join(2)

    def window(self, t0: float, t1: float) -> dict:
        main_cpu, main_rss, child_cpu, child_rss = [], [], [], []
        for t, row in self.samples:
            if t0 <= t <= t1:
                m = [v for v in row.values() if v["name"] == "main"]
                c = [v for v in row.values() if v["name"] == "child"]
                if m:
                    main_cpu.append(m[0]["cpu"])
                    main_rss.append(m[0]["rss"])
                if c:
                    child_cpu.append(sum(v["cpu"] for v in c))
                    child_rss.append(sum(v["rss"] for v in c))
        f = lambda xs: round(statistics.mean(xs), 1) if xs else None
        return dict(main_cpu=f(main_cpu), main_rss_mb=f(main_rss), children_cpu=f(child_cpu), children_rss_mb=f(child_rss))


def fps_lines(text: str) -> list[int]:
    return [int(x) for x in FPS_RE.findall(text)]


# ------------------------------------------------------------------ part A
SCENES = {
    "cockpit idle": dict(state=dict(screen="cockpit", orb_state="idle", position_state="in_position")),
    "cockpit listening (ripples)": dict(state=dict(screen="cockpit", orb_state="listening", position_state="in_position")),
    "cockpit alert (pulse)": dict(state=dict(screen="cockpit", orb_state="alert", position_state="in_position")),
    "alignment, live camera": dict(state=dict(screen="alignment", position_state="settling",
                                              position_hint="Hold still for a moment", chip_face=True,
                                              chip_shoulders=True), camera_clip=str(CLIP_IDLE), camera_hz=7.5),
    "monitoring, live camera + values": dict(state=dict(screen="monitoring", visual_state="Alert",
                                                        position_state="in_position", position_hint="In driving position",
                                                        feature_names_left=["eye opening", "mouth opening", "head turn",
                                                                            "head tilt", "head nod", "gaze left/right"],
                                                        feature_values_left=["+1.02", "+0.01", "-2.10", "+0.40", "-3.20", "+0.02"]),
                                             camera_clip=str(CLIP_IDLE), camera_hz=7.5, live_values=True),
}


def run_scene(renderer: str, scene: dict, mode: str, seconds: float) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(scene, fh)
        path = fh.name
    env = dict(os.environ, SLINT_BACKEND=renderer, SLINT_DEBUG_PERFORMANCE=f"{mode},console")
    p = subprocess.Popen([PY, str(ROOT / "eval" / "ui" / "scene.py"), path, str(seconds)], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    s = Sampler(p.pid).start()
    t0 = time.perf_counter()
    out, _ = p.communicate(timeout=seconds + 60)
    s.stop()
    os.unlink(path)
    fps = fps_lines(out)[1:]                         # the first second includes start-up
    m = s.window(t0 + 2.0, time.perf_counter())      # skip loading
    res = dict(fps_mean=round(statistics.mean(fps), 1) if fps else 0.0, fps_samples=fps,
               cpu=m["main_cpu"], rss_mb=m["main_rss_mb"], renderer_line=next(
                   (l for l in out.splitlines() if l.startswith("Slint: Build config")), ""))
    if mode == "refresh_full_speed" and res["fps_mean"]:
        res["frame_ms"] = round(1000.0 / res["fps_mean"], 2)
    return res


def part_a(renderers: list[str], seconds: float) -> dict:
    out = {}
    for r in renderers:
        out[r] = {}
        for name, scene in SCENES.items():
            lazy = run_scene(r, scene, "refresh_lazy", seconds)
            full = run_scene(r, scene, "refresh_full_speed", min(seconds, 6))
            out[r][name] = dict(lazy=lazy, full=full)
            print(f"  {r:16} {name:34} lazy {lazy['fps_mean']:6} fps cpu {lazy['cpu']}% rss {lazy['rss_mb']} MB | "
                  f"full {full['fps_mean']} fps = {full.get('frame_ms')} ms/frame", flush=True)
    return out


# ------------------------------------------------------------------ part B
def _mcp(port: int, method: str, params: dict | None = None, rid=[0]):
    rid[0] += 1
    body = json.dumps({"jsonrpc": "2.0", "id": rid[0], "method": method, "params": params or {}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/mcp", body,
                                 {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"})
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read().decode()
    if "data:" in raw:
        raw = "\n".join(l[5:].strip() for l in raw.splitlines() if l.startswith("data:"))
    return json.loads(raw)


def _tool(port, name, **args):
    return _mcp(port, "tools/call", {"name": name, "arguments": args})


def _elements(port):
    r = _tool(port, "get_element_tree", elementHandle={"index": "1", "generation": "1"}, maxElements=3000)
    return json.loads(r["result"]["content"][0]["text"])["elements"]


def _labels(port) -> list[str]:
    return [e.get("accessibleLabel", "") for e in _elements(port) if e.get("accessibleLabel")]


def _types(port) -> set[str]:
    return {t.get("typeName", "") for e in _elements(port) for t in e.get("typeNamesAndIds", [])}


def _click(port, label):
    for e in _elements(port):
        if e.get("accessibleLabel") == label:
            return _tool(port, "click_element", elementHandle=e["handle"], action="SingleClick", button="Left")
    raise LookupError(label)


def _shot(port, path: Path):
    r = _tool(port, "take_screenshot", windowHandle={"index": "1", "generation": "1"})
    for c in r["result"]["content"]:
        if c.get("type") == "image":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(base64.b64decode(c["data"]))
            return str(path.relative_to(ROOT))
    return None


def _wait(pred, timeout: float, step: float = 0.3):
    end = time.time() + timeout
    while time.time() < end:
        try:
            v = pred()
            if v:
                return v
        except Exception:  # noqa: BLE001
            pass
        time.sleep(step)
    return None


def _seed_enrolled(data_dir: Path) -> None:
    """A stored driver baseline, so the app starts at the alignment screen (enrollment is tested elsewhere)."""
    from app import settings
    from app.db.relational import Database
    from app.drowsiness.window import Baseline

    async def go():
        db = Database(data_dir / "driver.db")
        await db.open()
        uid = await db.create_user("Sam")
        b = Baseline.fallback(settings.load()["calibration"])
        b.source = dict(face="enrolled", pose="enrolled")
        await db.save_profile(uid, dict(b.to_dict(), created_at=time.time(), frames=45))
        await db.close()
    asyncio.run(go())


def _stream_speech(port: int) -> float:
    """Send the sample utterance to /ws/audio in real time; returns when its speech ended (monotonic)."""
    import numpy as np
    import soundfile as sf
    from websockets.sync.client import connect
    a, sr = sf.read(str(SPEECH), dtype="float32")
    assert sr == 16000
    pcm = (np.concatenate([np.zeros(16000, np.float32), a, np.zeros(16000 * 2, np.float32)]) * 32767).astype("<i2")
    block = 800                                   # 50 ms
    t_end_speech = None
    with connect(f"ws://127.0.0.1:{port}/ws/audio") as ws:
        t0 = time.perf_counter()
        for i in range(0, len(pcm), block):
            ws.send(pcm[i:i + block].tobytes())
            if t_end_speech is None and i >= 16000 + len(a):
                t_end_speech = time.perf_counter()
            time.sleep(max(0.0, t0 + (i + block) / 16000 - time.perf_counter()))
    return t_end_speech or time.perf_counter()


def _close_window(title: str = "Driver Companion") -> bool:
    import ctypes
    hwnd = ctypes.windll.user32.FindWindowW(None, title)
    if hwnd:
        ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)
    return bool(hwnd)


def part_b(renderer: str, mcp_port: int, http_port: int) -> dict:
    import psutil
    data = Path(tempfile.mkdtemp(prefix="dc_ui_"))
    _seed_enrolled(data)
    env = dict(os.environ, DC_DATA_DIR=str(data), DC_VISION_MODE="camera", DC_VIDEO_FILE=str(CLIP_IDLE),
               DC_ENABLE_MIC="1", DC_MIC_SOURCE="stream", DC_HTTP_API="1", DC_PORT=str(http_port),
               DC_ENABLE_SPEAKER="0", SLINT_BACKEND=renderer, SLINT_MCP_PORT=str(mcp_port), SLINT_EMIT_DEBUG_INFO="1",
               SLINT_DEBUG_PERFORMANCE="refresh_lazy,console")
    env.setdefault("DC_LLM_URL", "http://127.0.0.1:8080/v1")
    log = data / "app.log"
    p = subprocess.Popen([PY, "-m", "app.main"], cwd=str(ROOT / "backend"), env=env,
                         stdout=open(log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    s = Sampler(p.pid).start()
    res: dict = dict(renderer=renderer, checks={}, screens={}, shots={})
    tag = renderer.replace("winit-", "")
    try:
        assert _wait(lambda: _mcp(mcp_port, "tools/list"), 60), "MCP server did not come up"
        t_cockpit = _wait(lambda: "CockpitScreen" in _types(mcp_port) and time.perf_counter(), 120)
        res["checks"]["reached the cockpit from alignment"] = bool(t_cockpit)
        time.sleep(3)
        t0 = time.perf_counter()
        time.sleep(15)
        res["screens"]["cockpit idle"] = s.window(t0, time.perf_counter())
        res["shots"]["cockpit"] = _shot(mcp_port, SHOTS / f"{tag}_cockpit.png")
        # speech in: listening -> transcript -> reply
        seen = dict(transcript=None, t=None)

        def watch():
            end = time.time() + 40
            while time.time() < end and seen["transcript"] is None:
                for lab in _labels(mcp_port):
                    if "wish" in lab.lower() and "portrait" in lab.lower():
                        seen["transcript"], seen["t"] = lab, time.perf_counter()
                        res["shots"]["transcript"] = _shot(mcp_port, SHOTS / f"{tag}_transcript.png")
                        break
                time.sleep(0.12)
        w = threading.Thread(target=watch, daemon=True)
        t1 = time.perf_counter()
        w.start()
        t_end = _stream_speech(http_port)
        w.join(45)
        res["checks"]["live transcript shown in the cockpit"] = seen["transcript"]
        res["transcript_after_speech_end_s"] = round(seen["t"] - t_end, 2) if seen["t"] else None
        time.sleep(8)
        res["screens"]["cockpit with speech + reply"] = s.window(t1, time.perf_counter())
        # monitoring
        _click(mcp_port, "Open monitoring")
        time.sleep(3)
        t2 = time.perf_counter()
        time.sleep(15)
        res["screens"]["monitoring (live camera)"] = s.window(t2, time.perf_counter())
        types, labels = _types(mcp_port), _labels(mcp_port)
        res["checks"]["monitoring shows the live camera image"] = "Image" in types
        res["checks"]["monitoring shows the model state"] = next((l for l in labels if l in ("Alert", "Yawning", "Severe drowsiness", "No reliable face data", "Warming up (3 s window)")), None)
        res["checks"]["event log has the driver's words"] = any(l.startswith("Driver:") for l in labels)
        res["checks"]["event log has a reply"] = next((l for l in labels if l.startswith(("Companion:", "Wake-up:"))), None)
        res["shots"]["monitoring"] = _shot(mcp_port, SHOTS / f"{tag}_monitoring.png")
        _click(mcp_port, "Back to the cockpit")
        time.sleep(2)
    finally:
        t_close = time.perf_counter()
        _close_window()
        try:
            p.wait(timeout=60)
            res["shutdown_s"] = round(time.perf_counter() - t_close, 2)
        except subprocess.TimeoutExpired:
            res["shutdown_s"] = None
            p.kill()
        s.stop()
        time.sleep(1)
        left = [c for c in psutil.process_iter(["cmdline"]) if c.info["cmdline"] and str(data) in " ".join(c.info["cmdline"])]
        res["checks"]["no process left after closing the window"] = not left
        text = log.read_text(encoding="utf-8", errors="replace")
        res["log_tail"] = [l for l in text.splitlines() if l.startswith(("[ui]", "[main]", "[vision]", "[system]", "Slint:"))][-8:]
        res["checks"]["clean shutdown logged"] = "[main] stopped" in text
        res["checks"]["no panic / traceback"] = "panicked" not in text and "Traceback" not in text
        res["fps_lazy"] = fps_lines(text)
        res["stt"] = [l for l in text.splitlines() if l.startswith("[stt]") and "audio ->" in l]
        lines = text.splitlines()
        res["errors"] = [l for i, l in enumerate(lines) if "Traceback" in l or "panicked" in l
                         or (i and "Traceback" in lines[i - 1])][:6]
        keep = ROOT / "results" / "ui_bench"            # git-ignored; the full log for a failed check
        keep.mkdir(parents=True, exist_ok=True)
        shutil.copy(log, keep / f"{tag}_app.log")
        shutil.rmtree(data, ignore_errors=True)
    return res


# ------------------------------------------------------------------ report
def markdown(a: dict, b: list[dict], hw: str) -> str:
    L = ["# Phase 2: Slint UI on the GPU and CPU render paths", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `eval/ui_bench.py` on {hw}.", ""]
    if a:
        L += ["## A. The UI alone, per renderer and screen", "",
              "*Lazy* is what runs in the app: Slint draws a frame only when something changed, so an idle screen "
              "must show ~0 frames per second. *Full speed* re-renders continuously; its frame rate gives the "
              "cost of one frame. CPU is the UI process (100 % = one logical CPU).", "",
              "| renderer | screen | lazy fps | CPU % | RAM MB | full-speed fps | frame time ms |",
              "|---|---|---:|---:|---:|---:|---:|"]
        for r, scenes in a.items():
            for name, v in scenes.items():
                L.append(f"| {r} | {name} | {v['lazy']['fps_mean']} | {v['lazy']['cpu']} | {v['lazy']['rss_mb']} | "
                         f"{v['full']['fps_mean']} | {v['full'].get('frame_ms', '—')} |")
        L += [""]
    for res in b:
        L += [f"## B. The whole app, {res['renderer']}", "",
              "Golden clip 027_glasses as the camera, the Parakeet sample utterance streamed into the microphone "
              "input, replies from llama-server (Gemma 4 E2B, CPU). Driven and checked through Slint's MCP server.", "",
              "| check | result |", "|---|---|"]
        for k, v in res["checks"].items():
            L.append(f"| {k} | {'yes' if v is True else ('NO' if v in (False, None) else str(v).replace('|', '/'))} |")
        if res.get("transcript_after_speech_end_s") is not None:
            L.append(f"| transcript on screen after the speech ended | {res['transcript_after_speech_end_s']} s |")
        L.append(f"| shutdown after closing the window | {res.get('shutdown_s')} s |")
        L += ["", "| screen | UI + backend process CPU % | RAM MB | vision process CPU % | RAM MB |",
              "|---|---:|---:|---:|---:|"]
        for k, v in res["screens"].items():
            L.append(f"| {k} | {v['main_cpu']} | {v['main_rss_mb']} | {v['children_cpu']} | {v['children_rss_mb']} |")
        L += ["", "Screenshots: " + ", ".join(f"[{k}]({Path(v).relative_to('docs/reports').as_posix()})"
                                             for k, v in res["shots"].items() if v), ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a", "b", "both"], default="both")
    ap.add_argument("--renderers", default="winit-skia,winit-femtovg,winit-software")
    ap.add_argument("--app-renderers", default="winit-skia,winit-software")
    ap.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args()
    from app.system import hardware
    hw = hardware.detect().summary()
    res_a = part_a(a.renderers.split(","), a.seconds) if a.part in ("a", "both") else {}
    res_b = []
    if a.part in ("b", "both"):
        for i, r in enumerate(a.app_renderers.split(",")):
            print(f"part B: {r}", flush=True)
            res_b.append(part_b(r, 9400 + i, 8110 + i))
            print(json.dumps(res_b[-1]["checks"], indent=1), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    prev = OUT / "phase2_ui.json"                    # running one part keeps the other part's last results
    if prev.exists():
        old = json.loads(prev.read_text(encoding="utf-8"))
        res_a = res_a or old.get("part_a", {})
        mine = {r["renderer"] for r in res_b}
        res_b = [r for r in old.get("part_b", []) if r["renderer"] not in mine] + res_b
    (OUT / "phase2_ui.json").write_text(json.dumps(dict(hardware=hw, part_a=res_a, part_b=res_b), indent=1), encoding="utf-8")
    (OUT / "phase2_ui.md").write_text(markdown(res_a, res_b, hw), encoding="utf-8")
    print(f"wrote {OUT / 'phase2_ui.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
