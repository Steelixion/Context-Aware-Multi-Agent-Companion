"""Phase 4, step 1: profile each heavy component alone, before budgeting threads.

    backend/.venv/Scripts/python.exe eval/profile_components.py            # all (~20 min)
    backend/.venv/Scripts/python.exe eval/profile_components.py --only llm

For each component, the work it does in the app, on chosen logical CPUs (process affinity) and
thread counts: P-cores vs E-cores, 1..4 threads.
  vision  MediaPipe Face + Pose (training settings) + driver_3s_tcn on golden clip 027_glasses,
          640x480, unpaced: ms per frame (the app needs < 66.7 ms at 15 Hz)
  stt     Parakeet TDT 0.6B int8 on the 7.4 s sample: transcription time
  tts     Pocket TTS (config's int8 setting) on three Wake Agent lines: real-time factor
  llm     llama-bench on gemma-4-E2B-it-Q4_0: prompt (pp128) and generation (tg32) tokens/s
Each measurement runs in its own process. Writes docs/reports/phase4_profile.md and .json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
OUT = ROOT / "docs" / "reports"
CLIP = ROOT / "Dataset" / "Testing_Dataset" / "027_glasses_mix.mp4"
STT_DIR = ROOT / "models" / "stt" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
LLAMA = ROOT / "llama.cpp" / "b12856"
GGUF = ROOT / "models" / "llm" / "gemma-4-E2B-it-Q4_0.gguf"
TTS_LINES = ["I noticed you seem a bit sleepy, have you been driving a long time?",
             "Let's find a safe place to pull over for a short break, okay?",
             "Hey, are you with me?"]


def pin(mask: list[int]) -> None:
    import psutil
    psutil.Process().cpu_affinity(mask)


# ------------------------------------------------------------------ the measurements (child side)
def m_vision(mask, threads) -> dict:
    import cv2
    pin(mask)
    from app import settings
    from app.drowsiness.landmarks import LandmarkRunner, fit_frame
    cfg = settings.load()
    v = cfg["vision"]
    cap = cv2.VideoCapture(str(CLIP))
    frames = []
    while len(frames) < 120:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fit_frame(f, int(v["width"]), int(v["height"])), cv2.COLOR_BGR2RGB))
    cap.release()
    run = LandmarkRunner(str(ROOT / "models/vision/face_landmarker.task"),
                         str(ROOT / "models/vision/pose_landmarker_lite.task"), v)
    for i in range(10):                                   # warm-up
        run.process(frames[i], i * 67)
    times = []
    import psutil
    p = psutil.Process()
    c0 = sum(p.cpu_times()[:2])
    t_all = time.perf_counter()
    for i, f in enumerate(frames):
        t0 = time.perf_counter()
        run.process(f, (i + 10) * 67)
        times.append((time.perf_counter() - t0) * 1000)
    wall = time.perf_counter() - t_all
    cpu = sum(p.cpu_times()[:2]) - c0
    return dict(ms_mean=round(statistics.mean(times), 1), ms_p95=round(sorted(times)[int(0.95 * len(times))], 1),
                cores_busy=round(cpu / wall, 2), cpu_ms_per_frame=round(cpu / len(frames) * 1000, 1))


def m_stt(mask, threads) -> dict:
    import soundfile as sf
    pin(mask)
    from app.audio.stt import Transcriber
    a, sr = sf.read(str(STT_DIR / "test_wavs" / "0.wav"), dtype="float32")
    t = Transcriber(str(STT_DIR), threads)
    t.transcribe(a, sr)
    runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        t.transcribe(a, sr)
        runs.append(time.perf_counter() - t0)
    return dict(audio_s=round(len(a) / sr, 2), seconds=round(statistics.median(runs), 3),
                rtf=round(statistics.median(runs) / (len(a) / sr), 3))


def m_tts(mask, threads) -> dict:
    pin(mask)
    from app import settings
    from app.audio.tts import PocketEngine
    cfg = dict(settings.load()["tts"])
    cfg["threads"] = threads
    e = PocketEngine(cfg, settings.ROOT)
    e.load()
    synth = audio = 0.0
    firsts = []
    for text in TTS_LINES:
        t0 = time.perf_counter()
        first, n = None, 0
        for f in e.stream(text, threading.Event()):
            first = first or time.perf_counter() - t0
            n += len(f)
        synth += time.perf_counter() - t0
        audio += n / e.sample_rate
        firsts.append(first)
    return dict(rtf=round(synth / audio, 3), first_frame_s=round(statistics.median(firsts), 3),
                quantized=bool(cfg["quantize"]))


def m_llm(mask, threads) -> dict:
    pin(mask)                                             # llama-bench inherits it
    hexmask = hex(sum(1 << c for c in mask))
    cmd = [str(LLAMA / "llama-bench.exe"), "-m", str(GGUF), "-t", str(threads), "-C", hexmask,
           "-p", "128", "-n", "32", "-r", "2", "-o", "json", "--device", "none", "-ngl", "0"]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    try:
        rows = json.loads(out.stdout)
    except ValueError:
        raise RuntimeError(out.stdout[-1500:] + out.stderr[-1500:])
    res = {}
    for r in rows:
        kind = "pp" if r.get("n_prompt") else "tg"
        res[f"{kind}_tok_s"] = round(r["avg_ts"], 2)
    return res


MEASURES = dict(vision=m_vision, stt=m_stt, tts=m_tts, llm=m_llm)


# ------------------------------------------------------------------ driver
def placements() -> dict[str, list[int]]:
    """Named CPU sets from the detected topology (SMT siblings are adjacent on Windows)."""
    from app.system import hardware
    hw = hardware.detect()
    perf, eff = hw.perf_cpus or hw.usable_cpus, hw.eff_cpus
    step = 2 if hw.smt else 1
    pc = perf[::step]                                     # one logical CPU per physical P-core
    out = {}
    for n in (1, 2, 4):
        if len(pc) >= n:
            out[f"{n}P"] = pc[:n]
    if hw.smt and len(perf) >= 4:
        out["2P+SMT"] = perf[:4]                          # 2 P-cores, both hardware threads
        out["4P+SMT"] = perf[:8]
    for n in (1, 2, 4):
        if len(eff) >= n:
            out[f"{n}E"] = eff[:n]
    return out


PLAN = {
    "vision": [("1P", 1), ("2P", 1), ("1E", 1), ("2E", 1), ("4E", 1)],
    "stt": [("1P", 1), ("2P", 2), ("4P", 2), ("4P", 4), ("2E", 2), ("4E", 4)],
    "tts": [("1P", 1), ("2P", 2), ("4P", 2), ("4P", 4), ("2E", 2), ("4E", 2)],
    "llm": [("1P", 1), ("2P", 2), ("4P", 3), ("4P", 4), ("4P+SMT", 4), ("4P+SMT", 8), ("4E", 4)],
}


def spawn(comp: str, mask: list[int], threads: int) -> dict:
    cmd = [sys.executable, __file__, "--child", comp, "--mask", ",".join(map(str, mask)), "--threads", str(threads)]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, env=dict(os.environ, PYTHONUTF8="1"))
    line = next((l for l in out.stdout.splitlines()[::-1] if l.startswith("{")), None)
    if line is None:
        return dict(error=(out.stdout[-800:] + out.stderr[-1200:]).strip())
    return json.loads(line)


def markdown(hw: str, res: dict, places: dict) -> str:
    L = ["# Phase 4, step 1: what each component costs, and where", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `eval/profile_components.py` on {hw}.", "",
         "Each component alone, pinned to the named logical CPUs (process affinity). "
         "nP = n physical P-cores, one hardware thread each; +SMT = both hardware threads; nE = E-cores. "
         "CPU sets: " + ", ".join(f"{k} = {v}" for k, v in places.items()) + ".", ""]
    heads = dict(vision=("ms/frame mean", "ms_mean", "p95", "ms_p95", "cores busy", "cores_busy"),
                 stt=("seconds for 7.4 s audio", "seconds", "RTF", "rtf", "", None),
                 tts=("RTF", "rtf", "first frame s", "first_frame_s", "", None),
                 llm=("prompt tok/s", "pp_tok_s", "generation tok/s", "tg_tok_s", "", None))
    for comp, rows in res.items():
        h = heads[comp]
        L += [f"## {comp}", "", f"| CPUs | threads | {h[0]} | {h[2]} |" + (f" {h[4]} |" if h[5] else ""),
              "|---|---:|---:|---:|" + ("---:|" if h[5] else "")]
        for r in rows:
            v = r["result"]
            if "error" in v:
                L.append(f"| {r['place']} | {r['threads']} | error | {v['error'][:80]} |")
                continue
            L.append(f"| {r['place']} | {r['threads']} | {v.get(h[1])} | {v.get(h[3])} |" + (f" {v.get(h[5])} |" if h[5] else ""))
        L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child")
    ap.add_argument("--mask")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--only", nargs="+", choices=list(MEASURES))
    a = ap.parse_args()
    if a.child:
        print(json.dumps(MEASURES[a.child]([int(x) for x in a.mask.split(",")], a.threads)))
        return 0
    from app.system import hardware
    hw = hardware.detect().summary()
    print(hw, flush=True)
    places = placements()
    prev = OUT / "phase4_profile.json"
    res = json.loads(prev.read_text(encoding="utf-8")).get("results", {}) if prev.exists() else {}
    for comp in a.only or list(MEASURES):
        res[comp] = []
        for place, threads in PLAN[comp]:
            if place not in places:
                continue
            r = spawn(comp, places[place], threads)
            res[comp].append(dict(place=place, cpus=places[place], threads=threads, result=r))
            print(comp, place, threads, r, flush=True)
    prev.write_text(json.dumps(dict(hardware=hw, placements=places, results=res), indent=1), encoding="utf-8")
    (OUT / "phase4_profile.md").write_text(markdown(hw, res, places), encoding="utf-8")
    print(f"wrote {OUT / 'phase4_profile.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
