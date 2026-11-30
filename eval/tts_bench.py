"""Phase 3: Pocket TTS, measured. One command, saved report:

    backend/.venv/Scripts/python.exe eval/tts_bench.py                # everything (~25 min)
    backend/.venv/Scripts/python.exe eval/tts_bench.py --part engine  # just A
    backend/.venv/Scripts/python.exe eval/tts_bench.py --part stream  # just B

A. The engine alone: real-time factor, time to the first audio frame, and intelligibility (word
   error rate of Parakeet transcribing the synthesized audio), float32 against dynamic int8, on
   every distinct line the Wake Agent said in the Phase 1 golden-clip run.
B. Streaming, as the app runs it: the Wake Agent's recorded LLM token streams from that run
   (docs/reports/phase1_wake_turns.jsonl, real Gemma timings) replayed token by token into
   StreamingTTS, played out in real time. Time to first audio is measured from the first token
   of the spoken text. Repeated at 1, 2 and 4 cores and with Windows' default scheduling, and
   with several prebuffer sizes.

Each configuration runs in its own process (CPU affinity and torch threads are per process).
Writes docs/reports/phase3_tts.md and .json.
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
TURNS = ROOT / "docs" / "reports" / "phase1_wake_turns.jsonl"
OUT = ROOT / "docs" / "reports"
STT_DIR = ROOT / "models" / "stt" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"


# ------------------------------------------------------------------ helpers
def turns() -> list[dict]:
    return [json.loads(line) for line in TURNS.read_text(encoding="utf-8").splitlines() if line.strip()]


def say_text(turn: dict) -> str:
    from app.agents.wake import SayStream
    p = SayStream()
    for _, tok in turn["tokens"]:
        p.feed(tok)
    return p.finish()


def words(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", s.lower().replace("’", "'")).split()


def wer(ref: str, hyp: str) -> tuple[int, int]:
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return round(xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))], 3)


def setup(mask: list[int] | None, threads: int, quantize: bool) -> dict:
    import psutil
    if mask is not None:
        psutil.Process().cpu_affinity(mask)
    from app import settings
    cfg = json.loads(json.dumps(settings.load()["tts"]))
    cfg["threads"], cfg["quantize"] = threads, quantize
    return cfg


# ------------------------------------------------------------------ A: the engine
def run_engine(mask, threads, quantize) -> dict:
    import numpy as np
    from app import settings
    from app.audio.tts import PocketEngine
    cfg = setup(mask, threads, quantize)
    t0 = time.perf_counter()
    eng = PocketEngine(cfg, settings.ROOT)
    eng.load()
    load_s = time.perf_counter() - t0
    import psutil
    rss = psutil.Process().memory_info().rss / 2**20
    import sherpa_onnx
    asr = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(STT_DIR / "encoder.int8.onnx"), decoder=str(STT_DIR / "decoder.int8.onnx"),
        joiner=str(STT_DIR / "joiner.int8.onnx"), tokens=str(STT_DIR / "tokens.txt"),
        num_threads=2, provider="cpu", model_type="nemo_transducer")
    lines = sorted({say_text(t) for t in turns()} - {""})
    rows, errs, refs = [], 0, 0
    for text in lines:
        t0 = time.perf_counter()
        first, chunks = None, []
        for f in eng.stream(text, threading.Event()):
            if first is None:
                first = time.perf_counter() - t0
            chunks.append(f)
        dt = time.perf_counter() - t0
        audio = np.concatenate(chunks)
        # transcribe at 16 kHz (Parakeet's rate)
        from scipy.signal import resample_poly
        a16 = resample_poly(audio, 2, 3).astype(np.float32)
        s = asr.create_stream()
        s.accept_waveform(16000, a16)
        asr.decode_stream(s)
        e, n = wer(text, s.result.text)
        errs, refs = errs + e, refs + n
        rows.append(dict(text=text, words=len(text.split()), first_frame_s=round(first, 3), synth_s=round(dt, 3),
                         audio_s=round(len(audio) / eng.sample_rate, 3), rtf=round(dt / (len(audio) / eng.sample_rate), 3),
                         heard=s.result.text, errors=e))
    return dict(load_s=round(load_s, 1), rss_mb=round(rss), lines=len(rows),
                rtf_mean=round(sum(r["synth_s"] for r in rows) / sum(r["audio_s"] for r in rows), 3),
                rtf_p95=pct([r["rtf"] for r in rows], 0.95),
                first_frame_p50=pct([r["first_frame_s"] for r in rows], 0.5),
                first_frame_p95=pct([r["first_frame_s"] for r in rows], 0.95),
                wer=round(errs / max(1, refs), 4), rows=rows)


# ------------------------------------------------------------------ B: streaming replay
def run_stream(mask, threads, quantize, prebuffer_ms, which: str) -> dict:
    from app import settings
    from app.agents.wake import SayStream
    from app.audio.tts import ClockSink, PocketEngine, StreamingTTS
    cfg = setup(mask, threads, quantize)
    cfg["prebuffer_ms"] = prebuffer_ms
    done = []
    tts = StreamingTTS(PocketEngine(cfg, settings.ROOT), cfg, ClockSink,
                       on_event=lambda k, d: done.append(d) if k == "turn" else None)
    tts.start()
    tts.ready.wait()
    if tts.error:
        raise SystemExit(tts.error)
    all_turns = turns()
    empty = sum(1 for t in all_turns if not t["tokens"])
    if empty:
        raise SystemExit(f"{empty} recorded turn(s) have no text: re-record with golden_pipeline.py --llm-turns")
    picked = all_turns[::4] if which == "subset" else all_turns
    for turn in picked:
        p = SayStream()
        toks = turn["tokens"]
        t0, base = time.monotonic(), toks[0][0]
        for ts, tok in toks:
            time.sleep(max(0.0, t0 + (ts - base) - time.monotonic()))
            p.feed(tok)
            tts.push_text(p.take_text())
        p.remainder()
        tts.push_text(p.take_text())
        tts.flush()
        end = time.monotonic() + 60
        while not tts.idle and time.monotonic() < end:
            time.sleep(0.02)
        time.sleep(0.3)
    tts.close()
    res = [d for d in done if d["pieces"]]
    return dict(turns=len(res), prebuffer_ms=prebuffer_ms,
                ttfa_p50=pct([d["ttfa_s"] for d in res], 0.5), ttfa_p95=pct([d["ttfa_s"] for d in res], 0.95),
                first_piece_wait_p50=pct([d["first_piece_wait_s"] for d in res], 0.5),
                first_frame_after_piece_p50=pct([d["first_frame_after_piece_s"] for d in res], 0.5),
                rtf_mean=round(sum(d["synth_s"] for d in res) / max(1e-9, sum(d["audio_s"] for d in res)), 3),
                underrun_turns=sum(1 for d in res if d["underruns"]), underruns=sum(d["underruns"] for d in res),
                underrun_s=round(sum(d["underrun_s"] for d in res), 2),
                starved_turns=sum(1 for d in res if d["starved"]), starved_s=round(sum(d["starved_s"] for d in res), 2),
                audio_s=round(sum(d["audio_s"] for d in res), 1), detail=res)


# ------------------------------------------------------------------ driver
def child(args) -> dict:
    mask = None if args.mask == "all" else [int(x) for x in args.mask.split(",")]
    if args.child == "engine":
        return run_engine(mask, args.threads, args.quantize)
    return run_stream(mask, args.threads, args.quantize, args.prebuffer, args.turns)


def spawn(kind: str, mask: str, threads: int, quantize: bool, prebuffer: int = 160, which: str = "all") -> dict:
    cmd = [sys.executable, __file__, "--child", kind, "--mask", mask, "--threads", str(threads),
           "--prebuffer", str(prebuffer), "--turns", which] + (["--quantize"] if quantize else [])
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, env=dict(os.environ, PYTHONUTF8="1"))
    line = next((l for l in out.stdout.splitlines()[::-1] if l.startswith("{")), None)
    if line is None:
        raise RuntimeError(f"{kind} {mask} failed:\n{out.stdout[-2000:]}\n{out.stderr[-3000:]}")
    return json.loads(line)


def p_cores(n: int) -> str:
    """n logical CPUs on distinct physical P-cores (Windows numbers SMT siblings next to each other)."""
    from app.system import hardware
    hw = hardware.detect()
    perf = hw.perf_cpus or hw.usable_cpus
    step = 2 if hw.smt else 1
    picks = perf[::step][:n]
    return ",".join(map(str, picks))


def markdown(hw: str, a: dict, b: dict, chosen_q: bool) -> str:
    L = ["# Phase 3: streaming speech with Pocket TTS", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `eval/tts_bench.py` on {hw}.", "",
         "Pocket TTS (Kyutai, 100M parameters, CPU) has streaming **output** but no streaming **input**: it "
         "reads the whole text prompt before generating. Streaming input is built around it "
         "(`backend/app/audio/tts.py`): the LLM's text is cut into pieces as it arrives, each piece is "
         "synthesized with streamed output into a ring buffer while the previous one plays, and the "
         "audio callback plays from the ring behind a prebuffer and a jitter buffer.", ""]
    if a:
        L += ["## A. The engine alone", "",
              f"Every distinct line the Wake Agent said in the Phase 1 golden run ({next(iter(a.values()))['lines']} lines). "
              "RTF = synthesis time / audio length (below 1 is faster than real time). WER = Parakeet's "
              "transcript of the synthesized audio against the text.", "",
              "| configuration | load s | RAM MB | RTF mean | RTF p95 | first frame p50 s | p95 s | WER |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for k, v in a.items():
            L.append(f"| {k} | {v['load_s']} | {v['rss_mb']} | {v['rtf_mean']} | {v['rtf_p95']} | "
                     f"{v['first_frame_p50']} | {v['first_frame_p95']} | {v['wer'] * 100:.1f} % |")
        L += ["", f"Runtime default: **{'int8' if chosen_q else 'float32'}** (`[tts] quantize`).", ""]
    if b:
        L += ["## B. Streaming replay of the recorded LLM turns", "",
              "Real token timings from the Phase 1 golden run (Gemma 4 E2B on llama-server, CPU). TTFA is "
              "measured from the first token of the spoken text to the first sample handed to the "
              "audio device; it includes waiting for the first piece of text. *Underrun*: playback "
              "ran dry while synthesis was behind (audible gap). *Starved*: playback waited for the "
              "LLM's text (also a gap, but not the TTS's).", "",
              "| configuration | turns | TTFA p50 s | TTFA p95 s | of which text wait p50 s | first frame after piece p50 s | RTF | turns with underruns | underrun s | starved s | audio s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for k, v in b.items():
            L.append(f"| {k} | {v['turns']} | {v['ttfa_p50']} | {v['ttfa_p95']} | {v['first_piece_wait_p50']} | "
                     f"{v['first_frame_after_piece_p50']} | {v['rtf_mean']} | {v['underrun_turns']} | {v['underrun_s']} | "
                     f"{v['starved_s']} | {v['audio_s']} |")
        L += [""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["engine", "stream", "both"], default="both")
    ap.add_argument("--child", choices=["engine", "stream"])
    ap.add_argument("--mask", default="all")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--quantize", action="store_true")
    ap.add_argument("--prebuffer", type=int, default=160)
    ap.add_argument("--turns", default="all")
    args = ap.parse_args()
    if args.child:
        print(json.dumps(child(args)))
        return 0
    from app import settings
    from app.system import hardware
    hw = hardware.detect().summary()
    print(hw, flush=True)
    prev = OUT / "phase3_tts.json"
    old = json.loads(prev.read_text(encoding="utf-8")) if prev.exists() else {}
    a, b = old.get("engine", {}), old.get("stream", {})
    four, two, one = p_cores(4), p_cores(2), p_cores(1)
    if args.part in ("engine", "both"):
        a = {}
        for q in (False, True):
            name = f"4 P-cores ({four}), 2 threads, {'int8' if q else 'float32'}"
            a[name] = spawn("engine", four, 2, q)
            print("A", name, {k: v for k, v in a[name].items() if k != "rows"}, flush=True)
    chosen_q = bool(settings.load()["tts"]["quantize"])
    if args.part in ("stream", "both"):
        b = {}
        runs = [(f"4 P-cores ({four}), 2 threads, prebuffer 160 ms", four, 2, 160),
                (f"2 P-cores ({two}), 2 threads, prebuffer 160 ms", two, 2, 160),
                (f"1 P-core ({one}), 1 thread, prebuffer 160 ms", one, 1, 160),
                ("Windows default scheduling (all CPUs), 2 threads, prebuffer 160 ms", "all", 2, 160)]
        runs += [(f"4 P-cores ({four}), 2 threads, prebuffer {pb} ms", four, 2, pb) for pb in (0, 80, 320)]
        for name, mask, th, pb in runs:
            b[name] = spawn("stream", mask, th, chosen_q, pb)
            print("B", name, {k: v for k, v in b[name].items() if k != "detail"}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    prev.write_text(json.dumps(dict(hardware=hw, engine=a, stream=b), indent=1), encoding="utf-8")
    (OUT / "phase3_tts.md").write_text(markdown(hw, a, b, chosen_q), encoding="utf-8")
    print(f"wrote {OUT / 'phase3_tts.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
