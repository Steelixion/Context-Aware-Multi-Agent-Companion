"""Phase 4: the whole app under load on fewer CPUs, one command.

    backend/.venv/Scripts/python.exe eval/load_test.py                  # all runs (about 45 min)
    backend/.venv/Scripts/python.exe eval/load_test.py --sets "4 cores" --renderers gpu
    DC_BUDGET=0 ... eval/load_test.py --label no-budget --sets "all 12 threads" --renderers gpu

Each run restricts this process to a CPU set (every child inherits it: the app, its vision
process and the llama-server it starts), then runs the real app with its window on the
monitoring screen, a golden clip as the camera, a spoken question after each reply, the local
LLM and Pocket TTS playing to the real audio device with the samples zeroed (silent). Numbers
come from the app's own metrics log (DC_METRICS_LOG). Writes docs/reports/phase4_load.md/.json;
a run replaces only its own rows.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "backend"))
import ui_bench as ub  # noqa: E402

OUT = ROOT / "docs" / "reports"
QUIET_APP = ROOT / "eval" / "ui" / "quiet_app.py"
HTTP, MCP = 8141, 9441


def pct(values, q):
    v = sorted(x for x in values if x is not None)
    return None if not v else v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def r2(v, n=2):
    return None if v is None else round(v, n)


def llama_servers():
    return [p for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower().startswith("llama-server")]


def run_one(cfg: dict, name: str, cpus: list[int], renderer: str, keep: Path) -> dict:
    if llama_servers():
        raise SystemExit("a llama-server is already running: stop it first (the app must start its own)")
    data = Path(tempfile.mkdtemp(prefix="dc_load_"))
    ub._seed_enrolled(data)
    metrics, log = data / "metrics.jsonl", data / "app.log"
    env = dict(os.environ, DC_DATA_DIR=str(data), DC_VISION_MODE="camera", DC_VIDEO_FILE=str(ROOT / cfg["clip"]),
               DC_ENABLE_MIC="1", DC_MIC_SOURCE="stream", DC_HTTP_API="1", DC_PORT=str(HTTP), DC_ENABLE_SPEAKER="1",
               DC_METRICS_LOG=str(metrics), SLINT_BACKEND=renderer, SLINT_MCP_PORT=str(MCP),
               SLINT_EMIT_DEBUG_INFO="1", PYTHONUTF8="1")
    for k in ("DC_LLM_AUTOSTART", "DC_LLM_URL", "DC_ASR_THREADS"):
        env.pop(k, None)
    text = lambda: log.read_text(encoding="utf-8", errors="replace")

    def rows():
        if not metrics.exists():
            return []
        out = []
        for line in metrics.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out

    def wait(pred, timeout):
        end = time.time() + timeout
        while time.time() < end:
            try:
                if pred():
                    return True
            except OSError:                       # the app's servers are not up yet
                pass
            if p.poll() is not None:              # the app exited
                return False
            time.sleep(0.5)
        return False

    me = psutil.Process()
    own = me.cpu_affinity()
    me.cpu_affinity(cpus)                       # the app and everything it starts inherit this
    try:
        p = subprocess.Popen([sys.executable, str(QUIET_APP)], cwd=str(ROOT / "backend"), env=env,
                             stdout=open(log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    finally:
        me.cpu_affinity(own)                    # the load generator runs beside the "small machine"
    asked, result = [], dict(set=name, cpus=cpus, renderer=renderer)
    t_start = time.time()
    try:
        up = (wait(lambda: ub._mcp(MCP, "tools/list"), 180) and wait(lambda: "[llm] ready after" in text(), 400)
              and wait(lambda: "[tts] pocket-tts ready" in text(), 300)
              and wait(lambda: "[stt] listening" in text(), 120))
        if not up:
            result["error"] = "the app did not come up"
            return result
        result["startup_s"] = round(time.time() - t_start)
        time.sleep(8)
        try:
            ub._click(MCP, "Open monitoring")   # the busiest screen: live camera, values, event log
        except Exception as e:  # noqa: BLE001
            result["ui_note"] = f"could not open monitoring: {e}"
        time.sleep(8)
        t_load = time.time()
        for _ in range(int(cfg["turns"])):
            # wait until the companion has been quiet for a moment, then ask
            wait(lambda: quiet_for(rows(), 2.0), 90)
            ub._stream_speech(HTTP)             # returns 2 s of silence after the speech ended
            end_of_speech = time.time() - 2.0
            asked.append(end_of_speech)
            wait(lambda: any(r.get("event") == "voice_on" and r["ts"] > end_of_speech for r in rows()), 60)
        wait(lambda: quiet_for(rows(), 3.0), 90)
        t_end = time.time()
        result.update(summarise(rows(), text(), asked, t_load, t_end))
    finally:
        ub._close_window()
        try:
            p.wait(timeout=90)
            result["clean_shutdown"] = "[main] stopped" in text()
        except subprocess.TimeoutExpired:
            for proc in psutil.Process(p.pid).children(recursive=True) + [psutil.Process(p.pid)]:
                proc.kill()
            result["clean_shutdown"] = False
        time.sleep(3)
        for proc in llama_servers():
            proc.kill()
        t = text()
        result["tracebacks"] = t.count("Traceback") + t.count("panicked")
        keep.mkdir(parents=True, exist_ok=True)
        tag = re.sub(r"[^a-z0-9]+", "-", f"{name}-{renderer}".lower())
        shutil.copy(log, keep / f"{tag}.log")
        if metrics.exists():
            shutil.copy(metrics, keep / f"{tag}.jsonl")
        if (data / "llama_server.log").exists():
            shutil.copy(data / "llama_server.log", keep / f"{tag}.llama.log")
        shutil.rmtree(data, ignore_errors=True)
    return result


def quiet_for(rows: list[dict], seconds: float) -> bool:
    """Nothing is being said: every voice start is followed by a finished turn, `seconds` ago."""
    on = [r["ts"] for r in rows if r.get("event") == "voice_on"]
    done = [r["ts"] for r in rows if r.get("event") == "turn"]
    if not on:
        return True
    return bool(done) and done[-1] >= on[-1] and time.time() - done[-1] >= seconds


def summarise(rows, log_text, asked, t0, t1) -> dict:
    samples = [r for r in rows if "event" not in r and t0 <= r["ts"] <= t1]
    turns = [r for r in rows if r.get("event") == "turn" and r["ts"] >= t0 and r.get("pieces")]
    transcripts = [r for r in rows if r.get("event") == "transcript" and r["ts"] >= t0]
    voice = [r["ts"] for r in rows if r.get("event") == "voice_on"]
    replies = []
    for i, end in enumerate(asked):
        limit = asked[i + 1] if i + 1 < len(asked) else float("inf")
        first = next((v for v in voice if end < v < limit), None)
        replies.append(None if first is None else first - end)
    cpu = lambda k: [s["processes"][k]["cpu"] for s in samples if k in s["processes"]]
    ram = lambda k: [s["processes"][k]["rss_mb"] for s in samples if k in s["processes"]]
    rtf = [t["rtf"] for t in turns if t.get("rtf") is not None]
    tok = [s["llm_last"]["tok_s"] for s in samples if s.get("llm_last") and s["llm_last"].get("tok_s")]
    ttft = [s["llm_last"]["ttft_s"] for s in samples if s.get("llm_last")]
    clock = [s["clock"]["clock_pct"] for s in samples if s["clock"].get("clock_pct")]
    plan = samples[-1]["plan"] if samples else None
    return dict(
        load_s=round(t1 - t0), plan=plan and dict(tier=plan["tier"], threads=plan["threads"], affinity=plan["affinity"]),
        asked=len(asked), answered=sum(r is not None for r in replies),
        answered_share=r2(sum(r is not None for r in replies) / max(1, len(asked))),
        reply_s_p50=r2(pct(replies, 0.5)), reply_s_max=r2(pct(replies, 1.0)),
        vision_fps_p50=r2(pct([s["vision_fps"] for s in samples], 0.5)),
        vision_fps_min=r2(pct([s["vision_fps"] for s in samples], 0.0)),
        vision_p95_ms=r2(pct([s["vision_p95_ms"] for s in samples], 0.5), 1),
        vision_p95_ms_worst=r2(pct([s["vision_p95_ms"] for s in samples], 1.0), 1),
        stt_s_p50=r2(pct([t["stt_s"] for t in transcripts], 0.5)), stt_s_max=r2(pct([t["stt_s"] for t in transcripts], 1.0)),
        spoken_turns=len(turns), tts_rtf_p50=r2(pct(rtf, 0.5)), tts_rtf_max=r2(pct(rtf, 1.0)),
        ttfa_s_p50=r2(pct([t.get("ttfa_s") for t in turns], 0.5)),
        underrun_turns=sum(1 for t in turns if t.get("underruns")),
        underrun_s=r2(sum(t.get("underrun_s") or 0 for t in turns)),
        underrun_turn_share=r2(sum(1 for t in turns if t.get("underruns")) / max(1, len(turns))),
        llm_tok_s_p50=r2(pct(tok, 0.5), 1), llm_ttft_s_p50=r2(pct(ttft, 0.5)),
        cpu_pct_mean={k: round(statistics.mean(cpu(k))) for k in ("app", "vision", "llm") if cpu(k)},
        ram_mb_max={k: max(ram(k)) for k in ("app", "vision", "llm") if ram(k)},
        clock_pct_p50=r2(pct(clock, 0.5), 0), loop_lag_ms_max=r2(pct([s["loop_lag_ms"] for s in samples], 1.0), 1),
        load_level_max=max((s["load_level"] for s in samples), default=0),
        shed=sorted({step for s in samples for step in s["load_steps"]}),
        vision_restarts=max((s["vision_restarts"] for s in samples), default=0),
        llm_restarts=max((s["llm_restarts"] for s in samples), default=0),
        audio_dropped_s=max((s["audio_dropped_s"] for s in samples), default=0),
        episodes=log_text.count("[wake]"))


def judge(result: dict, rules: dict) -> list[str]:
    if result.get("error"):
        return [result["error"]]
    failed = []
    for key, limit in rules.items():
        value = result.get(key)
        at_least = key in ("vision_fps_p50", "answered_share")
        if value is None or (value < limit if at_least else value > limit):
            failed.append(f"{key} {value} ({'<' if at_least else '>'} {limit})")
    return failed


COLUMNS = [("CPUs", "set"), ("drawing", "renderer"), ("tier", None), ("vision fps", "vision_fps_p50"),
           ("vision p95 ms", "vision_p95_ms"), ("to text s (max)", "stt_s_max"), ("voice rtf max", "tts_rtf_max"),
           ("replies with gaps", None), ("reply s p50 / max", None), ("answered", None), ("LLM tok/s", "llm_tok_s_p50"),
           ("shed", None), ("result", None)]


def markdown(doc: dict, cfg: dict) -> str:
    L = ["# Phase 4: the whole app under load", "",
         f"`eval/load_test.py` on {doc['hardware']}.", "",
         f"Each run: the app with its window on the monitoring screen, `{cfg['clip']}` as the camera, "
         f"{cfg['turns']} spoken questions (7.4 s each) answered by Gemma 4 E2B on the app's own llama-server and "
         "spoken by Pocket TTS to the real audio device (samples zeroed). CPU sets are simulated with process "
         "affinity: caches and memory bandwidth stay those of the whole laptop, so a real small machine will be "
         "somewhat slower.", "",
         "Pass limits: " + ", ".join(f"`{k}` {v}" for k, v in cfg["pass"].items()) + ".", ""]
    for label, runs in doc["runs"].items():
        L += [f"## {'With the CPU budget' if label == 'budget' else label}", "",
              "| " + " | ".join(c for c, _ in COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
        for r in runs.values():
            if r.get("error"):
                L.append(f"| {r['set']} | {r['renderer']} | " + "— | " * (len(COLUMNS) - 3) + f"FAIL: {r['error']} |")
                continue
            cell = {"tier": (r.get("plan") or {}).get("tier"),
                    "replies with gaps": f"{r['underrun_turns']}/{r['spoken_turns']} ({r['underrun_s']} s)",
                    "reply s p50 / max": f"{r['reply_s_p50']} / {r['reply_s_max']}",
                    "answered": f"{r['answered']}/{r['asked']}", "shed": ", ".join(r["shed"]) or "none",
                    "result": "pass" if not r["failed"] else "FAIL: " + "; ".join(r["failed"])}
            L.append("| " + " | ".join(str(cell[c] if k is None else r.get(k)) for c, k in COLUMNS) + " |")
        L += ["", "| CPUs | drawing | CPU % app / vision / llm (100 = 1 CPU) | RAM MB app / vision / llm | clock % | "
              "loop lag max ms | start-up s | restarts | tracebacks |", "|---|---|---|---|---:|---:|---:|---|---:|"]
        for r in runs.values():
            if r.get("error"):
                continue
            triple = lambda d: " / ".join(str(d.get(k, "—")) for k in ("app", "vision", "llm"))
            L.append(f"| {r['set']} | {r['renderer']} | {triple(r['cpu_pct_mean'])} | {triple(r['ram_mb_max'])} | "
                     f"{r['clock_pct_p50']} | {r['loop_lag_ms_max']} | {r['startup_s']} | "
                     f"vision {r['vision_restarts']}, llm {r['llm_restarts']} | {r['tracebacks']} |")
        L.append("")
    return "\n".join(L)


def main() -> int:
    cfg = yaml.safe_load((ROOT / "eval" / "config" / "load_test.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=list(cfg["cpu_sets"]))
    ap.add_argument("--renderers", nargs="+", default=list(cfg["renderers"]), choices=list(cfg["renderers"]))
    ap.add_argument("--label", default="budget", help="table to write into (use another name with DC_BUDGET=0)")
    a = ap.parse_args()
    from app.system import hardware
    path = OUT / "phase4_load.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(runs={})
    doc["hardware"] = hardware.detect().summary()
    print(doc["hardware"], flush=True)
    usable = set(hardware.usable_cpus())
    for name in a.sets:
        cpus = [c for c in cfg["cpu_sets"][name] if c in usable]
        for key in a.renderers:
            renderer = cfg["renderers"][key]
            r = run_one(cfg, name, cpus, renderer, ROOT / "results" / "load_test" / a.label)
            r["failed"] = judge(r, cfg["pass"])
            doc["runs"].setdefault(a.label, {})[f"{name} | {renderer}"] = r
            OUT.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
            (OUT / "phase4_load.md").write_text(markdown(doc, cfg), encoding="utf-8")
            short = {k: r.get(k) for k in ("vision_fps_p50", "vision_p95_ms", "stt_s_max", "tts_rtf_max", "underrun_turns",
                                           "reply_s_p50", "answered", "load_level_max", "tracebacks", "clean_shutdown")}
            print(f"== {a.label} | {name} | {renderer}: {'PASS' if not r['failed'] else 'FAIL ' + '; '.join(r['failed'])}\n   {short}",
                  flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
