#!/usr/bin/env python3
"""Golden-dataset evaluation of the drowsiness pipeline, one command:

    backend\\.venv\\Scripts\\python eval\\golden_pipeline.py                 # test clips, full report
    backend\\.venv\\Scripts\\python eval\\golden_pipeline.py --split dev     # installation-estimate clips
    backend\\.venv\\Scripts\\python eval\\golden_pipeline.py --extract-only  # just fill the landmark cache

video -> MediaPipe -> features -> driver-position check -> 45-frame window -> TCN -> thresholds
-> 2-of-3 gate -> episodes, using the app's own modules (backend/app/drowsiness). The first run
extracts landmarks (cached in results/golden_cache, keyed by video, code and model hashes);
re-scoring after a change to the model, thresholds, gate or position check takes seconds.

Writes docs/reports/phase1_golden.md and .json (or --out).
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "eval")]

import yaml  # noqa: E402

from app import settings  # noqa: E402
from app.config import Config  # noqa: E402
from harness.golden import Golden, sha256  # noqa: E402
from tcn.extract import extract_clip, extractor_key  # noqa: E402


def _extract_job(args):
    import os
    os.environ.setdefault("GLOG_minloglevel", "2")
    return args[0], extract_clip(*args[1:])


def ensure_cache(golden: Golden, clip_ids: list[str], cfg: dict, ecfg: dict, workers: int) -> dict[str, Path]:
    app_cfg = Config()
    key = extractor_key(cfg["vision"], app_cfg.face_model, app_cfg.pose_model)
    cache = ROOT / ecfg["cache_dir"]
    paths, jobs = {}, []
    for cid in clip_ids:
        clip = golden.clip(cid)
        out = cache / f"{cid}__{key}.npz"
        paths[cid] = out
        if out.is_file():
            continue
        if sha256(Path(clip["abs_path"])) != clip["sha256"]:
            raise SystemExit(f"golden video changed or missing for {cid}: refusing to evaluate")
        jobs.append((cid, clip["abs_path"], out, cfg["vision"], app_cfg.face_model, app_cfg.pose_model, key))
    if jobs:
        print(f"extracting landmarks for {len(jobs)} clip(s) with {workers} worker(s) ...", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_extract_job, j) for j in jobs]
            for f in as_completed(futs):
                cid, info = f.result()
                print(f"  {cid}: {info}", flush=True)
    return paths


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=["test", "dev", "both"], default="test")
    p.add_argument("--config", default=str(ROOT / "eval" / "config" / "golden_pipeline.yaml"))
    p.add_argument("--app-config", default=None, help="config/companion.toml override")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--extract-only", action="store_true")
    p.add_argument("--llm-turns", action="store_true",
                   help="test clips: run the Wake Agent with a local LLM on every episode the replay opens")
    p.add_argument("--llm-url", default="http://127.0.0.1:8080/v1", help="llama-server (OpenAI-compatible)")
    p.add_argument("--llm-model", default="gemma-4-E2B-it-Q4_0")
    p.add_argument("--gate-study", action="store_true",
                   help="dev clips only: compare gate settings (window/agree/stride/clear) on the same model outputs")
    p.add_argument("--estimate", action="store_true",
                   help="dev clips only: estimate the camera viewpoint and position-check ranges, "
                        "and check the viewpoint transform on real frames")
    p.add_argument("--out", default=str(ROOT / "docs" / "reports" / "phase1_golden"))
    a = p.parse_args()

    ecfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    cfg = settings.load(a.app_config)
    golden = Golden()
    problems = [x for x in golden.verify(check_media=False)]
    if problems:
        raise SystemExit("golden dataset checksum problems:\n  " + "\n  ".join(problems))
    if a.estimate or a.gate_study:
        a.split = "dev"
    splits = ["test", "dev"] if a.split == "both" else [a.split]
    clip_ids = [c for s in splits for c in ecfg["clips"][s]]
    paths = ensure_cache(golden, clip_ids, cfg, ecfg, a.workers or int(ecfg.get("workers", 4)))
    if a.extract_only:
        return 0
    if a.estimate:
        from tcn.estimate import estimate
        estimate(golden, paths, ecfg["clips"]["dev"], ROOT / "docs" / "reports" / "phase1_installation_estimates")
        return 0
    if a.gate_study:
        import json as _json
        from tcn.score import gate_study
        variants = ecfg["gate_study"]
        res = gate_study(golden, paths, ecfg["clips"]["dev"], cfg, ecfg, variants)
        outp = ROOT / "docs" / "reports" / "phase1_gate_study_dev.json"
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(_json.dumps(res, indent=1), encoding="utf-8")
        print(f"wrote {outp}")
        return 0
    if a.llm_turns:
        import asyncio
        import json as _json
        from tcn.extract import load_cache
        from tcn.llm_turns import run_episodes
        from tcn.score import golden_baseline, replay
        from app.drowsiness.tcn import TcnModel
        t = cfg["tcn"]
        model = TcnModel(settings.resolve(t["model"]), settings.resolve(t["meta"]), t.get("sha256"))
        starts = []
        for cid in ecfg["clips"]["test"]:
            cache = load_cache(paths[cid])
            case = next(c for c in golden.cases.values() if c["clip"]["clip_id"] == cid and c["scenario"] in ("S01", "S02"))
            base = golden_baseline(cache, case["calibration"]["start_s"], case["calibration"]["end_s"], cfg["calibration"])
            run = replay(cache, base, cfg, model)
            starts += [dict(e, clip=cid) for e in run["events"] if e["type"] == "episode_started"]
        print(f"{len(starts)} episodes; running the Wake Agent on {a.llm_model} ...", flush=True)
        res = asyncio.run(run_episodes(starts, cfg, a.llm_url, a.llm_model,
                                       ROOT / "docs" / "reports" / "phase1_wake_turns.jsonl"))
        outp = ROOT / "docs" / "reports" / "phase1_wake_llm.json"
        outp.write_text(_json.dumps(res, indent=1), encoding="utf-8")
        print(_json.dumps({k: v for k, v in res.items() if k != "sample_lines"}, indent=1))
        return 0
    from tcn.score import run_report
    run_report(golden, paths, splits, ecfg, cfg, Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
