"""Stage 2 of the golden pipeline evaluation: replay cached measurements through the app's
DrowsinessPipeline (the real TCN) and score it against the golden labels.

Labels: the NTHU-DDD testing set labels drowsiness only (0/1 per frame); there are no yawn labels,
so "yawn" precision/recall cannot be measured and is reported as such. Scored:
  * window level, every 15 Hz inference: a 3 s window is "drowsy" if >= window_drowsy_share of its
    labelled frames are drowsy (the training label rule); predictions are the thresholded class;
    windows that were not run (driver not in position, warming up) or had no reliable face data
    are their own rows in the confusion matrix, never silently "alert"
  * event level: golden drowsy events vs the episodes the 2-of-3 gate opened (what reaches the
    agent): missed episodes, false alarms per hour, detection delay
Calibration follows the golden plan: the first 45 face frames inside the case's calibration span
(run_live_3s.py's rule), and that span is excluded from scoring.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
ROWS = ("alert", "yawn", "severe_drowsy", "no_reliable_data", "not_inferred")


# ---------------------------------------------------------------- replay
def raw_frames(cache: dict):
    """Cached arrays -> RawFrame per 15 Hz sample (face box as a 2-point stand-in for the mesh)."""
    from app.drowsiness.features import RawFrame, posture_features
    W, H = cache["info"]["width"], cache["info"]["height"]
    for i in range(len(cache["t"])):
        face = cache["face"][i]
        has_face = bool(np.all(np.isfinite(face)))
        pose = cache["pose"][i]
        has_pose = bool(np.all(np.isfinite(pose)))
        bb = cache["face_bbox"][i]
        pts = np.array([[bb[0], bb[1], 0.0], [bb[2], bb[3], 0.0]], np.float32) if has_face else None
        yield RawFrame(face=face if has_face else None,
                       pose=posture_features(pose) if has_pose else None,
                       face_pts=pts, face_rotation=cache["rot"][i] if has_face else None,
                       pose_pts=pose if has_pose else None, width=W, height=H)


def golden_baseline(cache: dict, start_s: float, end_s: float, calib_cfg: dict):
    """run_live_3s.py:181-191 on the calibration span: median of the first `frames` face frames and
    of the pose frames seen meanwhile; EAR clipped; pose fallback if no pose frames."""
    from app.drowsiness.window import Baseline
    n = int(calib_cfg["frames"])
    t = cache["t"]
    face, pose = [], []
    from app.drowsiness.features import posture_features
    for i in np.flatnonzero((t >= start_s) & (t < end_s)):
        f = cache["face"][i]
        if np.all(np.isfinite(f)):
            face.append(f)
        p = cache["pose"][i]
        if np.all(np.isfinite(p)):
            v = posture_features(p)
            if v is not None:
                pose.append(v)
        if len(face) >= n:
            break
    if len(face) < n:
        return None
    fb = np.median(np.asarray(face), axis=0).astype(np.float32)
    fb[0] = np.clip(fb[0], *calib_cfg["ear_clip"])
    pb = np.median(np.asarray(pose), axis=0).astype(np.float32) if pose else \
        np.asarray(calib_cfg["pose_fallback"], np.float32)
    return Baseline(fb, pb, dict(face="golden_span", pose="golden_span" if pose else "fallback"),
                    dict(frames=len(face), pose_frames=len(pose)))


def variant_baseline(base, mode: str, cfg: dict):
    """The golden seated baseline, or what enrollment would store for the same driver:
    enrolled_transformed: head angles = the configured in-car mount angles (the viewpoint transform's
        output); EAR, MAR, gaze and posture as measured seated (the transform's effect on them at
        these angles is within frame noise, docs/reports/phase1_installation_estimates.json)
    enrolled_untransformed: a frontal enrollment stored as-is: head angles 0."""
    from app.drowsiness.window import Baseline
    if mode == "golden_span":
        return base
    face = base.face.copy()
    if mode == "enrolled_transformed":
        face[2:5] = cfg["calibration"]["viewpoint"]["mount_euler_deg"]
    elif mode == "enrolled_untransformed":
        face[2:5] = 0.0
    else:
        raise ValueError(f"unknown baseline mode {mode}")
    return Baseline(face, base.pose.copy(), dict(face=mode, pose=base.source.get("pose", "")), dict(base.info))


def replay(cache: dict, baseline, cfg: dict, model) -> dict:
    from app.drowsiness.pipeline import DrowsinessPipeline
    pipe = DrowsinessPipeline(model.meta, model.probs, baseline, cfg, calibrated=True)
    steps, events = [], []
    t0 = time.perf_counter()
    infer_ms = []
    for t, raw in zip(cache["t"], raw_frames(cache)):
        a = time.perf_counter()
        r = pipe.step(raw, float(t))
        dt = (time.perf_counter() - a) * 1000
        if r.probs is not None and r.cls is not None and r.cls >= 0:
            infer_ms.append(dt)
        steps.append((float(t), r.position, r.state, None if r.cls is None else int(r.cls),
                      None if r.probs is None else [float(x) for x in r.probs], r.agreed))
        events += r.events
    return dict(steps=steps, events=events, seconds=time.perf_counter() - t0, step_ms=infer_ms)


# ---------------------------------------------------------------- scoring helpers
def window_label(labels: np.ndarray, fps: float, t_end: float, seconds: float, share: float) -> int | None:
    """1/0 for the window (t_end - seconds, t_end], None if it has no labelled frames."""
    a, b = int(np.floor((t_end - seconds) * fps)) + 1, int(np.floor(t_end * fps)) + 1
    seg = labels[max(0, a):min(len(labels), b)]
    seg = seg[seg >= 0]
    if seg.size == 0:
        return None
    return int(np.mean(seg) >= share)


def excluded(t: float, spans) -> bool:
    return any(a <= t < b for a, b in spans)


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return dict(precision=p, recall=r, f1=f, tp=tp, fp=fp, fn=fn)


def episode_spans(events: list[dict], end_t: float) -> list[tuple[float, float]]:
    spans, start = [], None
    for e in events:
        if e["type"] == "episode_started":
            start = e.get("emitted_at", e["ts"])       # when the agent learns about it
        elif e["type"] == "episode_ended" and start is not None:
            spans.append((start, e.get("emitted_at", e["ts"])))
            start = None
    if start is not None:
        spans.append((start, end_t))
    return spans


def score_clip(clip_id: str, gt: dict, case: dict, run: dict, scfg: dict, det: dict, meta_classes) -> dict:
    fps = float(gt["fps"])
    labels = np.array([-1 if v is None else v for v in gt["frame_labels"]], np.int8)
    excl = [tuple(x) for x in case.get("score_exclude", [])]
    end_t = len(labels) / fps
    share = float(scfg["window_drowsy_share"])
    conf = {r: [0, 0] for r in ROWS}
    position_time = {}
    n_steps = 0
    for t, pos, state, cls, probs, agreed in run["steps"]:
        if excluded(t, excl) or t >= end_t:
            continue
        n_steps += 1
        position_time[pos] = position_time.get(pos, 0) + 1
        y = window_label(labels, fps, t, 3.0, share)
        if y is None:
            continue
        if cls is None:
            row = "not_inferred"
        elif cls < 0:
            row = "no_reliable_data"
        else:
            row = meta_classes[cls]
        conf[row][y] += 1
    # events: the golden calibration span may be anywhere in the clip (the longest non-drowsy run);
    # an event overlapping an excluded span is not scored
    overlaps = lambda on, off: any(on < b and off > a for a, b in excl)
    gt_events = [tuple(e) for e in gt["events"] if not overlaps(*e)]
    starts = [e.get("emitted_at", e["ts"]) for e in run["events"]
              if e["type"] == "episode_started" and not excluded(e.get("emitted_at", e["ts"]), excl)]
    spans = episode_spans(run["events"], end_t)
    early, late = det["event_early_s"], det["event_late_s"]
    matched = []
    for on, off in gt_events:
        lo, hi = on - early, off + late
        hits = [max(a, lo) for a, b in spans if a <= hi and b >= lo]
        if hits:
            first = min(hits)
            already = any(a < on - early <= b for a, b in spans)
            matched.append(dict(onset=on, offset=off, detected=True, delay_s=round(max(0.0, first - on), 2),
                                already_open=already))
        else:
            matched.append(dict(onset=on, offset=off, detected=False, delay_s=None, already_open=False))
    fa_before, fa_after = det["false_alarm_margin_before_s"], det["false_alarm_margin_after_s"]
    false_alarms = [s for s in starts if not any(on - fa_before <= s <= off + fa_after for on, off in gt_events)]
    scored_len = end_t - sum(min(b, end_t) - a for a, b in excl if a < end_t)
    drowsy_len = sum(min(off, end_t) - on for on, off in gt_events)
    return dict(clip_id=clip_id, steps=n_steps, confusion=conf, position_steps=position_time,
                events=matched, episodes=len(starts), false_alarms=len(false_alarms),
                false_alarm_times=[round(x, 1) for x in false_alarms],
                scored_s=round(scored_len, 1), non_drowsy_s=round(max(0.0, scored_len - drowsy_len), 1),
                replay_s=round(run["seconds"], 2),
                inference_step_ms=dict(p50=float(np.percentile(run["step_ms"], 50)) if run["step_ms"] else None,
                                       p95=float(np.percentile(run["step_ms"], 95)) if run["step_ms"] else None))


def totals(clips: list[dict]) -> dict:
    conf = {r: [sum(c["confusion"][r][k] for c in clips) for k in (0, 1)] for r in ROWS}
    pos_any = conf["yawn"][1] + conf["severe_drowsy"][1]
    neg_any = conf["yawn"][0] + conf["severe_drowsy"][0]
    gt_pos = sum(conf[r][1] for r in ROWS)
    gt_neg = sum(conf[r][0] for r in ROWS)
    inferred = sum(conf[r][k] for r in ("alert", "yawn", "severe_drowsy") for k in (0, 1))
    events = [e for c in clips for e in c["events"]]
    det = [e for e in events if e["detected"]]
    delays = [e["delay_s"] for e in det]
    fresh = [e["delay_s"] for e in det if not e["already_open"]]
    non_drowsy_h = sum(c["non_drowsy_s"] for c in clips) / 3600
    fa = sum(c["false_alarms"] for c in clips)
    return dict(
        confusion=conf,
        drowsy_any=prf(pos_any, neg_any, gt_pos - pos_any),                       # yawn or severe vs GT drowsy
        severe_only=prf(conf["severe_drowsy"][1], conf["severe_drowsy"][0], gt_pos - conf["severe_drowsy"][1]),
        alert=prf(conf["alert"][0], conf["alert"][1], gt_neg - conf["alert"][0]),
        inferred_share=round(inferred / max(1, gt_pos + gt_neg), 4),
        windows=dict(gt_drowsy=gt_pos, gt_non_drowsy=gt_neg),
        events=dict(total=len(events), detected=len(det), missed=len(events) - len(det),
                    recall=round(len(det) / len(events), 4) if events else None,
                    already_open=sum(e["already_open"] for e in det),
                    delay_p50_s=float(np.percentile(delays, 50)) if delays else None,
                    delay_p95_s=float(np.percentile(delays, 95)) if delays else None,
                    fresh_delay_p50_s=float(np.percentile(fresh, 50)) if fresh else None,
                    fresh_delay_p95_s=float(np.percentile(fresh, 95)) if fresh else None,
                    episodes=sum(c["episodes"] for c in clips), false_alarms=fa,
                    non_drowsy_hours=round(non_drowsy_h, 3),
                    false_alarms_per_hour=round(fa / non_drowsy_h, 2) if non_drowsy_h else None))


# ---------------------------------------------------------------- report
def _fmt(v, pct=False):
    if v is None:
        return "n/a"
    return f"{100 * v:.1f} %" if pct else (f"{v:.3f}" if isinstance(v, float) else str(v))


def markdown(res: dict) -> str:
    L = [f"# Phase 1 golden evaluation: {res['split']} clips", "",
         f"Generated {res['generated']} by `eval/golden_pipeline.py` on {res['machine']}. "
         "Re-run with the same command; landmarks are cached, scoring takes seconds.", "",
         "## What was run", "",
         "video (15 Hz) → MediaPipe Face + Pose (training settings) → 12 features → driver-position check "
         "→ 45-frame window → driver_3s_tcn (ONNX) → softmax → meta thresholds → 2-of-3 gate → episodes. "
         "Baseline: first 45 face frames of each case's golden calibration span (excluded from scoring). "
         "No LLM in this replay: episodes end only by clearing (no dismissals).", "",
         "| item | value |", "|---|---|"]
    for k, v in res["provenance"].items():
        L.append(f"| {k} | `{v}` |")
    tt = res["totals"]
    L += ["", "## Window level (every 15 Hz inference, 3 s windows)", "",
          f"A window is drowsy if ≥ {res['scoring']['window_drowsy_share']:.0%} of its labelled frames are drowsy "
          "(training rule). The golden labels have **no yawn class**, so yawn precision/recall is not measurable; "
          "the yawn row shows where yawn predictions fell.", "",
          "| prediction \\ golden | non-drowsy | drowsy |", "|---|---:|---:|"]
    for r in ROWS:
        L.append(f"| {r} | {tt['confusion'][r][0]} | {tt['confusion'][r][1]} |")
    L += ["", "| class (one-vs-rest) | precision | recall | F1 |", "|---|---:|---:|---:|"]
    for name, key in (("drowsy (yawn or severe) vs golden drowsy", "drowsy_any"),
                      ("severe_drowsy vs golden drowsy", "severe_only"), ("alert vs golden non-drowsy", "alert")):
        m = tt[key]
        L.append(f"| {name} | {_fmt(m['precision'], True)} | {_fmt(m['recall'], True)} | {_fmt(m['f1'], True)} |")
    L.append("| yawn | not measurable (no yawn labels) | | |")
    L += ["", f"Windows inferred (in position, reliable face data): {tt['inferred_share']:.1%} of scored windows. "
          "'not_inferred' and 'no_reliable_data' windows count as misses in the recall figures above.", ""]
    e = tt["events"]
    L += ["## Event level (what reaches the agent)", "",
          "| metric | value |", "|---|---:|",
          f"| golden drowsy episodes | {e['total']} |",
          f"| detected (an episode open within onset−{res['detection']['event_early_s']:g} s … "
          f"offset+{res['detection']['event_late_s']:g} s) | {e['detected']} ({_fmt(e['recall'], True)}) |",
          f"| missed episodes | {e['missed']} |",
          f"| … of the detected, an episode was already open at onset | {e['already_open']} |",
          f"| detection delay p50 / p95, all detected | {_fmt(e['delay_p50_s'])} s / {_fmt(e['delay_p95_s'])} s |",
          f"| detection delay p50 / p95, fresh detections only (no episode open at onset) | "
          f"{_fmt(e['fresh_delay_p50_s'])} s / {_fmt(e['fresh_delay_p95_s'])} s |",
          f"| episodes opened | {e['episodes']} |",
          f"| false alarms (episodes outside any golden event ± margins) | {e['false_alarms']} |",
          f"| non-drowsy footage | {e['non_drowsy_hours'] * 60:.1f} min |",
          f"| false alarms per hour of non-drowsy driving | {_fmt(e['false_alarms_per_hour'])} |", "",
          "## Baseline: seated calibration vs enrollment", "",
          "Same clips, same model, only the baseline differs. `golden_span` is the seated calibration "
          "above. `enrolled_transformed` is what enrollment stores after the viewpoint transform (head "
          "angles = the mount angles). `enrolled_untransformed` is a frontal enrollment stored as-is (head "
          "angles 0). In both enrolled modes EAR, MAR, gaze and posture are the seated values (see the "
          "transform check in `phase1_installation_estimates.json`).", "",
          "| baseline | drowsy F1 (window) | severe F1 (window) | episodes detected | false alarms / h | fresh delay p50 s |",
          "|---|---:|---:|---:|---:|---:|", *[
              f"| {m} | {_fmt(v['drowsy_any']['f1'], True)} | {_fmt(v['severe_only']['f1'], True)} | "
              f"{v['events']['detected']}/{v['events']['total']} | {_fmt(v['events']['false_alarms_per_hour'])} | "
              f"{_fmt(v['events']['fresh_delay_p50_s'])} |" for m, v in res.get("baseline_modes", {}).items()], "",
          "## Per clip", "",
          "| clip | scored min | events (det/total) | delay s | episodes | false alarms | in position | no reliable data | replay s |",
          "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for c in res["clips"]:
        n = max(1, c["steps"])
        inpos = c["position_steps"].get("in_position", 0) / n
        nrd = c["confusion"]["no_reliable_data"]
        nrd_share = (nrd[0] + nrd[1]) / n
        dets = [x for x in c["events"] if x["detected"]]
        delays = ", ".join(f"{x['delay_s']:.1f}" for x in dets) or "–"
        L.append(f"| {c['clip_id']} | {c['scored_s'] / 60:.1f} | {len(dets)}/{len(c['events'])} | {delays} | "
                 f"{c['episodes']} | {c['false_alarms']} | {inpos:.1%} | {nrd_share:.1%} | {c['replay_s']:.1f} |")
    L += ["", "Inference step cost (pipeline step incl. TCN, this machine): "
          f"p50 {res['step_ms']['p50']:.2f} ms, p95 {res['step_ms']['p95']:.2f} ms.", ""]
    return "\n".join(L)


def run_report(golden, paths: dict, splits: list[str], ecfg: dict, cfg: dict, out: Path) -> dict:
    from app import settings as S
    from app.drowsiness.tcn import TcnModel, file_sha256
    from tcn.extract import load_cache
    det = yaml.safe_load((ROOT / "eval" / "config" / "thresholds.yaml").read_text(encoding="utf-8"))["detection"]
    t = cfg["tcn"]
    model = TcnModel(S.resolve(t["model"]), S.resolve(t["meta"]), t.get("sha256"))
    results = {}
    modes = ecfg.get("baseline_modes", ["golden_span"])
    for split in splits:
        clips, step_ms = [], []
        by_mode = {m: [] for m in modes[1:]}
        for cid in ecfg["clips"][split]:
            cache = load_cache(paths[cid])
            case = next(c for c in golden.cases.values()
                        if c["clip"]["clip_id"] == cid and c["scenario"] in ("S01", "S02"))
            cal = case["calibration"]
            if cal["clip_id"] != cid:
                raise SystemExit(f"{cid}: calibration from another clip is not supported by this replay")
            base = golden_baseline(cache, cal["start_s"], cal["end_s"], cfg["calibration"])
            if base is None:
                raise SystemExit(f"{cid}: fewer than {cfg['calibration']['frames']} face frames in the calibration span")
            run = replay(cache, base, cfg, model)
            step_ms += run["step_ms"]
            c = score_clip(cid, golden.gt(cid), case, run, ecfg["scoring"], det, model.meta.classes)
            c["baseline"] = base.to_dict()
            clips.append(c)
            for m in modes[1:]:
                vb = variant_baseline(base, m, cfg)
                vr = replay(cache, vb, cfg, model)
                by_mode[m].append(score_clip(cid, golden.gt(cid), case, vr, ecfg["scoring"], det, model.meta.classes))
            print(f"  {cid}: events {sum(e['detected'] for e in c['events'])}/{len(c['events'])}, "
                  f"false alarms {c['false_alarms']}, replay {c['replay_s']} s", flush=True)
        cfg_bytes = Path(cfg["_path"]).read_bytes()
        res = dict(
            split=split, generated=time.strftime("%Y-%m-%d %H:%M"), machine=f"{platform.processor() or platform.machine()}, {platform.system()} {platform.release()}",
            provenance={"golden checksum": golden.version["checksum"],
                        "model sha256": file_sha256(S.resolve(t["model"])),
                        "meta sha256": file_sha256(S.resolve(t["meta"])),
                        "config sha256 (companion.toml)": hashlib.sha256(cfg_bytes).hexdigest()[:16],
                        "thresholds (meta)": json.dumps(model.meta.thresholds),
                        "gate": f"{cfg['gate']['agree']} of {cfg['gate']['window']}, clear {cfg['gate']['clear_s']} s, "
                                f"cooldown {cfg['gate']['cooldown_s']}",
                        "clips": ", ".join(ecfg["clips"][split])},
            scoring=ecfg["scoring"], detection=det, clips=clips, totals=totals(clips),
            baseline_modes={modes[0]: totals(clips)} | {m: totals(v) for m, v in by_mode.items()},
            step_ms=dict(p50=float(np.percentile(step_ms, 50)), p95=float(np.percentile(step_ms, 95))))
        stem = out if len(splits) == 1 else out.with_name(f"{out.name}_{split}")
        stem.parent.mkdir(parents=True, exist_ok=True)
        stem.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        stem.with_suffix(".md").write_text(markdown(res), encoding="utf-8")
        print(f"wrote {stem.with_suffix('.md')}", flush=True)
        results[split] = res
    return results


# ---------------------------------------------------------------- gate study (dev clips only)
def gate_study(golden, paths: dict, clip_ids: list[str], cfg: dict, ecfg: dict, variants: list[dict]) -> list[dict]:
    """Replay the model once per clip, then re-run only the gate + episode logic under several
    settings (the TCN's outputs do not depend on them). For choosing settings on DEV clips."""
    import copy

    from app import settings as S
    from app.drowsiness.gate import AgreementGate, EpisodeTracker
    from app.drowsiness.tcn import NO_DATA, TcnModel
    from tcn.extract import load_cache
    det = yaml.safe_load((ROOT / "eval" / "config" / "thresholds.yaml").read_text(encoding="utf-8"))["detection"]
    t = cfg["tcn"]
    model = TcnModel(S.resolve(t["model"]), S.resolve(t["meta"]), t.get("sha256"))
    runs = {}
    for cid in clip_ids:
        cache = load_cache(paths[cid])
        case = next(c for c in golden.cases.values() if c["clip"]["clip_id"] == cid and c["scenario"] in ("S01", "S02"))
        cal = case["calibration"]
        base = golden_baseline(cache, cal["start_s"], cal["end_s"], cfg["calibration"])
        runs[cid] = (case, replay(cache, base, cfg, model))
    out = []
    for v in variants:
        g = copy.deepcopy(cfg["gate"])
        g.update({k: v[k] for k in ("window", "agree", "clear_s") if k in v})
        stride = int(v.get("stride", 1))
        clips = []
        for cid, (case, run) in runs.items():
            gated = {model.meta.index(c): r for r, c in enumerate(g["classes"], start=1)}
            gate = AgreementGate(g["window"], g["agree"], gated)
            tr = EpisodeTracker(g, {c: r for r, c in enumerate(g["classes"], start=1)})
            events, k = [], 0
            for (tt, pos, state, cls, probs, agreed) in run["steps"]:
                if pos != "in_position" or cls is None:
                    if pos != "in_position":
                        gate.reset()
                    events += tr.step(tt, observed=False, agreed=None)
                    continue
                k += 1
                if (k - 1) % stride:
                    events += tr.step(tt, observed=False, agreed=None)
                    continue
                a = gate.push(cls)
                name = None if a is None else model.meta.classes[a]
                events += tr.step(tt, observed=cls != NO_DATA, agreed=name,
                                  output="no_data" if cls == NO_DATA else model.meta.classes[cls])
            fake = dict(steps=[], events=events, seconds=0.0, step_ms=[])
            clips.append(score_clip(cid, golden.gt(cid), case, fake, ecfg["scoring"], det, model.meta.classes))
        tt = totals(clips)["events"]
        out.append(dict(variant=v, **{k: tt[k] for k in ("total", "detected", "recall", "false_alarms",
                                                           "false_alarms_per_hour", "fresh_delay_p50_s",
                                                           "fresh_delay_p95_s", "episodes")}))
        print(f"  {v}: detected {tt['detected']}/{tt['total']}, FA/h {tt['false_alarms_per_hour']}, "
              f"fresh delay p50 {tt['fresh_delay_p50_s']}", flush=True)
    return out
