"""Installation estimates from the golden DEV clips (never the reported test clips):

1. The in-car camera view of a seated driver looking at the road (the viewpoint target for
   enrollment): chordal mean head rotation over non-drowsy frames, in the TCN's angle convention;
   shoulder-line tilt, torso turn (from the shoulders' depth difference) and head height.
2. Ranges for the driver-position check: shoulder width / height in the frame and torso speed of
   seated drivers (percentiles), so the check never rejects a seated golden driver.
3. A real-data check of the viewpoint transform: within a clip, take two non-drowsy frames of the
   same driver whose head orientation differs by 6-25 deg; rotate the first frame's 3-D landmarks
   by the measured relative rotation and compare the predicted EAR / MAR / gaze with the second
   frame's measured values, against the "no transform" prediction (first frame's values).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _non_drowsy(gt: dict, t: np.ndarray) -> np.ndarray:
    labels = np.array([-1 if v is None else v for v in gt["frame_labels"]], np.int8)
    idx = np.minimum((t * gt["fps"]).astype(int), len(labels) - 1)
    return labels[idx] == 0


def estimate(golden, paths: dict, clip_ids: list[str], out: Path) -> dict:
    from app.drowsiness.features import matrix_to_euler, posture_features
    from app.drowsiness.readiness import SPEED_WINDOW_S
    from app.drowsiness.viewpoint import mean_rotation, transform_face
    from app.drowsiness.features import face_features
    from tcn.extract import load_cache

    per_clip, all_rot = [], []
    widths, ys, speeds, head_hs, tilts, turns = [], [], [], [], [], []
    val = dict(n=0, err_transform=[], err_none=[], feats=("ear", "mar", "gaze_h", "gaze_v"))
    for cid in clip_ids:
        c = load_cache(paths[cid])
        gt = golden.gt(cid)
        W, H = c["info"]["width"], c["info"]["height"]
        nd = _non_drowsy(gt, c["t"])
        has_face = np.all(np.isfinite(c["face"]), axis=1)
        sel = nd & has_face
        rots = c["rot"][sel].astype(np.float64)
        m = mean_rotation(rots)
        ang = matrix_to_euler(m)
        all_rot.append(m)
        # torso
        pose = c["pose"]
        ok = nd & np.all(np.isfinite(pose[:, [0, 11, 12], :]).reshape(len(pose), -1), axis=1)
        vis = np.min(pose[:, [0, 11, 12], 3], axis=1) >= 0.4
        ok &= np.where(np.isfinite(vis), vis, False)
        P = pose[ok]
        ls, rs, nose = P[:, 11], P[:, 12], P[:, 0]
        dx, dy = (rs[:, 0] - ls[:, 0]) * W, (rs[:, 1] - ls[:, 1]) * H
        dz = (rs[:, 2] - ls[:, 2]) * W
        w = np.hypot(dx, dy)
        line = (np.degrees(np.arctan2(dy, dx)) + 90.0) % 180.0 - 90.0
        turn = np.degrees(np.arctan2(dz, -dx))          # shoulder depth difference vs width (dx<0 frontal)
        mx, my = 0.5 * (ls[:, 0] + rs[:, 0]) * W, 0.5 * (ls[:, 1] + rs[:, 1]) * H
        tt = c["t"][ok]
        sp = []
        for i in range(1, len(tt)):
            if 0 < tt[i] - tt[i - 1] < 0.2:
                sp.append(math.hypot(mx[i] - mx[i - 1], my[i] - my[i - 1]) / (0.5 * (w[i] + w[i - 1])) / (tt[i] - tt[i - 1]))
        # median over SPEED_WINDOW_S like the check does
        k = max(1, int(round(SPEED_WINDOW_S * 15)))
        sp_med = [float(np.median(sp[i:i + k])) for i in range(0, max(0, len(sp) - k))]
        hh = np.array([posture_features(p)[2] for p in P]) if len(P) else np.array([])
        widths += list(w / W); ys += list(my / H); speeds += sp_med; head_hs += list(hh); tilts += list(line)
        turns += list(turn)
        per_clip.append(dict(clip=cid, non_drowsy_face_frames=int(sel.sum()),
                             head_angles_tcn=[round(a, 1) for a in ang],
                             pose_frames=int(ok.sum()), pose_share_non_drowsy=round(float(ok.sum() / max(1, nd.sum())), 3),
                             shoulder_line_deg=round(float(np.median(line)), 1) if len(line) else None,
                             torso_turn_deg=round(float(np.median(turn)), 1) if len(turn) else None,
                             head_h=round(float(np.median(hh)), 3) if len(hh) else None))
        # ---- transform validation on real frames ----
        sub_idx, sub_pts = c["face_pts_idx"], c["face_pts"].astype(np.float32)
        good = [j for j, i in enumerate(sub_idx) if sel[i]]
        rng = np.random.default_rng(0)
        for j in good:
            i = sub_idx[j]
            # partner frames within 1-8 s, non-drowsy, with a 6-25 deg relative rotation
            cand = np.flatnonzero(sel & (np.abs(c["t"] - c["t"][i]) <= 8.0) & (np.abs(c["t"] - c["t"][i]) >= 1.0))
            if not len(cand):
                continue
            k2 = cand[rng.integers(len(cand))]
            ra, rb = c["rot"][i].astype(np.float64), c["rot"][k2].astype(np.float64)
            d = rb @ ra.T
            deg = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(d) - 1) / 2))))
            if not 6.0 <= deg <= 25.0:
                continue
            fa = face_features(sub_pts[j], ra)
            pred = transform_face(sub_pts[j], ra, d, W, H)
            meas = c["face"][k2]
            sel_f = [0, 1, 5, 6]
            val["err_transform"].append(np.abs(pred[sel_f] - meas[sel_f]))
            val["err_none"].append(np.abs(fa[sel_f] - meas[sel_f]))
            val["n"] += 1
    mount = matrix_to_euler(mean_rotation(all_rot))
    q = lambda a, p: round(float(np.percentile(a, p)), 3) if len(a) else None
    et, en = np.asarray(val["err_transform"]), np.asarray(val["err_none"])
    validation = dict(pairs=val["n"])
    if val["n"]:
        for k, name in enumerate(val["feats"]):
            validation[name] = dict(median_abs_error_transform=round(float(np.median(et[:, k])), 4),
                                    median_abs_error_no_transform=round(float(np.median(en[:, k])), 4),
                                    transform_better_share=round(float(np.mean(et[:, k] < en[:, k])), 3))
    res = dict(clips=per_clip,
               mount_euler_deg=[round(a, 1) for a in mount],
               torso=dict(shoulder_line_deg_median=q(tilts, 50), torso_turn_deg_median=q(turns, 50),
                          head_h_p01_p50_p99=[q(head_hs, 1), q(head_hs, 50), q(head_hs, 99)]),
               position_ranges=dict(shoulder_width_frac_p0_5_p99_5=[q(widths, 0.5), q(widths, 99.5)],
                                    shoulder_y_frac_p0_5_p99_5=[q(ys, 0.5), q(ys, 99.5)],
                                    torso_speed_p50_p99_p99_9=[q(speeds, 50), q(speeds, 99), q(speeds, 99.9)],
                                    shoulder_line_abs_p99=q(np.abs(tilts), 99)),
               transform_validation=validation)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return res
