"""Stage 1 of the golden pipeline evaluation: video -> MediaPipe -> raw per-frame measurements,
cached per clip. This is the app's own landmark runner and feature code, run offline (faster
than real time) on the golden clips at 15 Hz, exactly as run_live_3s.py reads a video file:
every round(fps / 15)-th frame, timestamp = frame_index * 1000 / fps.

The cache key covers the clip's SHA-256, the extractor source files, the MediaPipe model files
and the [vision] config section, so any change re-extracts.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FACE_PTS_EVERY = 15          # keep full face landmarks once per second (viewpoint-transform checks)
SOURCES = ("backend/app/drowsiness/features.py", "backend/app/drowsiness/landmarks.py", "eval/tcn/extract.py")


def extractor_key(vision_cfg: dict, face_model: str, pose_model: str) -> str:
    h = hashlib.sha256()
    for rel in SOURCES:
        h.update((ROOT / rel).read_bytes())
    for p in (face_model, pose_model):
        h.update(hashlib.sha256(Path(p).read_bytes()).digest())
    h.update(json.dumps(vision_cfg, sort_keys=True).encode())
    return h.hexdigest()[:16]


def extract_clip(video: str, out: Path, vision_cfg: dict, face_model: str, pose_model: str,
                 key: str, target_fps: float = 15.0) -> dict:
    """Run the landmark pipeline over one clip and save an .npz. Returns a small summary."""
    import cv2

    from app.drowsiness.features import raw_frame
    from app.drowsiness.landmarks import LandmarkRunner, fit_frame

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, round(fps / target_fps))
    W, H = int(vision_cfg["width"]), int(vision_cfg["height"])
    runner = LandmarkRunner(face_model, pose_model, vision_cfg)
    rows_t, rows_idx, face, rot, bbox, pose = [], [], [], [], [], []
    sub_idx, sub_pts = [], []
    nan7, nan33 = np.full(7, np.nan, np.float32), np.full((33, 4), np.nan, np.float32)
    frame_idx, n, t0 = 0, 0, time.perf_counter()
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % stride == 0:
                img = fit_frame(bgr, W, H)
                lm = runner.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), int(round(frame_idx * 1000.0 / fps)))
                f = raw_frame(lm.face_pts, lm.face_matrix, lm.pose_pts, W, H)
                rows_t.append(frame_idx / fps)
                rows_idx.append(frame_idx)
                face.append(f.face if f.face is not None else nan7)
                rot.append(f.face_rotation.astype(np.float32) if f.face_rotation is not None
                           else np.full((3, 3), np.nan, np.float32))
                if f.face_pts is not None:
                    p = f.face_pts
                    bbox.append([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])
                    if n % FACE_PTS_EVERY == 0:
                        sub_idx.append(n)
                        sub_pts.append(p.astype(np.float16))
                else:
                    bbox.append([np.nan] * 4)
                pose.append(lm.pose_pts if lm.pose_pts is not None else nan33)
                n += 1
            frame_idx += 1
    finally:
        cap.release()
        runner.close()
    secs = time.perf_counter() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(
        tmp, t=np.asarray(rows_t, np.float64), frame_idx=np.asarray(rows_idx, np.int32),
        face=np.asarray(face, np.float32), rot=np.asarray(rot, np.float32),
        face_bbox=np.asarray(bbox, np.float32), pose=np.asarray(pose, np.float32),
        face_pts_idx=np.asarray(sub_idx, np.int32),
        face_pts=np.asarray(sub_pts, np.float16) if sub_pts else np.zeros((0, 478, 3), np.float16),
        info=np.asarray(json.dumps(dict(fps=fps, stride=stride, width=W, height=H, key=key,
                                        video=video, frames_read=frame_idx, seconds=secs))))
    tmp.replace(out)
    return dict(samples=n, frames=frame_idx, seconds=round(secs, 1), ms_per_sample=round(1000 * secs / max(1, n), 2))


def load_cache(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["info"] = json.loads(str(d["info"]))
    return d
