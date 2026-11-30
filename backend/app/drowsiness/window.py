"""Baseline-relative 12-feature frames and the 45-frame sliding window (run_live_3s.py:199-226)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .tcn import FACE_MASK

INITIAL_FACE = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)   # run_live_3s.py:136 / build_3s_dataset.py:254
INITIAL_POSE = (0.0, 0.0, 0.0)


@dataclass
class Baseline:
    """A driver's neutral values in the in-car camera view.

    face: [ear, mar, pitch, yaw, roll, gaze_h, gaze_v]  (ear already clipped)
    pose: [tilt, lean, head_h]
    source: how each part was obtained, e.g. {"face": "enrolled", "pose": "fallback"}"""
    face: np.ndarray
    pose: np.ndarray
    source: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(kind="tcn_baseline_v1", face=[float(v) for v in self.face],
                    pose=[float(v) for v in self.pose], source=dict(self.source), info=dict(self.info))

    @classmethod
    def from_dict(cls, d: dict | None) -> "Baseline | None":
        """A stored baseline, or None if `d` is not a valid tcn_baseline_v1 record."""
        if not isinstance(d, dict) or d.get("kind") != "tcn_baseline_v1":
            return None
        try:
            face = np.asarray(d["face"], np.float32)
            pose = np.asarray(d["pose"], np.float32)
        except (KeyError, TypeError, ValueError):
            return None
        if face.shape != (7,) or pose.shape != (3,) or not (np.all(np.isfinite(face)) and np.all(np.isfinite(pose))):
            return None
        if face[0] <= 0:
            return None
        return cls(face, pose, dict(d.get("source") or {}), dict(d.get("info") or {}))

    @classmethod
    def fallback(cls, calib_cfg: dict) -> "Baseline":
        lo, hi = calib_cfg["ear_clip"]
        face = np.asarray(calib_cfg["face_fallback"], np.float32)
        face[0] = np.clip(face[0], lo, hi)
        return cls(face, np.asarray(calib_cfg["pose_fallback"], np.float32),
                   dict(face="fallback", pose="fallback"))


class FeatureAssembler:
    """Raw measurements -> the 12-value TCN frame. On detection loss the last valid values are held
    and the mask (idx 7 face, idx 11 pose) is 0."""

    def __init__(self, baseline: Baseline):
        self.baseline = baseline
        self.reset()

    def reset(self) -> None:
        self.last_f = np.array(INITIAL_FACE, dtype=np.float32)
        self.last_p = np.array(INITIAL_POSE, dtype=np.float32)

    def frame(self, face: np.ndarray | None, pose: np.ndarray | None) -> np.ndarray:
        fb, pb = self.baseline.face, self.baseline.pose
        if face is not None:
            self.last_f[0] = face[0] / fb[0]
            self.last_f[1:7] = face[1:7] - fb[1:7]
            f_mask = 1.0
        else:
            f_mask = 0.0
        if pose is not None:
            self.last_p[:] = pose - pb
            p_mask = 1.0
        else:
            p_mask = 0.0
        return np.concatenate([self.last_f, [f_mask], self.last_p, [p_mask]]).astype(np.float32)


class Window:
    """The last `size` frames (45 = 3 s at 15 Hz)."""

    def __init__(self, size: int):
        self.size = size
        self.frames: deque = deque(maxlen=size)

    def push(self, frame: np.ndarray) -> None:
        self.frames.append(frame)

    def clear(self) -> None:
        self.frames.clear()

    @property
    def full(self) -> bool:
        return len(self.frames) == self.size

    def array(self) -> np.ndarray:
        return np.stack(self.frames, axis=0)

    def face_coverage(self) -> float:
        if not self.frames:
            return 0.0
        return float(np.mean([f[FACE_MASK] for f in self.frames]))
