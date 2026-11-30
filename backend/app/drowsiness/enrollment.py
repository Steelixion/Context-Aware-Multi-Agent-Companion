"""Driver enrollment: the driver stands in front of the camera, we capture frames, measure their
neutral values and store them (transformed to the in-car view) as their baseline.

Mirrors run_live_3s.py's calibration where it applies: the baseline is the median of the first
`frames` (45) usable face frames, EAR is clipped to [0.18, 0.42], and the pose baseline is the
median of the shoulder frames seen meanwhile (fallback [0, 0, 0.55] if there were too few).
Differences, on purpose: frames must face the camera and have the face fully in view, blinks are
skipped, and the result goes through the viewpoint transform (viewpoint.py). If the face part
cannot be collected before the timeout, the face fallback is used and the result says so.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import RawFrame
from .readiness import face_inside, torso
from .viewpoint import mean_rotation, mount_rotation, transform_face, transform_pose
from .window import Baseline

BLINK_RATIO = 0.75        # a frame whose EAR is below this share of the running median is a blink


@dataclass
class EnrollmentProgress:
    collected: int
    target: int
    pose_frames: int
    hint: str
    done: bool = False

    @property
    def progress(self) -> float:
        return min(1.0, self.collected / max(1, self.target))


@dataclass
class _Sample:
    face: np.ndarray
    pts: np.ndarray
    rot: np.ndarray
    pose: np.ndarray | None
    width: int
    height: int


@dataclass
class Enrollment:
    cfg: dict                       # the [calibration] section
    started: float
    samples: list = field(default_factory=list)
    pose_frames: int = 0
    last_hint: str = "Stand in front of the camera and look at it"

    @property
    def target(self) -> int:
        return int(self.cfg["frames"])

    def add(self, raw: RawFrame, t: float) -> EnrollmentProgress:
        c = self.cfg
        hint = self._accept(raw)
        self.last_hint = hint
        return EnrollmentProgress(len(self.samples), self.target, self.pose_frames, hint, self.finished(t))

    def _accept(self, raw: RawFrame) -> str:
        c = self.cfg
        if raw.face is None or raw.face_pts is None or raw.face_rotation is None:
            return "Stand in front of the camera so it can see your face"
        if not face_inside(raw, 0.01):
            return "Move so your whole face is in the picture"
        turn, nod = float(raw.face[2]), float(raw.face[4])      # TCN names: pitch = turn, roll = nod
        if abs(turn) > c["max_frontal_turn_deg"]:
            return "Turn your head to face the camera"
        if abs(nod) > c["max_frontal_nod_deg"]:
            return "Hold your head level and look at the camera"
        if len(self.samples) >= 5:
            med = float(np.median([s.face[0] for s in self.samples]))
            if raw.face[0] < BLINK_RATIO * med:
                return "Keep your eyes open and look at the camera"
        pose = raw.pose_pts if torso(raw) is not None else None
        if len(self.samples) < self.target:
            self.samples.append(_Sample(raw.face.copy(), raw.face_pts.copy(), raw.face_rotation.copy(),
                                        None if pose is None else pose.copy(), raw.width, raw.height))
            self.pose_frames += pose is not None
        if pose is None:
            return "Step back a little so your shoulders are in view"
        return "Hold still"

    def finished(self, t: float) -> bool:
        return len(self.samples) >= self.target or t - self.started >= self.cfg["timeout_s"]

    def result(self) -> Baseline:
        """The baseline in the in-car view. Missing parts use the configured fallbacks."""
        c = self.cfg
        lo, hi = c["ear_clip"]
        fb = Baseline.fallback(c)
        vp = c.get("viewpoint", {})
        transform = bool(vp.get("enabled", True))
        info: dict = dict(frames=len(self.samples), pose_frames=self.pose_frames, viewpoint=transform)
        source = {}
        if len(self.samples) >= self.target:
            raw = np.median(np.stack([s.face for s in self.samples]), axis=0)
            info["frontal_face"] = [round(float(v), 4) for v in raw]
            if transform:
                r_mean = mean_rotation([s.rot for s in self.samples])
                delta = mount_rotation(vp["mount_euler_deg"]) @ r_mean.T
                feats = [transform_face(s.pts, s.rot, delta, s.width, s.height) for s in self.samples]
                face = np.median(np.stack(feats), axis=0).astype(np.float32)
            else:
                face = raw.astype(np.float32)
            face[0] = np.clip(face[0], lo, hi)
            source["face"] = "enrolled"
        else:
            face = fb.face
            source["face"] = "fallback"
        poses = [s for s in self.samples if s.pose is not None]
        if len(poses) >= c["min_pose_frames"]:
            if transform:
                delta_b = mount_rotation(vp["body_mount_euler_deg"])
                vals = [transform_pose(s.pose, delta_b, s.width, s.height) for s in poses]
            else:
                from .features import posture_features
                vals = [posture_features(s.pose) for s in poses]
            vals = [v for v in vals if v is not None]
        else:
            vals = []
        if len(vals) >= c["min_pose_frames"]:
            pose = np.median(np.stack(vals), axis=0).astype(np.float32)
            source["pose"] = "enrolled"
        else:
            pose = fb.pose
            source["pose"] = "fallback"
        return Baseline(face, pose, source, info)
