"""Per-frame TCN features, ported from FYP-Training (build_3s_dataset.py and run_live_3s.py).

The driver_3s_tcn model was trained on exactly these numbers, so this module mirrors the training
code operation for operation. Do not "improve" a formula here without retraining the model.

Inputs are MediaPipe *normalized* landmarks: x and y are fractions of the frame width and height
(so EAR, MAR and the posture values depend on the frame's aspect ratio, as they did in training:
the NTHU-DDD videos are 640x480), z is MediaPipe's relative depth.

Angle names follow the training code. `matrix_to_euler` decomposes the Face Landmarker's
rotation as R = Rz(yaw) * Ry(pitch) * Rx(roll) in MediaPipe's camera frame, which means the value
the model calls "pitch" is the rotation about the vertical axis (turning the head left/right),
"yaw" is the in-plane tilt, and "roll" is nodding. The names are kept because they are the
model's feature names (meta["features"]); see tests/test_drowsiness_features.py for the check.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Face Landmarker indices used by the training code (478-point mesh incl. iris).
R_EYE = (33, 160, 158, 133, 153, 144)
L_EYE = (362, 385, 387, 263, 373, 380)
MOUTH = (78, 308, 13, 14, 82, 87, 312, 317)
R_IRIS = (468, 469, 470, 471, 472)
L_IRIS = (473, 474, 475, 476, 477)
# Pose Landmarker indices
NOSE, SHOULDER_L, SHOULDER_R = 0, 11, 12
POSE_MIN_VISIBILITY = 0.4          # compute_posture(): nose and both shoulders must be this visible

FACE_FEATURES = ("ear", "mar", "pitch", "yaw", "roll", "gaze_h", "gaze_v")
POSE_FEATURES = ("tilt", "lean", "head_h")


def _dist(pts: np.ndarray, i: int, j: int) -> float:
    return float(np.linalg.norm(pts[i, :2] - pts[j, :2]))


def eye_ear(pts: np.ndarray, idx: tuple) -> float:
    p1, p2, p3, p4, p5, p6 = idx
    denom = 2.0 * _dist(pts, p1, p4)
    return (_dist(pts, p2, p6) + _dist(pts, p3, p5)) / denom if denom > 1e-6 else 0.0


def mouth_mar(pts: np.ndarray) -> float:
    q1, q2, q3, q4, q5, q6, q7, q8 = MOUTH
    denom = 3.0 * _dist(pts, q1, q2)
    return (_dist(pts, q3, q4) + _dist(pts, q5, q6) + _dist(pts, q7, q8)) / denom if denom > 1e-6 else 0.0


def iris_gaze(pts: np.ndarray, eye_idx: tuple, iris_idx: tuple, flip_x: bool = False) -> tuple[float, float] | None:
    p1, p2, p3, p4, p5, p6 = eye_idx
    w = abs(pts[p4, 0] - pts[p1, 0])
    h = abs(((pts[p2, 1] + pts[p3, 1]) - (pts[p6, 1] + pts[p5, 1])) * 0.5)
    if w < 1e-5 or h < 1e-5:
        return None
    cx, cy = pts[iris_idx[0], :2]
    gh = (cx - pts[p1, 0]) / (pts[p4, 0] - pts[p1, 0] + 1e-6) - 0.5
    top_y = 0.5 * (pts[p2, 1] + pts[p3, 1])
    bot_y = 0.5 * (pts[p6, 1] + pts[p5, 1])
    gv = (cy - top_y) / (bot_y - top_y + 1e-6) - 0.5
    if flip_x:
        gh = -gh
    return float(np.clip(gh, -0.5, 0.5)), float(np.clip(gv, -0.5, 0.5))


def nearest_rotation(mat) -> np.ndarray:
    """The rotation part of a 4x4 (or 3x3) matrix, orthonormalised exactly as matrix_to_euler does."""
    r = np.asarray(mat, dtype=np.float64)[:3, :3]
    u, _, vt = np.linalg.svd(r)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def matrix_to_euler(mat) -> tuple[float, float, float]:
    """(pitch, yaw, roll) in degrees, with the training code's names (see the module docstring)."""
    r = nearest_rotation(mat)
    sy = math.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(-r[2, 0], sy))
        yaw = math.degrees(math.atan2(r[1, 0], r[0, 0]))
        roll = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    else:
        pitch = math.degrees(math.atan2(-r[2, 0], sy))
        yaw = math.degrees(math.atan2(-r[1, 2], r[1, 1]))
        roll = 0.0
    return pitch, yaw, roll


def euler_to_matrix(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """Inverse of matrix_to_euler (degrees): R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    p, y, r = (math.radians(v) for v in (pitch, yaw, roll))
    rz = np.array([[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(r), -math.sin(r)], [0.0, math.sin(r), math.cos(r)]])
    return rz @ ry @ rx


def face_features(pts: np.ndarray, rotation) -> np.ndarray:
    """Raw face vector [ear, mar, pitch, yaw, roll, gaze_h, gaze_v] (run_live_3s.py:165-173).
    `pts` is (478, 3) normalized landmarks, `rotation` the facial transformation matrix."""
    ear = 0.5 * (eye_ear(pts, R_EYE) + eye_ear(pts, L_EYE))
    mar = mouth_mar(pts)
    pitch, yaw, roll = matrix_to_euler(rotation)
    gr = iris_gaze(pts, R_EYE, R_IRIS, flip_x=False)
    gl = iris_gaze(pts, L_EYE, L_IRIS, flip_x=True)
    gh = 0.5 * (gr[0] + gl[0]) if (gr and gl) else (gr[0] if gr else (gl[0] if gl else 0.0))
    gv = 0.5 * (gr[1] + gl[1]) if (gr and gl) else (gr[1] if gr else (gl[1] if gl else 0.0))
    return np.array([ear, mar, pitch, yaw, roll, gh, gv], dtype=np.float32)


def posture_features(pose: np.ndarray) -> np.ndarray | None:
    """Raw pose vector [tilt, lean, head_h] (compute_posture), or None if the nose or a shoulder
    is not visible enough. `pose` is (33, 4): normalized x, y, z and visibility."""
    nose, ls, rs = pose[NOSE], pose[SHOULDER_L], pose[SHOULDER_R]
    if min(nose[3], ls[3], rs[3]) < POSE_MIN_VISIBILITY:
        return None
    dx, dy = rs[0] - ls[0], rs[1] - ls[1]
    w = math.hypot(dx, dy)
    if w < 1e-4:
        return None
    tilt = math.degrees(math.atan2(dy, dx))
    lean = (nose[0] - 0.5 * (ls[0] + rs[0])) / w
    head_h = (0.5 * (ls[1] + rs[1]) - nose[1]) / w
    return np.array([tilt, lean, head_h], dtype=np.float32)


@dataclass
class RawFrame:
    """One 15 Hz frame of raw (not yet baseline-relative) measurements.

    face: [ear, mar, pitch, yaw, roll, gaze_h, gaze_v] or None (no face / no transformation matrix)
    pose: [tilt, lean, head_h] or None
    The landmark arrays are kept for enrollment (viewpoint transform) and the driver-position
    check; they are None when not available (e.g. a synthetic test frame)."""
    face: np.ndarray | None = None
    pose: np.ndarray | None = None
    face_pts: np.ndarray | None = None        # (478, 3) normalized
    face_rotation: np.ndarray | None = None   # 3x3, MediaPipe camera frame
    pose_pts: np.ndarray | None = None        # (33, 4) normalized + visibility
    width: int = 640
    height: int = 480


def raw_frame(face_pts: np.ndarray | None, face_matrix, pose_pts: np.ndarray | None,
              width: int = 640, height: int = 480) -> RawFrame:
    """Landmarks -> RawFrame. Face features need both the landmarks and the transformation matrix
    (run_live_3s.py:164); posture needs the nose and both shoulders visible."""
    f = RawFrame(width=width, height=height, pose_pts=pose_pts)
    if face_pts is not None and face_matrix is not None:
        f.face_pts = np.asarray(face_pts, dtype=np.float32)
        f.face_rotation = nearest_rotation(face_matrix)
        f.face = face_features(f.face_pts, face_matrix)
    if pose_pts is not None:
        f.pose = posture_features(np.asarray(pose_pts, dtype=np.float32))
    return f
