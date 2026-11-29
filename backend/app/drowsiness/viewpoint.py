"""Viewpoint transform for enrollment baselines.

Enrollment photographs the driver standing square to the camera; in the car the camera sees the
seated driver from the side (the NTHU-DDD setup the TCN was trained on). The raw features are not
viewpoint-invariant: EAR, MAR and gaze are 2-D ratios of projected landmarks, and the head angles
and posture values are measured relative to the camera. So the enrollment measurements are moved
into the in-car view before they become the baseline:

  1. Take the driver's own 3-D face landmarks (MediaPipe x, y in frame fractions, z relative depth
     on the x scale) into an isotropic pixel space.
  2. Rotate them so the head has the in-car orientation instead of the enrollment orientation:
     dR = R_mount @ R_enroll^T (R_enroll = mean enrollment head rotation from the Face Landmarker's
     transformation matrices, R_mount = how the in-car camera sees a driver looking at the road).
  3. Project them back orthographically and recompute EAR, MAR and gaze with the training code's
     own formulas (features.py). Head angles come from dR @ R_frame, i.e. ~R_mount.
  4. Shoulders: the same idea with the pose landmarks and the body's mount rotation, then the
     training posture formula.

Rotation and orthographic projection leave the ratios' translation and scale out, so the rotation
centre and the driver's distance from the camera do not matter. What this does not model:
perspective (weak-perspective approximation) and seated-vs-standing posture differences (seat
recline); both are reported by the golden-dataset check and the paired-recording check.
"""
from __future__ import annotations

import numpy as np

from .features import NOSE, POSE_MIN_VISIBILITY, SHOULDER_L, SHOULDER_R, euler_to_matrix, face_features, \
    posture_features

GL_TO_CV = np.diag([1.0, -1.0, -1.0])    # MediaPipe matrix frame (y up, z to viewer) <-> landmark frame (y down)


def mean_rotation(rotations) -> np.ndarray:
    """Chordal L2 mean of rotation matrices (projection of their sum onto SO(3))."""
    s = np.sum(np.asarray(rotations, np.float64), axis=0)
    u, _, vt = np.linalg.svd(s)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def mount_rotation(euler_deg) -> np.ndarray:
    """Mount angles in the TCN's convention [pitch (turn), yaw (in-plane), roll (nod)] -> rotation."""
    p, y, r = (float(v) for v in euler_deg)
    return euler_to_matrix(p, y, r)


def _rotate_points(pts_px: np.ndarray, delta_gl: np.ndarray, center: np.ndarray) -> np.ndarray:
    d_cv = GL_TO_CV @ delta_gl @ GL_TO_CV
    return (pts_px - center) @ d_cv.T + center


def to_px(pts: np.ndarray, width: int, height: int) -> np.ndarray:
    p = np.asarray(pts[:, :3], np.float64).copy()
    p[:, 0] *= width
    p[:, 1] *= height
    p[:, 2] *= width
    return p


def from_px(p: np.ndarray, width: int, height: int, like: np.ndarray) -> np.ndarray:
    out = np.array(like, dtype=np.float32, copy=True)
    out[:, 0] = p[:, 0] / width
    out[:, 1] = p[:, 1] / height
    out[:, 2] = p[:, 2] / width
    return out


def rotate_face(pts: np.ndarray, delta_gl: np.ndarray, width: int, height: int) -> np.ndarray:
    """Normalized (478, 3) landmarks seen after rotating the head by delta_gl."""
    px = to_px(pts, width, height)
    return from_px(_rotate_points(px, delta_gl, px.mean(axis=0)), width, height, pts)


def transform_face(pts: np.ndarray, rotation_gl: np.ndarray, delta_gl: np.ndarray,
                   width: int, height: int) -> np.ndarray:
    """Raw face features [ear, mar, pitch, yaw, roll, gaze_h, gaze_v] in the target view."""
    return face_features(rotate_face(pts, delta_gl, width, height), delta_gl @ rotation_gl)


def rotate_pose(pose: np.ndarray, delta_gl: np.ndarray, width: int, height: int) -> np.ndarray:
    """(33, 4) pose landmarks after rotating the body by delta_gl about the shoulder midpoint."""
    px = to_px(pose, width, height)
    center = 0.5 * (px[SHOULDER_L] + px[SHOULDER_R])
    out = from_px(_rotate_points(px, delta_gl, center), width, height, pose[:, :3])
    return np.concatenate([out, pose[:, 3:4]], axis=1).astype(np.float32)


def transform_pose(pose: np.ndarray, delta_gl: np.ndarray, width: int, height: int) -> np.ndarray | None:
    """Raw posture [tilt, lean, head_h] in the target view, or None if not measurable."""
    if min(pose[NOSE, 3], pose[SHOULDER_L, 3], pose[SHOULDER_R, 3]) < POSE_MIN_VISIBILITY:
        return None
    return posture_features(rotate_pose(pose, delta_gl, width, height))
