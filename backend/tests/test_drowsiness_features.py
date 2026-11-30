"""The ported feature code must reproduce FYP-Training exactly (the TCN was trained on it).

REF_* below are verbatim copies of build_3s_dataset.py / run_live_3s.py / train_3s_tcn.py functions
(only renamed); the tests compare the app's implementation against them on random landmarks.
"""
import math

import numpy as np
import pytest

from app.drowsiness import features as F
from app.drowsiness.tcn import normalize
from app.drowsiness.window import Baseline, FeatureAssembler

# ---------------------------------------------------------------- verbatim reference code
R_EYE = (33, 160, 158, 133, 153, 144)
L_EYE = (362, 385, 387, 263, 373, 380)
MOUTH = (78, 308, 13, 14, 82, 87, 312, 317)
R_IRIS = (468, 469, 470, 471, 472)
L_IRIS = (473, 474, 475, 476, 477)


def _dist(pts, i, j):
    return float(np.linalg.norm(pts[i, :2] - pts[j, :2]))


def REF_eye_ear(pts, idx):
    p1, p2, p3, p4, p5, p6 = idx
    denom = 2.0 * _dist(pts, p1, p4)
    return (_dist(pts, p2, p6) + _dist(pts, p3, p5)) / denom if denom > 1e-6 else 0.0


def REF_mouth_mar(pts):
    q1, q2, q3, q4, q5, q6, q7, q8 = MOUTH
    denom = 3.0 * _dist(pts, q1, q2)
    return (_dist(pts, q3, q4) + _dist(pts, q5, q6) + _dist(pts, q7, q8)) / denom if denom > 1e-6 else 0.0


def REF_iris_gaze(pts, eye_idx, iris_idx, flip_x=False):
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


def REF_matrix_to_euler(mat4):
    R = np.asarray(mat4, dtype=np.float64)[:3, :3]
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(-R[2, 0], sy))
        yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    else:
        pitch = math.degrees(math.atan2(-R[2, 0], sy))
        yaw = math.degrees(math.atan2(-R[1, 2], R[1, 1]))
        roll = 0.0
    return pitch, yaw, roll


class _P:
    def __init__(self, x, y, v):
        self.x, self.y, self.visibility = x, y, v


def REF_compute_posture(pose_lm):
    nose, ls, rs = pose_lm[0], pose_lm[11], pose_lm[12]
    if min(nose.visibility, ls.visibility, rs.visibility) < 0.4:
        return None
    dx, dy = rs.x - ls.x, rs.y - ls.y
    w = math.hypot(dx, dy)
    if w < 1e-4:
        return None
    return math.degrees(math.atan2(dy, dx)), (nose.x - 0.5 * (ls.x + rs.x)) / w, (0.5 * (ls.y + rs.y) - nose.y) / w


def REF_face_vector(pts, mat):
    ear = 0.5 * (REF_eye_ear(pts, R_EYE) + REF_eye_ear(pts, L_EYE))
    mar = REF_mouth_mar(pts)
    pitch, yaw, roll = REF_matrix_to_euler(mat)
    gr = REF_iris_gaze(pts, R_EYE, R_IRIS, flip_x=False)
    gl = REF_iris_gaze(pts, L_EYE, L_IRIS, flip_x=True)
    gh = 0.5 * (gr[0] + gl[0]) if (gr and gl) else (gr[0] if gr else (gl[0] if gl else 0.0))
    gv = 0.5 * (gr[1] + gl[1]) if (gr and gl) else (gr[1] if gr else (gl[1] if gl else 0.0))
    return np.array([ear, mar, pitch, yaw, roll, gh, gv], dtype=np.float32)


def REF_normalize_windows(X, mean, std):            # train_3s_tcn.py:71-78
    Xn = (X - mean) / std
    f_mask = X[..., 7:8]
    Xn[..., :7] *= f_mask
    if X.shape[-1] == 12:
        p_mask = X[..., 11:12]
        Xn[..., 8:11] *= p_mask
    return Xn.astype(np.float32)


def REF_sequence(f_raw, p_raw, fb, pb):              # build_3s_dataset.py:253-274
    T = len(f_raw)
    seq = np.zeros((T, 12), dtype=np.float32)
    last_f = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    last_p = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    for t in range(T):
        if f_raw[t, 7] > 0.5:
            last_f[0] = f_raw[t, 0] / fb[0]
            last_f[1:7] = f_raw[t, 1:7] - fb[1:7]
            f_mask = 1.0
        else:
            f_mask = 0.0
        seq[t, :7] = last_f
        seq[t, 7] = f_mask
        if p_raw[t, 3] > 0.5:
            last_p[:] = p_raw[t, :3] - pb
            p_mask = 1.0
        else:
            p_mask = 0.0
        seq[t, 8:11] = last_p
        seq[t, 11] = p_mask
    return seq


# ---------------------------------------------------------------- helpers
def random_face(rng):
    """Plausible 478-point face: eyes/mouth/irises at sensible places plus jitter."""
    pts = rng.uniform(0.3, 0.7, size=(478, 3)).astype(np.float32)
    for eye, iris, cx in ((R_EYE, R_IRIS, 0.42), (L_EYE, L_IRIS, 0.58)):
        w, h = rng.uniform(0.04, 0.07), rng.uniform(0.005, 0.03)
        pts[eye[0], :2] = (cx - w / 2, 0.45)
        pts[eye[3], :2] = (cx + w / 2, 0.45)
        pts[eye[1], :2] = (cx - w / 6, 0.45 - h)
        pts[eye[2], :2] = (cx + w / 6, 0.45 - h)
        pts[eye[5], :2] = (cx - w / 6, 0.45 + h)
        pts[eye[4], :2] = (cx + w / 6, 0.45 + h)
        pts[iris[0], :2] = (cx + rng.uniform(-w / 4, w / 4), 0.45 + rng.uniform(-h, h))
    return pts


def random_rotation(rng, max_deg=40):
    return F.euler_to_matrix(*rng.uniform(-max_deg, max_deg, 3))


# ---------------------------------------------------------------- tests
def test_face_features_match_training_code():
    rng = np.random.default_rng(0)
    for _ in range(300):
        pts, rot = random_face(rng), random_rotation(rng)
        mat = np.eye(4)
        mat[:3, :3] = rot * rng.uniform(0.8, 1.2)      # the real matrix also carries scale
        mat[:3, 3] = rng.uniform(-5, 5, 3)
        np.testing.assert_allclose(F.face_features(pts, mat), REF_face_vector(pts, mat), rtol=0, atol=1e-6)


def test_degenerate_eyes_and_gaze_fall_back_like_training():
    pts = np.zeros((478, 3), np.float32)               # every distance 0: EAR/MAR 0, no gaze
    np.testing.assert_allclose(F.face_features(pts, np.eye(4)), REF_face_vector(pts, np.eye(4)), atol=1e-6)


def test_posture_matches_training_code():
    rng = np.random.default_rng(1)
    for _ in range(300):
        pose = rng.uniform(0, 1, size=(33, 4)).astype(np.float32)
        pose[:, 3] = rng.uniform(0.2, 1.0, 33)
        ours = F.posture_features(pose)
        ref = REF_compute_posture([_P(*p[[0, 1, 3]]) for p in pose])
        if ref is None:
            assert ours is None
        else:
            np.testing.assert_allclose(ours, np.asarray(ref, np.float32), rtol=0, atol=1e-5)


def test_euler_round_trip():
    rng = np.random.default_rng(2)
    for _ in range(100):
        ang = rng.uniform(-60, 60, 3)
        np.testing.assert_allclose(F.matrix_to_euler(F.euler_to_matrix(*ang)), ang, atol=1e-6)


def test_assembled_sequence_matches_dataset_builder_with_dropouts():
    """Hold-last values and masks on detection loss, exactly like build_3s_dataset.py."""
    rng = np.random.default_rng(3)
    T = 200
    face = rng.normal(0, 1, (T, 7)).astype(np.float32)
    face[:, 0] = rng.uniform(0.1, 0.4, T)
    pose = rng.normal(0, 1, (T, 3)).astype(np.float32)
    f_ok, p_ok = rng.random(T) > 0.3, rng.random(T) > 0.4
    fb = np.array([0.3, 0.1, -10, 5, 1, 0.01, -0.02], np.float32)
    pb = np.array([1.0, 0.02, 0.6], np.float32)
    asm = FeatureAssembler(Baseline(fb, pb))
    ours = np.stack([asm.frame(face[t] if f_ok[t] else None, pose[t] if p_ok[t] else None) for t in range(T)])
    f_raw = np.concatenate([face, f_ok[:, None]], axis=1)
    p_raw = np.concatenate([pose, p_ok[:, None]], axis=1)
    np.testing.assert_allclose(ours, REF_sequence(f_raw, p_raw, fb, pb), rtol=0, atol=1e-6)


def test_normalization_matches_training_and_keeps_masks():
    rng = np.random.default_rng(4)
    X = rng.normal(0, 3, (45, 12)).astype(np.float32)
    X[:, 7] = rng.random(45) > 0.5
    X[:, 11] = rng.random(45) > 0.5
    mean = rng.normal(0, 1, 12).astype(np.float32)
    std = rng.uniform(0.1, 5, 12).astype(np.float32)
    mean[[7, 11]], std[[7, 11]] = 0.0, 1.0
    x = normalize(X, mean, std)
    np.testing.assert_allclose(x, REF_normalize_windows(X.copy(), mean, std), atol=1e-6)
    np.testing.assert_array_equal(x[:, 7], X[:, 7])                 # masks pass through unchanged
    np.testing.assert_array_equal(x[X[:, 7] == 0, :7], 0.0)         # missing face -> face features zeroed
    np.testing.assert_array_equal(x[X[:, 11] == 0, 8:11], 0.0)      # missing pose -> pose features zeroed


def test_raw_frame_needs_matrix_for_face_and_visible_shoulders_for_pose():
    pts = random_face(np.random.default_rng(5))
    f = F.raw_frame(pts, None, None)
    assert f.face is None and f.pose is None
    pose = np.zeros((33, 4), np.float32)
    pose[[0, 11, 12], 3] = 0.39                                      # below the 0.4 visibility limit
    assert F.raw_frame(pts, np.eye(4), pose).pose is None
    pose[[0, 11, 12], 3] = 0.9
    pose[11, :2], pose[12, :2], pose[0, :2] = (0.6, 0.8), (0.4, 0.8), (0.5, 0.5)
    f = F.raw_frame(pts, np.eye(4), pose)
    assert f.face is not None and f.pose is not None
    assert f.pose[2] == pytest.approx(0.3 / 0.2)                    # head_h in shoulder widths
