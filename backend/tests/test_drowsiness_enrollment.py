"""Enrollment (standing, facing the camera) and the viewpoint transform to the in-car view."""
import copy

import numpy as np
import pytest

from app import settings
from app.drowsiness.enrollment import Enrollment
from app.drowsiness.features import RawFrame, euler_to_matrix, face_features, matrix_to_euler, posture_features
from app.drowsiness.viewpoint import mean_rotation, mount_rotation, rotate_face, rotate_pose, transform_face, \
    transform_pose
from app.drowsiness.window import Baseline

from tests.test_drowsiness_features import random_face

CFG = settings.load()
W, H = 640, 480


def calib(**over):
    c = copy.deepcopy(CFG["calibration"])
    c.update(over)
    return c


def test_transform_to_the_enrollment_pose_changes_nothing():
    rng = np.random.default_rng(0)
    pts = random_face(rng)
    rot = euler_to_matrix(3.0, -2.0, 4.0)
    out = transform_face(pts, rot, np.eye(3), W, H)
    np.testing.assert_allclose(out, face_features(pts, rot), atol=1e-5)


def test_transform_composes_rotations_correctly():
    """Seen at pose A and moved to pose B == seen at pose B directly (orthographic geometry)."""
    rng = np.random.default_rng(1)
    for _ in range(25):
        canon = random_face(rng)
        a = euler_to_matrix(*rng.uniform(-12, 12, 3))           # enrollment pose (roughly frontal)
        b = euler_to_matrix(*rng.uniform(-30, 30, 3))           # in-car pose
        seen_a = rotate_face(canon, a, W, H)
        direct_b = face_features(rotate_face(canon, b, W, H), b)
        moved = transform_face(seen_a, a, b @ a.T, W, H)
        np.testing.assert_allclose(moved, direct_b, atol=2e-4)


def test_head_angles_become_the_mount_angles():
    rng = np.random.default_rng(2)
    pts = random_face(rng)
    rots = [euler_to_matrix(*rng.uniform(-5, 5, 3)) for _ in range(20)]
    mount = mount_rotation([-15.0, 10.0, 5.0])
    delta = mount @ mean_rotation(rots).T
    angles = np.median([transform_face(pts, r, delta, W, H)[2:5] for r in rots], axis=0)
    np.testing.assert_allclose(angles, [-15.0, 10.0, 5.0], atol=1.0)


def test_turning_the_head_narrows_the_projected_eyes():
    """A side view foreshortens eye width, so EAR (height / width) rises: the transform must show that."""
    pts = random_face(np.random.default_rng(3))
    pts[:, 2] = 0.0                                          # flat face: pure foreshortening
    ear0 = face_features(pts, np.eye(3))[0]
    ear30 = transform_face(pts, np.eye(3), euler_to_matrix(30.0, 0.0, 0.0), W, H)[0]
    assert ear30 == pytest.approx(ear0 / np.cos(np.radians(30)), rel=0.02)


def test_pose_transform_identity_and_turn():
    pose = np.zeros((33, 4), np.float32)
    pose[:, 3] = 0.9
    pose[11, :3], pose[12, :3], pose[0, :3] = (0.65, 0.8, 0.0), (0.35, 0.8, 0.0), (0.5, 0.45, -0.1)
    np.testing.assert_allclose(transform_pose(pose, np.eye(3), W, H), posture_features(pose), atol=1e-5)
    turned = transform_pose(pose, euler_to_matrix(-20.0, 0.0, 0.0), W, H)
    assert abs(turned[1]) > 0.05                              # nose (ahead of the shoulders) shifts sideways: lean
    assert np.allclose(rotate_pose(pose, np.eye(3), W, H), pose, atol=1e-6)


# ---------------------------------------------------------------- enrollment
_FACE = random_face(np.random.default_rng(99))
_FACE[:, 0] = 0.4 + 0.2 * (_FACE[:, 0] - _FACE[:, 0].min()) / np.ptp(_FACE[:, 0])
_FACE[:, 1] = 0.25 + 0.3 * (_FACE[:, 1] - _FACE[:, 1].min()) / np.ptp(_FACE[:, 1])


def frontal_frame(rng, turn=0.0, nod=0.0, ear_scale=1.0, shoulders=True):
    """One driver's face (fixed geometry) with landmark jitter, standing square to the camera."""
    pts = _FACE + rng.normal(0, 0.0005, _FACE.shape).astype(np.float32)
    if ear_scale != 1.0:                                     # close the eyes: squash lids toward the corners
        for eye in ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380)):
            cy = pts[eye[0], 1]
            for i in eye[1:3] + eye[4:6]:
                pts[i, 1] = cy + (pts[i, 1] - cy) * ear_scale
    rot = euler_to_matrix(turn, 0.0, nod)
    pose = None
    if shoulders:
        pose = np.zeros((33, 4), np.float32)
        pose[:, 3] = 0.9
        pose[11, :3], pose[12, :3], pose[0, :3] = (0.7, 0.85, 0.0), (0.3, 0.85, 0.0), (0.5, 0.45, -0.1)
    return RawFrame(face=face_features(pts, rot), pose=posture_features(pose) if pose is not None else None,
                    face_pts=pts, face_rotation=rot, pose_pts=pose)


def test_enrollment_collects_frontal_frames_and_transforms_them():
    rng = np.random.default_rng(4)
    e = Enrollment(calib(), 0.0)
    for i in range(45):
        p = e.add(frontal_frame(rng), i / 15)
    assert p.done and p.collected == 45 and p.pose_frames == 45
    b = e.result()
    assert b.source == {"face": "enrolled", "pose": "enrolled"} and b.info["viewpoint"] is True
    mount = CFG["calibration"]["viewpoint"]["mount_euler_deg"]
    np.testing.assert_allclose(b.face[2:5], mount, atol=1.0)            # head angles = in-car view
    lo, hi = CFG["calibration"]["ear_clip"]
    assert lo <= b.face[0] <= hi
    assert Baseline.from_dict(b.to_dict()).face.tolist() == pytest.approx(b.face.tolist())


def test_enrollment_rejects_turned_heads_and_blinks_with_a_hint():
    rng = np.random.default_rng(5)
    e = Enrollment(calib(), 0.0)
    assert "face the camera" in e.add(frontal_frame(rng, turn=30.0), 0.0).hint
    assert "level" in e.add(frontal_frame(rng, nod=30.0), 0.1).hint
    for i in range(6):
        e.add(frontal_frame(rng), 0.2 + i / 15)
    n = len(e.samples)
    assert "eyes open" in e.add(frontal_frame(rng, ear_scale=0.2), 1.0).hint
    assert len(e.samples) == n


def test_enrollment_without_shoulders_uses_the_pose_fallback():
    rng = np.random.default_rng(6)
    e = Enrollment(calib(), 0.0)
    for i in range(45):
        p = e.add(frontal_frame(rng, shoulders=False), i / 15)
    assert "shoulders" in p.hint
    b = e.result()
    assert b.source == {"face": "enrolled", "pose": "fallback"}
    np.testing.assert_allclose(b.pose, CFG["calibration"]["pose_fallback"])


def test_enrollment_timeout_without_a_face_uses_the_face_fallback():
    e = Enrollment(calib(), 0.0)
    p = e.add(RawFrame(), CFG["calibration"]["timeout_s"] + 0.1)
    assert p.done and "see your face" in p.hint
    b = e.result()
    assert b.source == {"face": "fallback", "pose": "fallback"}
    np.testing.assert_allclose(b.face, CFG["calibration"]["face_fallback"])


def test_without_the_transform_the_baseline_is_the_plain_median_like_run_live():
    rng = np.random.default_rng(7)
    c = calib()
    c["viewpoint"] = dict(c["viewpoint"], enabled=False)
    e = Enrollment(c, 0.0)
    frames = [frontal_frame(rng) for _ in range(45)]
    for i, f in enumerate(frames):
        e.add(f, i / 15)
    med = np.median(np.stack([f.face for f in frames]), axis=0)
    med[0] = np.clip(med[0], *c["ear_clip"])
    np.testing.assert_allclose(e.result().face, med, atol=1e-6)


def test_stored_baseline_round_trip_and_rejects_garbage():
    b = Baseline.fallback(CFG["calibration"])
    assert Baseline.from_dict(b.to_dict()) is not None
    assert Baseline.from_dict({"kind": "tcn_baseline_v1", "face": [1, 2], "pose": [0, 0, 0]}) is None
    assert Baseline.from_dict({"base": {"ear": 0.3}}) is None          # an old-style profile
    assert Baseline.from_dict(None) is None
