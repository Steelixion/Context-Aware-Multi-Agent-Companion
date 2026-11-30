"""Real MediaPipe Face/Pose Landmarker (training settings) + the TCN feature code, on MediaPipe's own
sample photos. The angle names are the TCN's: "pitch" = left/right turn, "yaw" = in-plane tilt,
"roll" = nod (see app/drowsiness/features.py).

Assets: python scripts/download_models.py --test-assets
"""
import base64

import cv2
import numpy as np
import pytest

from app import settings
from app.drowsiness.features import L_EYE, R_EYE, R_IRIS, L_IRIS, raw_frame
from app.drowsiness.landmarks import LandmarkRunner
from app.vision.worker import CameraSource

from .conftest import ASSETS, CFG, needs_vision, vision_cfg

pytestmark = needs_vision
SETTINGS = settings.load()
PITCH, YAW, ROLL = 2, 3, 4        # indices in the raw face vector


def img(name: str) -> np.ndarray:
    return cv2.imread(str(ASSETS / name))


def features(bgr):
    """One photo -> (landmarks, RawFrame), with a fresh VIDEO-mode runner (no tracking carry-over)."""
    r = LandmarkRunner(CFG.face_model, CFG.pose_model, SETTINGS["vision"])
    try:
        h, w = bgr.shape[:2]
        lm = r.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 0)
        return lm, raw_frame(lm.face_pts, lm.face_matrix, lm.pose_pts, w, h)
    finally:
        r.close()


def rotate(bgr, degrees_ccw):
    h, w = bgr.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees_ccw, 1.0)
    return cv2.warpAffine(bgr, m, (w, h), borderValue=(255, 255, 255))


def shoulder_line(f):
    """The training tilt (~±180 for a frontal driver) folded to the line's angle from horizontal."""
    return ((float(f.pose[0]) + 90.0) % 180.0) - 90.0


# --------------------------------------------------------------------------- face
@pytest.mark.parametrize("name", ["portrait.jpg", "business-person.png"])
def test_frontal_faces(name):
    lm, f = features(img(name))
    assert lm.face_pts.shape == (478, 3) and lm.face_matrix.shape == (4, 4)
    r = f.face_rotation
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-6)
    assert 0.15 < f.face[0] < 0.45                                   # open eyes
    assert abs(f.face[PITCH]) < 10 and abs(f.face[YAW]) < 10        # facing the camera, head level


def test_mouth_closed_vs_smiling():
    _, closed = features(img("business-person.png"))
    _, smile = features(img("portrait.jpg"))
    assert closed.face[1] < smile.face[1] < 0.45                     # teeth showing, nowhere near a yawn


def test_iris_points_sit_between_the_eye_corners():
    lm, _ = features(img("business-person.png"))
    for eye, iris in ((R_EYE, R_IRIS), (L_EYE, L_IRIS)):
        lo, hi = sorted((lm.face_pts[eye[0], 0], lm.face_pts[eye[3], 0]))
        assert lo < lm.face_pts[iris[0], 0] < hi


def test_looking_at_the_camera_is_gaze_near_centre():
    _, f = features(img("business-person.png"))
    assert abs(f.face[5]) < 0.15 and abs(f.face[6]) < 0.15


# --------------------------------------------------------------------------- head angles
def test_mirroring_flips_turn_and_tilt_but_not_nod():
    im = img("business-person.png")
    _, a = features(im)
    _, b = features(cv2.flip(im, 1))
    assert b.face[PITCH] == pytest.approx(-a.face[PITCH], abs=1.5)
    assert b.face[YAW] == pytest.approx(-a.face[YAW], abs=1.5)
    assert b.face[ROLL] == pytest.approx(a.face[ROLL], abs=1.5)


@pytest.mark.parametrize("ccw", [-30, -15, 15, 30])
def test_in_plane_rotation_shows_up_in_the_tcn_yaw_only(ccw):
    """This is the check behind the angle names: rotating the image in its plane moves the
    training code's "yaw", not its "pitch" or "roll"."""
    im = img("business-person.png")
    _, a = features(im)
    _, b = features(rotate(im, ccw))
    assert b.face[YAW] - a.face[YAW] == pytest.approx(ccw, abs=3)
    assert b.face[PITCH] == pytest.approx(a.face[PITCH], abs=2.5) and b.face[ROLL] == pytest.approx(a.face[ROLL], abs=2.5)


def test_angles_do_not_change_with_scale_or_position_in_frame():
    im = img("business-person.png")
    _, a = features(im)
    _, small = features(cv2.resize(im, None, fx=0.4, fy=0.4))
    _, high = features(cv2.copyMakeBorder(im, 0, 900, 0, 0, cv2.BORDER_CONSTANT, value=(255,) * 3))
    for other in (small, high):
        assert other.face[2:5] == pytest.approx(a.face[2:5], abs=3)
    assert small.face[0] == pytest.approx(a.face[0], abs=0.03)      # same aspect ratio: same EAR


# --------------------------------------------------------------------------- body
@pytest.mark.parametrize("name", ["portrait.jpg", "business-person.png"])
def test_upright_posture(name):
    _, f = features(img(name))
    assert f.pose is not None
    assert abs(f.pose[0]) > 170                                      # the training tilt quirk: ~±180
    assert abs(shoulder_line(f)) < 10 and abs(f.pose[1]) < 0.15 and 0.3 < f.pose[2] < 0.9   # normalized coords: aspect-dependent


def test_profile_view_has_no_face_but_has_posture():
    _, f = features(img("pose.jpg"))                                 # side-on yoga pose
    assert f.face is None and f.pose is not None


def test_body_rotation_shows_up_in_the_shoulder_line():
    im = img("business-person.png")
    _, a = features(im)
    _, b = features(rotate(im, 15))
    assert abs(shoulder_line(b) - shoulder_line(a)) == pytest.approx(15, abs=4)


def test_video_mode_needs_increasing_timestamps():
    r = LandmarkRunner(CFG.face_model, CFG.pose_model, SETTINGS["vision"])
    rgb = cv2.cvtColor(cv2.resize(img("business-person.png"), None, fx=0.5, fy=0.5), cv2.COLOR_BGR2RGB)
    try:
        out = [r.process(rgb, ts) for ts in (0, 0, 10, 5, 66, 133)]   # repeats / going backwards
        assert all(x.face_pts is not None and x.pose_pts is not None for x in out)
        assert r._last_ts >= 133
    finally:
        r.close()


# --------------------------------------------------------------------------- the vision process's source
@pytest.fixture
def clip(tmp_path):
    """3 s, 15 fps video of the photo (a 4:3 head-and-shoulders view) slowly rolling (+-10 deg)."""
    im = cv2.resize(img("business-person.png"), (640, 906))[:480]
    path = str(tmp_path / "drive.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15, (640, 480))
    for i in range(45):
        out.write(rotate(im, 10 * np.sin(i / 45 * 2 * np.pi)))
    out.release()
    return path


def test_camera_source_on_a_video_file(clip):
    """The vision process's camera source: TCN raw features from MediaPipe at 15 Hz."""
    src = CameraSource(vision_cfg(video_file=clip), SETTINGS)
    try:
        frames = [src.read() for _ in range(60)]        # more frames than the clip: it loops
        feats = [f for f, frame in frames if frame is not None]
        assert len(feats) == 60 and all(f.face is not None and f.pose is not None for f in feats)
        assert src.reader.stride == 1                    # a 15 fps file is read frame by frame
        tilt = [f.face[YAW] for f in feats[:45]]         # the TCN's "yaw" is the in-plane head tilt
        assert max(tilt) - min(tilt) == pytest.approx(20, abs=4)     # follows the +-10 deg roll
        jpg = base64.b64decode(src.preview(frames[0][1]))
        assert jpg[:2] == b"\xff\xd8" and len(jpg) > 1000            # a JPEG
    finally:
        src.close()


def test_camera_source_reports_unreadable_video(tmp_path):
    src = CameraSource(vision_cfg(video_file=str(tmp_path / "missing.avi")), SETTINGS)
    try:
        f, frame = src.read()
        assert frame is None and f.face is None and "could not be opened" in src.note
    finally:
        src.close()
