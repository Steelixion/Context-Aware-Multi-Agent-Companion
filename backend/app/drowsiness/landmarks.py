"""MediaPipe Face + Pose Landmarker configured like the TCN's training code (run_live_3s.py:104-120):
VIDEO running mode, one face / one pose, the training confidences, the facial transformation
matrix on, and both models run on every frame (the TCN expects pose at 15 Hz).

Returns normalized landmarks (x, y as fractions of the frame), which is what the training
features were computed from.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


@dataclass
class Landmarks:
    face_pts: np.ndarray | None       # (478, 3) normalized x, y, z
    face_matrix: np.ndarray | None    # 4x4 facial transformation matrix
    pose_pts: np.ndarray | None       # (33, 4) normalized x, y, z, visibility


class LandmarkRunner:
    def __init__(self, face_model: str, pose_model: str, vision_cfg: dict):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        for p, what in ((face_model, "Face Landmarker"), (pose_model, "Pose Landmarker")):
            if not p or not Path(p).is_file():
                raise FileNotFoundError(f"{what} model not found: '{p}' (run: python scripts/download_models.py)")
        self.mp = mp
        c = vision_cfg
        self.face = mp_vision.FaceLandmarker.create_from_options(mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(face_model)),
            running_mode=mp_vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=c["face_min_detection_confidence"],
            min_face_presence_confidence=c["face_min_presence_confidence"],
            min_tracking_confidence=c["face_min_tracking_confidence"],
            output_facial_transformation_matrixes=True))
        self.pose = mp_vision.PoseLandmarker.create_from_options(mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(pose_model)),
            running_mode=mp_vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=c["pose_min_detection_confidence"],
            min_pose_presence_confidence=c["pose_min_presence_confidence"],
            min_tracking_confidence=c["pose_min_tracking_confidence"]))
        self._last_ts = -1

    def process(self, rgb: np.ndarray, ts_ms: int) -> Landmarks:
        """RGB uint8 frame -> landmarks. VIDEO mode needs strictly increasing timestamps."""
        ts = max(int(ts_ms), self._last_ts + 1)
        self._last_ts = ts
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        fr = self.face.detect_for_video(img, ts)
        pr = self.pose.detect_for_video(img, ts)
        face_pts = face_matrix = pose_pts = None
        if fr.face_landmarks and fr.facial_transformation_matrixes:
            face_pts = np.array([[p.x, p.y, p.z] for p in fr.face_landmarks[0]], dtype=np.float32)
            face_matrix = np.asarray(fr.facial_transformation_matrixes[0], dtype=np.float64)
        if pr.pose_landmarks:
            pose_pts = np.array([[p.x, p.y, p.z, p.visibility if p.visibility is not None else 0.0]
                                 for p in pr.pose_landmarks[0]], dtype=np.float32)
        return Landmarks(face_pts, face_matrix, pose_pts)

    def close(self) -> None:
        self.face.close()
        self.pose.close()


def fit_frame(bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Centre-crop to the target aspect ratio, then resize: the training videos were 640x480 (4:3)
    and EAR/MAR/posture are computed on normalized coordinates, which depend on the aspect ratio."""
    import cv2
    h, w = bgr.shape[:2]
    if (w, h) == (width, height):
        return bgr
    target = width / height
    if abs(w / h - target) > 1e-3:
        if w / h > target:                       # too wide: crop the sides
            nw = int(round(h * target))
            x0 = (w - nw) // 2
            bgr = bgr[:, x0:x0 + nw]
        else:                                    # too tall: crop top and bottom
            nh = int(round(w / target))
            y0 = (h - nh) // 2
            bgr = bgr[y0:y0 + nh]
    return cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
