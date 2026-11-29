"""driver_3s_tcn: meta, normalization, inference, softmax and thresholds.

Everything model-specific comes from the meta file shipped with the model. Normalization follows
train_3s_tcn.py:71-78: masks (face idx 7, pose idx 11) are stored 0/1 with mean 0 / std 1 and
zero the features they cover after normalization.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FACE_MASK, POSE_MASK = 7, 11
EXPECTED_FEATURES = ("ear_norm", "mar_rel", "pitch", "yaw", "roll", "gaze_h", "gaze_v", "face_mask",
                     "tilt", "lean", "head_h", "pose_mask")
NO_DATA = -1          # "no reliable data": the window was not run through the model


@dataclass(frozen=True)
class TcnMeta:
    features: tuple
    classes: tuple
    norm_mean: np.ndarray
    norm_std: np.ndarray
    thresholds: dict
    window_frames: int
    fps: float

    @classmethod
    def load(cls, path: str | Path) -> "TcnMeta":
        m = json.loads(Path(path).read_text(encoding="utf-8"))
        meta = cls(features=tuple(m["features"]), classes=tuple(m["classes"]),
                   norm_mean=np.asarray(m["norm_mean"], np.float32),
                   norm_std=np.asarray(m["norm_std"], np.float32),
                   thresholds=dict(m["thresholds"]), window_frames=int(m["window_frames"]),
                   fps=float(m["fps"]))
        meta.validate()
        return meta

    def validate(self) -> None:
        """The pipeline assembles features in a fixed order; refuse a model that expects another."""
        if self.features != EXPECTED_FEATURES:
            raise ValueError(f"model feature order {self.features} != pipeline order {EXPECTED_FEATURES}")
        n = len(self.features)
        if self.norm_mean.shape != (n,) or self.norm_std.shape != (n,):
            raise ValueError("norm_mean / norm_std must have one value per feature")
        if np.any(self.norm_std <= 0):
            raise ValueError("norm_std must be positive")
        for i in (FACE_MASK, POSE_MASK):    # masks must pass through unchanged (train_3s_tcn.py:63-69)
            if self.norm_mean[i] != 0.0 or self.norm_std[i] != 1.0:
                raise ValueError(f"mask feature {self.features[i]} must have mean 0 and std 1")
        for c in ("yawn", "severe_drowsy"):
            if c not in self.classes or c not in self.thresholds:
                raise ValueError(f"class '{c}' missing from classes/thresholds")
        if "alert" not in self.classes:
            raise ValueError("class 'alert' missing")

    def index(self, name: str) -> int:
        return self.classes.index(name)


def normalize(seq: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """(…, T, 12) raw window -> model input (train_3s_tcn.py:71-78)."""
    seq = np.asarray(seq, np.float32)
    x = (seq - mean) / std
    x[..., 0:7] *= seq[..., FACE_MASK:FACE_MASK + 1]     # zero missing face features
    x[..., 8:11] *= seq[..., POSE_MASK:POSE_MASK + 1]    # zero missing pose features
    return x.astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, np.float64)
    e = np.exp(z - np.max(z))
    return (e / e.sum()).astype(np.float32)


def classify(probs: np.ndarray, meta: TcnMeta) -> int:
    """Thresholded class index (argmax is only valid without thresholds): yawn if p_yawn >= t_yawn,
    severe_drowsy if p_drowsy >= t_drowsy, which overrides yawn; otherwise alert."""
    pred = meta.index("alert")
    if probs[meta.index("yawn")] >= meta.thresholds["yawn"]:
        pred = meta.index("yawn")
    if probs[meta.index("severe_drowsy")] >= meta.thresholds["severe_drowsy"]:
        pred = meta.index("severe_drowsy")
    return pred


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TcnModel:
    def __init__(self, model_path: str | Path, meta_path: str | Path, sha256: str | None = None,
                 intra_op_threads: int = 1, inter_op_threads: int = 1):
        import onnxruntime as ort
        p = Path(model_path)
        if not p.is_file():
            raise FileNotFoundError(f"TCN model not found: '{p}' (see models/README or COMMANDS.md)")
        if sha256 and file_sha256(p) != sha256:
            raise ValueError(f"TCN model checksum mismatch: {p}")
        self.meta = TcnMeta.load(meta_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_op_threads))   # never ORT's "all cores" default
        opts.inter_op_num_threads = max(1, int(inter_op_threads))
        self.sess = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        if inp.name != "seq" or self.sess.get_outputs()[0].name != "logits":
            raise ValueError("TCN must have input 'seq' and output 'logits'")
        t, n = inp.shape[1], inp.shape[2]
        if (isinstance(t, int) and t != self.meta.window_frames) or (isinstance(n, int) and n != len(self.meta.features)):
            raise ValueError(f"TCN input {inp.shape} does not match meta ({self.meta.window_frames}, {len(self.meta.features)})")

    def probs(self, seq: np.ndarray) -> np.ndarray:
        """Raw (T, 12) window -> class probabilities, in meta['classes'] order."""
        x = normalize(seq, self.meta.norm_mean, self.meta.norm_std)[None]
        logits = self.sess.run(["logits"], {"seq": x})[0][0]
        return softmax(logits)
