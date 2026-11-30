"""Vision process. Runs in its own OS process so LLM/STT/TTS load can never starve it.

Pipeline (15 Hz): source (camera | video file | simulator) -> MediaPipe Face + Pose (training
settings) -> raw features -> enrollment, or the drowsiness pipeline (driver-position check ->
45-frame window -> TCN -> thresholds -> 2-of-3 gate -> episodes) -> telemetry and events.

Queues: out_q telemetry (latest wins), prev_q annotated JPEG previews (latest wins), raw_q raw
JPEG previews (latest wins), ctrl_q commands in, evt_q events out.
Commands: {"type": "enroll"} (alias "calibrate"), {"type": "cancel_enroll"},
  {"type": "set_baseline", "baseline": {...} | None}, {"type": "episode", "action": "dismiss" |
  "confirm", "episode_id": ...}, {"type": "sim", "mode": ...}.
Events: {"type": "enrollment_progress", ...}, {"type": "enrollment", "ok", "baseline"},
  {"type": "drowsiness", "event": {...}} (episode_started / _escalated / _update / _confirmed /
  _ended), {"type": "vision_status", ...}.
"""
from __future__ import annotations

import base64
import queue
import random
import threading
import time
from types import MappingProxyType

import numpy as np

from ..drowsiness.enrollment import Enrollment
from ..drowsiness.features import FACE_FEATURES, NOSE, SHOULDER_L, SHOULDER_R, RawFrame, posture_features
from ..drowsiness.pipeline import DrowsinessPipeline, StepResult
from ..drowsiness.window import Baseline

SIM_MODES = ("normal", "drowsy", "yawning", "nodding", "distracted", "slouching", "no_face")
POSE_LIMBS = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24))
FRAME_FEATURES = ("ear_norm", "mar_rel", "pitch", "yaw", "roll", "gaze_h", "gaze_v", "face_mask",
                  "tilt", "lean", "head_h", "pose_mask")


def put_latest(q, item) -> None:
    """Never block the vision loop: drop the oldest item if the queue is full."""
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass


# --------------------------------------------------------------------------- sources
class SimSource:
    """Synthetic seated driver for plumbing tests and UI demos without a camera. It produces raw
    measurements and minimal landmarks so the whole pipeline runs, but it is NOT a model demo:
    the TCN sees synthetic numbers, not a face (use DC_VIDEO_FILE for a realistic demo)."""
    name = "sim"
    NEUTRAL = MappingProxyType(dict(ear=0.30, mar=0.12, pitch=-15.0, yaw=8.0, roll=2.0, gh=0.02, gv=-0.03))

    def __init__(self, seed: int | None = None, clock=time.monotonic, width: int = 640, height: int = 480):
        self.rng, self.clock = random.Random(seed), clock
        self.mode, self.t0 = "normal", clock()
        self.size = (width, height)
        self.next_blink = self.blink_until = 0.0
        self.note = ""
        self.frontal = False      # True while enrolling: the driver stands square to the camera

    def set_mode(self, mode: str) -> None:
        if mode in SIM_MODES:
            self.mode, self.t0 = mode, self.clock()

    def _pose(self, slump: float = 0.0, lean: float = 0.0) -> np.ndarray:
        p = np.zeros((33, 4), np.float32)
        p[[NOSE, SHOULDER_L, SHOULDER_R], 3] = 0.95
        g = self.rng.gauss
        p[NOSE, :2] = (0.50 + lean + g(0, 0.002), 0.42 + slump + g(0, 0.002))
        p[SHOULDER_L, :2] = (0.70 + g(0, 0.002), 0.78 + g(0, 0.002))
        p[SHOULDER_R, :2] = (0.30 + g(0, 0.002), 0.78 + g(0, 0.002))
        return p

    def read(self) -> tuple[RawFrame, None]:
        n, g = self.NEUTRAL, self.rng.gauss
        now = self.clock()
        t = now - self.t0
        W, H = self.size
        if self.mode == "no_face":
            return RawFrame(width=W, height=H), None
        ear, mar = n["ear"] + g(0, 0.006), n["mar"] + g(0, 0.006)
        pitch, yaw, roll = n["pitch"] + g(0, 0.8), n["yaw"] + g(0, 0.8), n["roll"] + g(0, 0.8)
        if self.frontal:
            pitch, yaw, roll = g(0, 1.5), g(0, 1.0), g(0, 1.5)
        gh, gv = n["gh"] + g(0, 0.01), n["gv"] + g(0, 0.01)
        slump = lean = 0.0
        if now >= self.next_blink:
            self.blink_until, self.next_blink = now + 0.15, now + self.rng.uniform(2.0, 5.0)
        if now < self.blink_until:
            ear = 0.08
        if self.mode == "drowsy":
            ear = 0.07 + g(0, 0.005) if t % 6.0 < 3.0 else min(ear, 0.20)
            roll -= 8.0
        elif self.mode == "yawning" and t % 9.0 < 4.0:
            mar, ear = 0.85 + g(0, 0.03), min(ear, 0.22)
        elif self.mode == "nodding" and t % 6.0 < 2.2:
            roll -= 25.0
            slump = 0.06
        elif self.mode == "distracted" and t % 5.0 < 3.5:
            pitch += 30.0
            gh += 0.2
        elif self.mode == "slouching":
            slump, lean = 0.10, 0.06
        pts = np.zeros((478, 3), np.float32)
        pts[:, 0] = np.linspace(0.42, 0.58, 478)
        pts[:, 1] = np.linspace(0.22, 0.46, 478)
        pose = self._pose(slump, lean)
        return RawFrame(face=np.array([ear, mar, pitch, yaw, roll, gh, gv], np.float32),
                        pose=posture_features(pose), face_pts=pts, face_rotation=np.eye(3),
                        pose_pts=pose, width=W, height=H), None

    def preview(self, frame):
        return None

    def preview_raw(self, frame):
        return None

    def preview_rgb(self, frame, annotated, size):
        return None

    def close(self) -> None:
        pass


class LatestFrameReader:
    """Webcam reader thread: always hands out the newest frame (no stale buffered frames) and
    reopens the camera if it disappears. Timestamps are the capture clock."""
    live = True

    def __init__(self, index: int, width: int = 640, height: int = 480):
        import cv2
        self.cv2, self.index, self.size = cv2, index, (width, height)
        self.frame = None
        self.error = ""
        self._lock, self._stop = threading.Lock(), threading.Event()
        threading.Thread(target=self._run, name="camera", daemon=True).start()

    def _open(self):
        cv2 = self.cv2
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if hasattr(cv2, "CAP_DSHOW") else [cv2.CAP_ANY]
        for api in backends:
            cap = cv2.VideoCapture(self.index, api)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            cap.release()
        return None

    def _run(self) -> None:
        cap = None
        while not self._stop.is_set():
            if cap is None:
                cap = self._open()
                if cap is None:
                    self.error = f"camera {self.index} could not be opened"
                    with self._lock:
                        self.frame = None
                    self._stop.wait(2.0)
                    continue
            ok, frame = cap.read()
            if not ok:
                cap.release()
                cap, self.error = None, f"camera {self.index} stopped delivering frames"
                continue
            self.error = ""
            with self._lock:
                self.frame = frame
        if cap is not None:
            cap.release()

    def read(self):
        with self._lock:
            return self.frame, None

    def close(self) -> None:
        self._stop.set()


class VideoFileReader:
    """Plays a video file at 15 Hz the way the TCN's training code read its videos: every
    round(fps / 15)-th frame, timestamp = frame_index * 1000 / fps. Loops at the end (demos)."""
    live = False

    def __init__(self, path: str, target_fps: float = 15.0):
        import cv2
        self.cv2, self.cap = cv2, cv2.VideoCapture(path)
        self.error = "" if self.cap.isOpened() else f"video file could not be opened: {path}"
        self.fps = (self.cap.get(cv2.CAP_PROP_FPS) or 30.0) if not self.error else 30.0
        self.stride = max(1, round(self.fps / target_fps))
        self.idx, self.loops = -1, 0

    def read(self):
        if self.error:
            return None, None
        frame = None
        for _ in range(self.stride):
            ok, f = self.cap.read()
            if not ok:
                self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, 0)
                self.loops += 1
                ok, f = self.cap.read()
                if not ok:
                    return None, None
                self.idx = -1
            self.idx += 1
            frame = f
        total = self.loops * 10**7 + self.idx     # strictly increasing across loops
        return frame, int(round(total * 1000.0 / self.fps))

    def close(self) -> None:
        self.cap.release()


class CameraSource:
    name = "camera"

    def __init__(self, cfg: dict, settings: dict):
        import cv2

        from ..drowsiness.landmarks import LandmarkRunner
        self.cv2 = cv2
        v = settings["vision"]
        self.size = (int(v["width"]), int(v["height"]))
        self.preview_width = int(v["preview_width"])
        self.runner = LandmarkRunner(cfg["face_model"], cfg["pose_model"], v)
        self.reader = VideoFileReader(cfg["video_file"]) if cfg.get("video_file") else \
            LatestFrameReader(cfg["camera_index"], *self.size)
        self.t0 = time.monotonic()
        self.last: RawFrame | None = None

    @property
    def note(self) -> str:
        return self.reader.error

    def read(self):
        from ..drowsiness.features import raw_frame
        from ..drowsiness.landmarks import fit_frame
        frame, ts_ms = self.reader.read()
        if frame is None:
            self.last, self.process_ms = None, 0.0
            return RawFrame(width=self.size[0], height=self.size[1]), None
        started = time.perf_counter()
        frame = fit_frame(frame, *self.size)
        if ts_ms is None:
            ts_ms = int((time.monotonic() - self.t0) * 1000)
        lm = self.runner.process(self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB), ts_ms)
        self.last = raw_frame(lm.face_pts, lm.face_matrix, lm.pose_pts, *self.size)
        self.process_ms = (time.perf_counter() - started) * 1000.0      # the landmark models
        return self.last, frame

    def _encode(self, img) -> str | None:
        cv2 = self.cv2
        img = cv2.flip(img, 1)
        h, w = img.shape[:2]
        img = cv2.resize(img, (self.preview_width, int(h * self.preview_width / w)))
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])
        return base64.b64encode(jpg.tobytes()).decode() if ok else None

    def preview_raw(self, frame) -> str | None:
        """Small mirrored (selfie-view) JPEG of the camera frame."""
        return self._encode(frame)

    def preview_rgb(self, frame, annotated: bool, size: tuple[int, int]):
        """Mirrored RGB preview for the Slint UI's shared-memory channel (no JPEG)."""
        cv2 = self.cv2
        img = self._annotate(frame) if annotated else frame
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(cv2.flip(img, 1), cv2.COLOR_BGR2RGB)

    def preview(self, frame) -> str | None:
        """Small mirrored JPEG with the landmarks the TCN features use."""
        return self._encode(self._annotate(frame))

    def _annotate(self, frame):
        from ..drowsiness.features import L_EYE, L_IRIS, MOUTH, R_EYE, R_IRIS
        cv2, img, raw = self.cv2, frame.copy(), self.last
        h, w = img.shape[:2]
        if raw is not None and raw.face_pts is not None:
            pts = raw.face_pts
            for p in pts[::3]:
                cv2.circle(img, (int(p[0] * w), int(p[1] * h)), 1, (45, 150, 80), -1)
            for idx, color in ((R_EYE, (0, 220, 255)), (L_EYE, (0, 220, 255)), (MOUTH, (255, 80, 180)),
                               ((R_IRIS[0], L_IRIS[0]), (0, 165, 255))):
                for i in idx:
                    cv2.circle(img, (int(pts[i, 0] * w), int(pts[i, 1] * h)), 3, color, -1)
        if raw is not None and raw.pose_pts is not None:
            pose = raw.pose_pts
            for a, b in POSE_LIMBS:
                if pose[a, 3] >= 0.5 and pose[b, 3] >= 0.5:
                    cv2.line(img, (int(pose[a, 0] * w), int(pose[a, 1] * h)),
                             (int(pose[b, 0] * w), int(pose[b, 1] * h)), (240, 180, 60), 2)
        return img

    def close(self) -> None:
        self.reader.close()
        self.runner.close()


# --------------------------------------------------------------------------- telemetry
LEVEL_OF_PEAK = {"yawn": "MILD", "severe_drowsy": "HIGH"}


def telemetry(r: StepResult | None, raw: RawFrame, pipe: DrowsinessPipeline | None, ts: float, source: str,
              note: str, calibration: dict) -> dict:
    """One telemetry message. New fields first; the legacy ones at the end keep the existing web UI
    working until the Slint UI replaces it (Phase 2)."""
    face = raw.face
    probs = None
    if r is not None and r.probs is not None and pipe is not None:
        probs = {c: round(float(p), 4) for c, p in zip(pipe.meta.classes, r.probs)}
    ep = pipe.episodes.episode if pipe is not None else None
    frame = None if r is None or r.frame is None else {k: round(float(v), 4) for k, v in zip(FRAME_FEATURES, r.frame)}
    level = LEVEL_OF_PEAK.get(ep.peak, "ALERT") if ep is not None else "ALERT"
    raw_face = None if face is None else {k: round(float(v), 4) for k, v in zip(FACE_FEATURES, face)}
    return dict(
        ts=ts, source=source, note=note,
        face_detected=face is not None, pose_detected=raw.pose is not None,
        position=dict(state=r.position if r else "enrolling", reasons=list(r.position_reasons) if r else []),
        state=r.state if r else "enrolling", probs=probs, agreed=r.agreed if r else None,
        face_coverage=round(r.face_coverage, 3) if r else 0.0,
        features=frame, raw=raw_face,
        episode=None if ep is None else dict(id=ep.episode_id, cls=ep.cls, peak=ep.peak,
                                             started_at=ep.started_at, confirmed=ep.confirmed),
        calibration=calibration,
        # ---- legacy fields (web UI) ----
        drowsiness_level=level, risk=probs["severe_drowsy"] if probs else 0.0,
        fatigue_score=probs["severe_drowsy"] if probs else 0.0,
        quality=round(r.face_coverage, 2) if r else (1.0 if face is not None else 0.0),
        ear=raw_face["ear"] if raw_face else 0.0, mar=raw_face["mar"] if raw_face else 0.0,
        head_pose=dict(yaw=frame["pitch"], pitch=frame["roll"], roll=frame["yaw"]) if frame else
        dict(yaw=0.0, pitch=0.0, roll=0.0),
        gaze=dict(h=raw_face["gaze_h"] if raw_face else None, v=raw_face["gaze_v"] if raw_face else None,
                  on_road=True),
        posture=dict(visible=raw.pose is not None),
    )


# --------------------------------------------------------------------------- main loop
def _drain(ctrl_q) -> list[dict]:
    cmds = []
    try:
        while True:
            cmds.append(ctrl_q.get_nowait())
    except queue.Empty:
        return cmds


def build_pipeline(cfg: dict, settings: dict) -> tuple[DrowsinessPipeline | None, str]:
    from .. import settings as S
    from ..drowsiness.tcn import TcnModel
    t = settings["tcn"]
    try:
        model = TcnModel(S.resolve(t["model"]), S.resolve(t["meta"]), t.get("sha256"))
    except Exception as e:  # noqa: BLE001
        return None, f"TCN unavailable: {e}"
    stored = Baseline.from_dict(cfg.get("baseline"))
    return DrowsinessPipeline(model.meta, model.probs, stored, settings, calibrated=stored is not None), ""


def main(out_q, prev_q, ctrl_q, evt_q, cfg: dict, raw_q=None) -> None:
    settings = cfg["settings"]
    mode, note = cfg["vision_mode"], ""
    source = None
    if mode == "camera":
        try:
            source = CameraSource(cfg, settings)
        except Exception as e:  # noqa: BLE001
            note = f"camera pipeline unavailable: {e}"
            print("[vision]", note, flush=True)
    if source is None:
        source = SimSource(width=settings["vision"]["width"], height=settings["vision"]["height"])
        if mode == "camera":          # camera requested but broken: report "no driver", never fake data
            source.set_mode("no_face")
    pipe, model_note = build_pipeline(cfg, settings)
    note = note or model_note
    if model_note:
        print(f"[vision] {model_note}", flush=True)
    enrollment: Enrollment | None = None
    fps = float(pipe.meta.fps) if pipe else 15.0
    period, n = 1.0 / fps, 0
    preview_scale = 1                                  # raised by the CPU budget under load
    try:
        import cv2
        cv2.setNumThreads(1)                           # vision has one CPU: no OpenCV thread pool
    except ImportError:
        pass
    preview_every = int(settings["vision"]["preview_every"])
    http_previews = bool(cfg.get("http_previews", True))
    channel = None
    if cfg.get("frame_channel"):
        from ..ui.frames import FrameChannel
        fc = cfg["frame_channel"]
        channel = FrameChannel(fc["width"], fc["height"], name=fc["name"])
        ui_every = int(settings["ui"]["preview_every"])

    def cal_state() -> dict:
        if enrollment is not None:
            return dict(state="enrolling", progress=round(len(enrollment.samples) / enrollment.target, 2),
                        hint=enrollment.last_hint)
        if pipe is None:
            return dict(state="unavailable", progress=0.0)
        return dict(state="calibrated" if pipe.calibrated else "not_calibrated", progress=1.0 if pipe.calibrated else 0.0,
                    **pipe.baseline.source)

    print(f"[vision] running: source={source.name}, tcn={'yes' if pipe else 'no'}, "
          f"baseline={'stored' if pipe and pipe.calibrated else 'fallback'}", flush=True)
    while True:
        t0 = time.monotonic()
        for cmd in _drain(ctrl_q):
            kind = cmd.get("type")
            if kind in ("enroll", "calibrate"):
                enrollment = Enrollment(settings["calibration"], time.monotonic())
                if isinstance(source, SimSource):
                    source.frontal = True
                if pipe and pipe.episodes.active:
                    evt_q.put(dict(type="drowsiness", event=pipe.episodes.end(time.monotonic(), "enrollment"),
                                   wall_ts=time.time()))
            elif kind == "cancel_enroll":
                enrollment = None
                if isinstance(source, SimSource):
                    source.frontal = False
            elif kind == "set_baseline" and pipe:
                b = Baseline.from_dict(cmd.get("baseline"))
                pipe.set_baseline(b or Baseline.fallback(settings["calibration"]), calibrated=b is not None)
            elif kind == "episode" and pipe:
                ep = pipe.episodes.episode
                if ep is not None and cmd.get("episode_id") in (None, ep.episode_id):
                    now = time.monotonic()
                    e = pipe.episodes.dismiss(now) if cmd.get("action") == "dismiss" else pipe.episodes.confirm(now)
                    if e:
                        evt_q.put(dict(type="drowsiness", event=e, wall_ts=time.time()))
            elif kind == "load":
                preview_scale = max(1, int(cmd.get("preview_scale", 1)))
            elif kind == "sim" and isinstance(source, SimSource) and mode == "sim":
                source.set_mode(cmd.get("mode", "normal"))
        raw, frame = source.read()
        now = time.monotonic()
        processing = time.perf_counter()
        r = None
        if enrollment is not None:
            p = enrollment.add(raw, now)
            evt_q.put(dict(type="enrollment_progress", progress=round(p.progress, 3), hint=p.hint,
                           pose_frames=p.pose_frames))
            if p.done:
                b = enrollment.result()
                ok = b.source.get("face") == "enrolled"
                if pipe:
                    pipe.set_baseline(b, calibrated=ok)
                evt_q.put(dict(type="enrollment", ok=ok, baseline=b.to_dict(), frames=len(enrollment.samples)))
                print(f"[vision] enrollment {'done' if ok else 'incomplete'}: {b.source}", flush=True)
                enrollment = None
                if isinstance(source, SimSource):
                    source.frontal = False
        elif pipe is not None:
            r = pipe.step(raw, now)
            for e in r.events:
                evt_q.put(dict(type="drowsiness", event=e, wall_ts=time.time()))
        n += 1
        message = telemetry(r, raw, pipe, time.time(), source.name,
                            note or getattr(source, "note", ""), cal_state())
        # for the CPU budget: frames produced, and the time from this frame to its result
        # (a camera source runs the landmark models inside read(), so that time is in read_ms)
        message["frame_n"] = n
        message["proc_ms"] = round(getattr(source, "process_ms", 0.0)
                                   + (time.perf_counter() - processing) * 1000.0, 2)
        put_latest(out_q, message)
        if frame is not None and channel is not None and n % (ui_every * preview_scale) == 0:
            mode = channel.wanted()                 # nothing to do while the UI shows no camera
            if mode:
                rgb = source.preview_rgb(frame, annotated=mode == 2, size=(channel.width, channel.height))
                if rgb is not None:
                    channel.write(rgb)
        if frame is not None and http_previews and n % (preview_every * preview_scale) == 0:
            jpg = source.preview(frame)
            if jpg:
                put_latest(prev_q, jpg)
            if raw_q is not None:
                rawj = source.preview_raw(frame)
                if rawj:
                    put_latest(raw_q, rawj)
        time.sleep(max(0.0, period - (time.monotonic() - t0)))
