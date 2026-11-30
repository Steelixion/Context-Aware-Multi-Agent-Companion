"""Is a driver seated in front of the camera and in driving position?

Nothing is inferred and nothing reaches the agent until they are: standing in front of the camera,
walking up or sitting down otherwise produced "drowsy" outputs (the TCN only ever saw seated
drivers). The check is torso-based on purpose: a drowsy driver's head drops, turns or leaves the
face detector, but the shoulders stay where they are; getting in, standing up or leaning out moves
the shoulders fast or puts them somewhere a seated driver's are not.

States
  NO_DRIVER        no face and no shoulders for `no_driver_s`
  NOT_IN_POSITION  someone is there, but not seated in driving position (reasons are reported)
  SETTLING         in position, but not yet for `enter_s`
  IN_POSITION      in position for `enter_s`; left after failing for `exit_s`, or after
                   `motion_exit_s` of fast torso movement (standing up / getting out)
Entering needs every check to pass; staying needs only the ones drowsiness cannot trigger
(see check()), so a head drop or a slump never takes the driver "out of position".
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .features import NOSE, POSE_MIN_VISIBILITY, SHOULDER_L, SHOULDER_R, RawFrame

NO_DRIVER, NOT_IN_POSITION, SETTLING, IN_POSITION = "no_driver", "not_in_position", "settling", "in_position"
SPEED_WINDOW_S = 0.5     # torso speed is the median over this span (short: standing up must exit fast)


@dataclass
class ReadinessState:
    state: str
    reasons: list = field(default_factory=list)
    since: float = 0.0

    @property
    def in_position(self) -> bool:
        return self.state == IN_POSITION


def torso(raw: RawFrame) -> dict | None:
    """Shoulder midpoint, width and posture values in a pixel-proportional frame, or None."""
    p = raw.pose_pts
    if p is None or raw.pose is None:
        return None
    nose, ls, rs = p[NOSE], p[SHOULDER_L], p[SHOULDER_R]
    if min(nose[3], ls[3], rs[3]) < POSE_MIN_VISIBILITY or not np.all(np.isfinite(p[[NOSE, SHOULDER_L, SHOULDER_R], :2])):
        return None
    W, H = raw.width, raw.height
    mx, my = 0.5 * (ls[0] + rs[0]) * W, 0.5 * (ls[1] + rs[1]) * H
    w_px = math.hypot((rs[0] - ls[0]) * W, (rs[1] - ls[1]) * H)
    if w_px < 1e-3:
        return None
    # The TCN's tilt is atan2 from the left to the right shoulder landmark, which reads ~±180 deg for
    # a driver facing the camera (MediaPipe's left shoulder is on the image's right). For the
    # position check, fold it to the shoulder line's angle from horizontal, in (-90, 90].
    line = ((float(raw.pose[0]) + 90.0) % 180.0) - 90.0
    return dict(mx=mx, my=my, w_px=w_px, width_frac=w_px / W, y_frac=my / H,
                tilt=line, head_h=float(raw.pose[2]))


def face_inside(raw: RawFrame, margin: float) -> bool:
    p = raw.face_pts
    if p is None:
        return False
    return bool(p[:, 0].min() >= margin and p[:, 1].min() >= margin
                and p[:, 0].max() <= 1 - margin and p[:, 1].max() <= 1 - margin)


class Readiness:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.state = ReadinessState(NO_DRIVER, ["starting"], 0.0)
        self._ok_since: float | None = None       # entering conditions continuously met since
        self._fail_since: float | None = None     # staying conditions continuously failed since
        self._moving_since: float | None = None   # torso continuously moving since
        self._empty_since: float | None = None    # no face and no torso since
        self._track: deque = deque()               # (t, mx, my, w_px)

    def reset(self) -> None:
        self.__init__(self.cfg)

    def _speed(self, t: float, tr: dict | None) -> float | None:
        """Median shoulder-midpoint speed over the last second, in shoulder widths per second."""
        if tr is not None:
            self._track.append((t, tr["mx"], tr["my"], tr["w_px"]))
        while self._track and t - self._track[0][0] > SPEED_WINDOW_S:
            self._track.popleft()
        pts = list(self._track)
        if len(pts) < 3:
            return None
        v = [math.hypot(b[1] - a[1], b[2] - a[2]) / (0.5 * (a[3] + b[3])) / (b[0] - a[0])
             for a, b in zip(pts, pts[1:]) if b[0] > a[0]]
        return float(np.median(v)) if v else None

    def check(self, raw: RawFrame, t: float) -> tuple[list[str], list[str], dict | None]:
        """(stay_reasons, entry_reasons, torso) for this frame; empty lists = in position.

        Staying needs only what drowsiness cannot cause: visible shoulders, no fast torso movement
        and shoulders not raised as when standing. A slumping driver's shoulders sink, a nodding
        driver's nose drops towards them and their face may leave the detector: none of that may
        take them "out of position", or the pipeline would stop exactly when it matters. The other
        checks (distance, shoulder tilt, head above the shoulders, whole face in view) only gate
        entering the position."""
        c = self.cfg
        tr = torso(raw)
        speed = self._speed(t, tr)
        stay, entry = [], []
        if tr is None:
            stay.append("shoulders not visible")
        else:
            if tr["y_frac"] < c["min_shoulder_y"]:
                stay.append("shoulders too high (standing?)")
            if speed is not None and speed > c["max_torso_speed"]:
                stay.append("moving")
            elif speed is None or speed > c["max_torso_speed_enter"]:
                entry.append("hold still")              # entering needs a calmer torso (hysteresis)
            lo, hi = c["shoulder_width_range"]
            if not lo <= tr["width_frac"] <= hi:
                entry.append("too close to the camera" if tr["width_frac"] > hi else "too far from the camera")
            if abs(tr["tilt"]) > c["max_shoulder_tilt_deg"]:
                entry.append("shoulders tilted (turning or getting in/out)")
            lo, hi = c["head_h_range"]
            if not lo <= tr["head_h"] <= hi:
                entry.append("head not above the shoulders")
        if raw.face is None:
            entry.append("face not visible")
        elif not face_inside(raw, c["face_edge_margin"]):
            entry.append("face partly outside the picture")
        return stay, entry, tr

    def update(self, raw: RawFrame, t: float) -> ReadinessState:
        c = self.cfg
        stay_reasons, entry, tr = self.check(raw, t)
        enter_reasons = stay_reasons + entry
        empty = raw.face is None and tr is None
        self._empty_since = (self._empty_since if self._empty_since is not None else t) if empty else None
        s = self.state
        if self._empty_since is not None and t - self._empty_since >= c["no_driver_s"]:
            self._ok_since = self._fail_since = None
            return self._set(NO_DRIVER, ["nobody in front of the camera"], t)
        moving = "moving" in stay_reasons
        self._moving_since = (self._moving_since if self._moving_since is not None else t) if moving else None
        if s.state == IN_POSITION:
            if stay_reasons:
                self._fail_since = self._fail_since if self._fail_since is not None else t
                # moving (standing up, getting out) exits fast; anything else (a lost shoulder
                # detection, a lean) must persist for exit_s
                if t - self._fail_since >= c["exit_s"] or (moving and t - self._moving_since >= c["motion_exit_s"]):
                    self._ok_since = None
                    return self._set(NOT_IN_POSITION, stay_reasons, t)
            else:
                self._fail_since = None
            return s
        if enter_reasons:
            self._ok_since = None
            return self._set(NOT_IN_POSITION, enter_reasons, t)
        self._ok_since = self._ok_since if self._ok_since is not None else t
        if t - self._ok_since >= c["enter_s"]:
            self._fail_since = None
            return self._set(IN_POSITION, [], t)
        return self._set(SETTLING, ["hold still"], t)

    def _set(self, state: str, reasons: list, t: float) -> ReadinessState:
        since = self.state.since if state == self.state.state else t
        self.state = ReadinessState(state, reasons, since)
        return self.state
