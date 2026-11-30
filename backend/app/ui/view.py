"""The Slint adapter: the only module that imports slint.

  * copies the presenter's ViewModel into the UiState global, only the fields that changed, at a
    capped rate (ui.refresh_hz): unchanged values are never written, so nothing redraws for them
  * forwards UiActions callbacks to the presenter
  * camera frames: a timer runs only while a screen that shows the camera is visible; it reads the
    shared-memory channel when a new frame was published and makes the one copy Slint needs
"""
from __future__ import annotations

import time
from dataclasses import fields
from datetime import timedelta
from pathlib import Path

from .frames import MODE_NONE, FrameChannel
from .presenter import Presenter

SLINT_DIR = Path(__file__).with_name("slint")
LIST_FIELDS = {"features_left", "features_right", "log", "debug_lines"}
# ViewModel tuple-of-pairs fields -> the two string arrays Slint shows them with
PAIR_FIELDS = {"features_left": ("feature_names_left", "feature_values_left"),
               "features_right": ("feature_names_right", "feature_values_right"),
               "log": ("log_times", "log_texts")}


def fill_model(model, rows: list) -> None:
    """Update a Slint list model in place (only changed rows are redrawn).

    The app's list models live as long as the window and are never replaced: when Slint releases a
    replaced model, the release can run on whichever thread next calls into Slint (the backend
    thread), which raises "PyModelBase is unsendable, but is being dropped on another thread" and
    leaks the model."""
    for i, value in enumerate(rows):
        if i >= len(model):
            model.append(value)
        elif model[i] != value:
            model[i] = value
    while len(model) > len(rows):
        del model[len(model) - 1]


class SlintView:
    def __init__(self, presenter: Presenter, frames: FrameChannel | None, ui_cfg: dict):
        import slint
        self.slint, self.p, self.frames, self.cfg = slint, presenter, frames, ui_cfg
        self.win = slint.load_file(str(SLINT_DIR / "app.slint")).AppWindow()
        self.state, actions = self.win.UiState, self.win.UiActions
        for name in ("navigate", "start_enrollment", "cancel_enrollment", "cancel_speech", "clear_memory",
                     "toggle_debug"):
            setattr(actions, name, self._action(getattr(presenter, name)))
        # one model per list property, for the life of the window (see fill_model)
        names = [n for pair in PAIR_FIELDS.values() for n in pair] + sorted(LIST_FIELDS - set(PAIR_FIELDS))
        self._models = {n: slint.ListModel([]) for n in names}
        for n, m in self._models.items():
            setattr(self.state, n, m)
        self._applied: dict = {}
        self._mode = None
        self._seq = 0
        self.frames_shown = 0
        self.applies = 0
        self._refresh = slint.Timer()
        self._refresh.start(slint.TimerMode.Repeated, timedelta(seconds=1.0 / float(ui_cfg["refresh_hz"])), self.apply)
        self._frame_timer = slint.Timer()
        self._frame_period = timedelta(seconds=1.0 / float(ui_cfg["camera_hz"]))
        self._anim_timer = slint.Timer()
        self._anim_period = timedelta(seconds=1.0 / float(ui_cfg["animation_hz"]))
        self._animating = False
        self._t0 = time.perf_counter()

    def _action(self, fn):
        def run(*args):
            fn(*args)
            self.apply()                       # react to a tap at once, not at the next refresh
        return run

    def show(self) -> None:
        self.win.show()

    # ---- state ----
    def apply(self) -> None:
        self.p.tick()
        vm = self.p.vm
        self.applies += 1
        for f in fields(vm):
            v = getattr(vm, f.name)
            if f.name == "animation_hz":                       # not a Slint property: the clock's rate
                self._animation_rate(v)
                continue
            if f.name == "camera_live" or self._applied.get(f.name, object()) == v:
                continue
            self._applied[f.name] = v
            if f.name in PAIR_FIELDS:
                left, right = PAIR_FIELDS[f.name]
                fill_model(self._models[left], [a for a, _ in v])
                fill_model(self._models[right], [b for _, b in v])
            elif f.name in LIST_FIELDS:
                fill_model(self._models[f.name], [str(x) for x in v])
            else:
                setattr(self.state, f.name, v)
        self._camera_mode(self.p.camera_mode())
        self._animation(vm.screen == "cockpit" and vm.orb_state != "idle")

    def _animation_rate(self, hz: float) -> None:
        period = timedelta(seconds=1.0 / (hz or float(self.cfg["animation_hz"])))
        if period != self._anim_period:
            self._anim_period = period
            if self._animating:                       # restart the timer at the new rate
                self._animating = False
                self._anim_timer.stop()

    # ---- the orb's animation clock: ticks only while something on screen moves ----
    def _animation(self, on: bool) -> None:
        if on == self._animating:
            return
        self._animating = on
        if on:
            self._anim_timer.start(self.slint.TimerMode.Repeated, self._anim_period, self._anim_tick)
        else:
            self._anim_timer.stop()

    def _anim_tick(self) -> None:
        self.state.anim_t = (time.perf_counter() - self._t0) % 3600.0

    # ---- camera ----
    def _camera_mode(self, mode: int) -> None:
        if mode == self._mode or self.frames is None:
            return
        self._mode = mode
        self.frames.want(mode)
        if mode == MODE_NONE:
            self._frame_timer.stop()
            self._set_live(False)
        else:
            self._frame_timer.start(self.slint.TimerMode.Repeated, self._frame_period, self.frame_tick)

    def _set_live(self, live: bool) -> None:
        if self._applied.get("camera_live") != live:
            self._applied["camera_live"] = live
            self.state.camera_live = live
            self.p.set_camera_live(live)

    def frame_tick(self) -> None:
        seq, arr = self.frames.read(self._seq)
        if arr is not None:
            img = self.slint.Image.load_from_array(arr)          # the one copy (into Slint)
            if self.frames.still_valid(seq):
                self.state.camera = img
                self._seq = seq
                self.frames_shown += 1
                self._set_live(True)
        elif self.frames.last_write_age() > 1.5:
            self._set_live(False)
