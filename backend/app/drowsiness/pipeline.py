"""The drowsiness pipeline, one 15 Hz frame at a time:

  raw frame -> driver-position check -> 12-feature frame (baseline-relative, hold-last + masks)
  -> 45-frame window -> [face coverage >= 0.30] -> TCN -> softmax -> thresholds
  -> 2-of-3 agreement gate -> [confirmation delay] -> episode events for the agent layer

Confirmation delay: the episode logic sees the model's outputs `confirm_delay_s` late, and whatever
the model produced in that last stretch before the driver left the driving position is discarded.
Standing up takes about half a second to be recognised; without the delay those transitional
frames could still open an episode.

The visual state is the TCN's thresholded output, nothing else (no smoothing). The same class is
used by the vision process and by the golden-dataset evaluation, so what is measured is what runs.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .features import RawFrame
from .gate import AgreementGate, EpisodeTracker
from .readiness import IN_POSITION, Readiness
from .tcn import NO_DATA, TcnMeta, classify
from .window import Baseline, FeatureAssembler, Window

# visual states besides the model's own class names and the position states
WARMING_UP, NO_RELIABLE_DATA = "warming_up", "no_reliable_data"


@dataclass
class StepResult:
    t: float
    position: str                       # readiness state
    position_reasons: list
    state: str                          # visual state: a class name, or one of the states above / position state
    cls: int | None = None              # thresholded class index, NO_DATA, or None (model not run)
    probs: np.ndarray | None = None
    agreed: str | None = None           # the gate's agreed class this step
    face_coverage: float = 0.0
    frame: np.ndarray | None = None     # the 12-feature frame that entered the window
    events: list = field(default_factory=list)


class DrowsinessPipeline:
    def __init__(self, meta: TcnMeta, predict: Callable[[np.ndarray], np.ndarray], baseline: Baseline | None,
                 cfg: dict, calibrated: bool = True):
        """predict: (45, 12) raw window -> class probabilities (TcnModel.probs, or a fake in tests).
        cfg: the whole settings dict (uses tcn, readiness, gate)."""
        self.meta, self.predict, self.cfg = meta, predict, cfg
        self.readiness = Readiness(cfg["readiness"])
        self.window = Window(meta.window_frames)
        gated = {meta.index(c): rank for rank, c in enumerate(cfg["gate"]["classes"], start=1)}
        self.gate = AgreementGate(cfg["gate"]["window"], cfg["gate"]["agree"], gated)
        self.episodes = EpisodeTracker(cfg["gate"], {c: r for r, c in enumerate(cfg["gate"]["classes"], start=1)})
        self.stride = max(1, int(cfg["tcn"]["inference_stride"]))
        self.min_cov = float(cfg["tcn"]["min_face_coverage"])
        self.calibrated = calibrated
        self.assembler = FeatureAssembler(baseline or Baseline.fallback(cfg["calibration"]))
        self._n = 0
        self._last: StepResult | None = None
        self.delay = float(cfg["readiness"].get("confirm_delay_s", 0.0))
        self._pending: deque = deque()          # (t, episode-step kwargs) not yet released

    @property
    def baseline(self) -> Baseline:
        return self.assembler.baseline

    def set_baseline(self, baseline: Baseline, calibrated: bool = True) -> None:
        """New calibration: restart the window so no frame mixes two baselines."""
        self.assembler = FeatureAssembler(baseline)
        self.calibrated = calibrated
        self._restart()

    def _restart(self) -> None:
        self.window.clear()
        self.assembler.reset()
        self.gate.reset()
        self._n = 0
        self._pending.clear()                   # outputs from just before leaving the position: discarded

    def _feed(self, t: float, **kw) -> list:
        """Queue one in-position episode step and release the ones older than the delay."""
        self._pending.append((t, kw))
        out = []
        while self._pending and self._pending[0][0] <= t - self.delay + 1e-9:
            tt, k = self._pending.popleft()
            for e in self.episodes.step(tt, **k):
                e["emitted_at"] = t             # when it actually leaves the pipeline (ts = model time)
                out.append(e)
        return out

    def snapshot(self, r: StepResult) -> dict:
        """Structured state for the agent and the logs."""
        probs = None if r.probs is None else {c: round(float(p), 4) for c, p in zip(self.meta.classes, r.probs)}
        return dict(state=r.state, probs=probs, agreed=r.agreed, position=r.position,
                    face_coverage=round(r.face_coverage, 3),
                    calibration=dict(calibrated=self.calibrated, **self.baseline.source))

    def step(self, raw: RawFrame, t: float) -> StepResult:
        pos = self.readiness.update(raw, t)
        if pos.state != IN_POSITION:
            if self._n or self.window.frames:
                self._restart()                    # transitional frames never reach the window
            r = StepResult(t, pos.state, pos.reasons, pos.state)
            r.events = self.episodes.step(t, observed=False, agreed=None, output=pos.state,
                                          snapshot=self.snapshot(r))
            self._last = r
            return r
        frame = self.assembler.frame(raw.face, raw.pose)
        self.window.push(frame)
        cov = self.window.face_coverage()
        if not self.window.full:
            r = StepResult(t, pos.state, [], WARMING_UP, face_coverage=cov, frame=frame)
            self._last = r
            return r
        self._n += 1
        if (self._n - 1) % self.stride:            # between inferences: hold the last output
            last = self._last
            r = StepResult(t, pos.state, [], last.state if last else WARMING_UP, face_coverage=cov, frame=frame,
                           cls=last.cls if last else None, probs=last.probs if last else None)
            r.events = self._feed(t, observed=False, agreed=None, snapshot=self.snapshot(r))
            self._last = r
            return r
        if cov < self.min_cov:                     # "no reliable data", never "alert"
            self.gate.push(NO_DATA)
            r = StepResult(t, pos.state, [], NO_RELIABLE_DATA, cls=NO_DATA, face_coverage=cov, frame=frame)
            r.events = self._feed(t, observed=False, agreed=None, output=NO_RELIABLE_DATA,
                                  snapshot=self.snapshot(r))
            self._last = r
            return r
        probs = self.predict(self.window.array())
        cls = classify(probs, self.meta)
        agreed_idx = self.gate.push(cls)
        agreed = None if agreed_idx is None else self.meta.classes[agreed_idx]
        name = self.meta.classes[cls]
        r = StepResult(t, pos.state, [], name, cls=cls, probs=probs, agreed=agreed, face_coverage=cov,
                       frame=frame)
        r.events = self._feed(t, observed=True, agreed=agreed, output=name, probs=probs,
                              snapshot=self.snapshot(r))
        self._last = r
        return r
