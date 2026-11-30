"""2-of-3 agreement gate and the episode lifecycle: the only path from the TCN to the agent layer.

AgreementGate: keeps the last `window` thresholded model outputs; when at least `agree` of them are
the same non-alert class, that class is "agreed". A "no reliable data" output occupies a slot and
never agrees with anything.

EpisodeTracker: turns agreements into a small number of events, so one episode never spams the
agent:
  * episode_started  - first agreement while idle (and that class is not cooling down)
  * episode_escalated - a more severe class agreed during an open episode (same episode)
  * episode_update   - every `update_interval_s` while open: what the model saw since the last update
  * episode_ended    - no agreement for `clear_s` of observed time, the LLM dismissed it, or the
                       driver left; then the class (and every milder class) cools down
Pure: time is passed in, nothing here touches a clock, a camera or the bus.
"""
from __future__ import annotations

import uuid
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from .tcn import NO_DATA


class AgreementGate:
    def __init__(self, window: int, agree: int, gated: dict[int, int]):
        """gated: class index -> severity rank (higher = more severe) for the non-alert classes."""
        if not 1 <= agree <= window:
            raise ValueError("need 1 <= agree <= window")
        self.window, self.agree, self.gated = window, agree, dict(gated)
        self.hist: deque = deque(maxlen=window)

    def push(self, cls: int) -> int | None:
        """Add one model output (a class index or NO_DATA); returns the agreed class or None."""
        self.hist.append(cls)
        counts = Counter(c for c in self.hist if c in self.gated)
        agreed = [c for c, n in counts.items() if n >= self.agree]
        if not agreed:
            return None
        return max(agreed, key=lambda c: self.gated[c])    # only possible to tie when window >= 2*agree

    def reset(self) -> None:
        self.hist.clear()


@dataclass
class Episode:
    episode_id: str
    cls: str                  # class that opened it
    peak: str                 # most severe class agreed so far
    started_at: float
    last_agreed_at: float
    quiet_s: float = 0.0      # observed time since the last agreement (no-data time is not counted)
    last_update_at: float = 0.0
    confirmed: bool = False
    since_update: Counter = field(default_factory=Counter)
    probs_sum: np.ndarray | None = None
    n_probs: int = 0


class EpisodeTracker:
    def __init__(self, gate_cfg: dict, severity: dict[str, int]):
        self.cfg = gate_cfg
        self.severity = dict(severity)                 # class name -> rank, non-alert classes only
        self.cooldown_until: dict[str, float] = {c: float("-inf") for c in severity}
        self.episode: Episode | None = None
        self._last_t: float | None = None

    # ---- queries ----
    @property
    def active(self) -> bool:
        return self.episode is not None

    def cooling(self, cls: str, t: float) -> bool:
        return t < self.cooldown_until[cls]

    # ---- per step ----
    def step(self, t: float, observed: bool, agreed: str | None, output: str | None = None,
             probs: np.ndarray | None = None, snapshot: dict | None = None) -> list[dict]:
        """One pipeline step. observed: the model ran on reliable data this step. agreed: the gate's
        agreed class name (or None). output: this step's thresholded class name ('no_data' etc.)."""
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        snap = dict(snapshot or {})
        ev = self.episode
        if ev is None:
            if agreed is not None and not self.cooling(agreed, t):
                self.episode = Episode(uuid.uuid4().hex, agreed, agreed, t, t, last_update_at=t)
                return [self._event("episode_started", t, cls=agreed, snapshot=snap)]
            return []
        out: list[dict] = []
        if output is not None:
            ev.since_update[output] += 1
        if probs is not None:
            ev.probs_sum = probs.astype(np.float64) if ev.probs_sum is None else ev.probs_sum + probs
            ev.n_probs += 1
        if agreed is not None:
            ev.last_agreed_at, ev.quiet_s = t, 0.0
            if self.severity[agreed] > self.severity[ev.peak]:
                prev, ev.peak = ev.peak, agreed
                out.append(self._event("episode_escalated", t, previous=prev, cls=agreed, snapshot=snap))
        elif observed:
            ev.quiet_s += dt
        if t - ev.last_update_at >= self.cfg["update_interval_s"]:
            out.append(self._update(t, snap))
        if ev.quiet_s >= self.cfg["clear_s"]:
            out.append(self.end(t, "cleared"))
        return out

    def _update(self, t: float, snap: dict) -> dict:
        ev = self.episode
        n = sum(ev.since_update.values())
        share = {k: round(v / n, 3) for k, v in sorted(ev.since_update.items())} if n else {}
        mean = None if ev.probs_sum is None else [round(float(x), 3) for x in ev.probs_sum / max(1, ev.n_probs)]
        e = self._event("episode_update", t, window_s=round(t - ev.last_update_at, 2), output_share=share,
                        mean_probs=mean, seconds_since_agreement=round(t - ev.last_agreed_at, 2),
                        quiet_s=round(ev.quiet_s, 2), peak=ev.peak, snapshot=snap)
        ev.last_update_at, ev.since_update, ev.probs_sum, ev.n_probs = t, Counter(), None, 0
        return e

    # ---- decisions from the agent ----
    def confirm(self, t: float) -> dict | None:
        if self.episode is None:
            return None
        self.episode.confirmed = True
        return self._event("episode_confirmed", t)

    def dismiss(self, t: float) -> dict | None:
        """The LLM judged the candidate a false positive: end it, longer cooldown."""
        return self.end(t, "dismissed")

    def end(self, t: float, reason: str) -> dict | None:
        ev = self.episode
        if ev is None:
            return None
        table = self.cfg["dismiss_cooldown_s"] if reason == "dismissed" else self.cfg["cooldown_s"]
        for c, rank in self.severity.items():
            if rank <= self.severity[ev.peak]:
                self.cooldown_until[c] = max(self.cooldown_until[c], t + float(table[c]))
        e = self._event("episode_ended", t, reason=reason, duration_s=round(t - ev.started_at, 2),
                        peak=ev.peak, confirmed=ev.confirmed)
        self.episode = None
        return e

    def _event(self, kind: str, t: float, **data) -> dict:
        ev = self.episode
        return dict(type=kind, ts=t, episode_id=ev.episode_id if ev else None, **data)
