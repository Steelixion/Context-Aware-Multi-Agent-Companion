"""The UI's logic, without the UI toolkit: backend messages in, a ViewModel out; UI actions in,
backend commands out. The Slint adapter (view.py) only copies the ViewModel into the UiState
global and forwards UiActions here, so the backend never depends on UI code and this module is
unit-testable without a window.

Navigation:
  start, no stored baseline  -> enrollment (starts by itself: "stand in front of the camera")
  start, enrolled            -> alignment (sit in driving position)
  enrollment done / failed   -> alignment
  alignment, in position 1.5 s -> cockpit (or the "Start driving" button)
  cockpit <-> monitoring      by the buttons; position loss in the cockpit shows a notice, it
                              never switches screens while driving
Orb: an open drowsiness episode -> alert; else speaking (companion audio) -> listening (the VAD
hears the driver) -> thinking (a reply is being generated; shows what the driver said) -> idle.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Callable, Protocol

from .frames import MODE_ANNOTATED, MODE_NONE, MODE_RAW

AUTO_COCKPIT_S = 1.5

POSITION_HINTS = {
    "nobody in front of the camera": "Sit in the driver's seat, facing the road",
    "shoulders not visible": "Move back a little so the camera can see your shoulders",
    "too close to the camera": "Sit back a little, you are very close to the camera",
    "too far from the camera": "Move a little closer to the camera",
    "shoulders too high (standing?)": "Please sit down in the driver's seat",
    "shoulders tilted (turning or getting in/out)": "Sit straight in your seat",
    "head not above the shoulders": "Sit up straight",
    "moving": "Hold still for a moment",
    "hold still": "Hold still for a moment",
    "face not visible": "Face the road so the camera can see your face",
    "face partly outside the picture": "Move so your whole face is in view",
    "starting": "Starting the camera…",
}
STATE_LABELS = {"alert": "Alert", "yawn": "Yawning", "severe_drowsy": "Severe drowsiness",
                "no_reliable_data": "No reliable face data", "warming_up": "Warming up (3 s window)",
                "no_driver": "No driver", "not_in_position": "Not in driving position", "settling": "Settling",
                "enrolling": "Enrolling", "": "—"}
FEATURE_LABELS = (("ear_norm", "eye opening"), ("mar_rel", "mouth opening"), ("pitch", "head turn"),
                  ("yaw", "head tilt"), ("roll", "head nod"), ("gaze_h", "gaze left/right"),
                  ("gaze_v", "gaze up/down"), ("face_mask", "face found"), ("tilt", "shoulder angle (raw)"),
                  ("lean", "lean"), ("head_h", "head height"), ("pose_mask", "shoulders found"))
# "tilt" is shown raw on purpose: it is the model's input, which wraps around ±180 deg like the
# training data did (MediaPipe's left shoulder is on the image's right), hence "(raw)".


class BackendPort(Protocol):
    """What the UI may ask of the backend (implemented by the runtime)."""
    def start_enrollment(self) -> None: ...
    def cancel_enrollment(self) -> None: ...
    def cancel_speech(self) -> None: ...
    def clear_memory(self) -> None: ...


@dataclass(frozen=True)
class ViewModel:
    screen: str = "alignment"
    orb_state: str = "idle"
    transcript: str = ""
    monitoring_active: bool = False
    position_state: str = "no_driver"
    position_hint: str = POSITION_HINTS["starting"]
    agent_error: str = ""
    camera_live: bool = False
    chip_face: bool = False
    chip_shoulders: bool = False
    chip_still: bool = False
    enroll_progress: float = 0.0
    enroll_hint: str = ""
    enrolled: bool = False
    visual_state: str = "—"
    p_alert: float = 0.0
    p_yawn: float = 0.0
    p_severe: float = 0.0
    episode_active: bool = False
    episode_text: str = "No episode."
    calibration_text: str = ""
    system_text: str = ""
    features_left: tuple = ()
    features_right: tuple = ()
    log: tuple = ()
    animation_hz: float = 0.0              # 0: the configured rate (the CPU budget sets it)
    debug_visible: bool = False
    debug_lines: tuple = ()


@dataclass
class _Episode:
    episode_id: str
    cls: str
    peak: str
    started: float
    replies: int = 0
    decision: str = ""


@dataclass
class Presenter:
    port: BackendPort
    clock: Callable[[], float] = time.time
    renderer: str = ""
    tts_name: str = ""
    llm_name: str = ""
    vm: ViewModel = field(default_factory=ViewModel)

    def __post_init__(self):
        self._log: deque = deque(maxlen=60)
        self._in_position_since: float | None = None
        self._speaking = self._hearing = self._thinking = False
        self._last_user = ""
        self._episode: _Episode | None = None
        self._llm_online = False
        self._stt = "off"
        self._camera = ""
        self._enrolling = False
        self._started = False

    # ------------------------------------------------------------------ helpers
    def _set(self, **kw) -> None:
        self.vm = replace(self.vm, **kw)

    def _add_log(self, text: str) -> None:
        self._log.appendleft((time.strftime("%H:%M:%S", time.localtime(self.clock())), text))
        self._set(log=tuple(self._log))

    def camera_mode(self) -> int:
        return {"alignment": MODE_RAW, "enrollment": MODE_RAW, "monitoring": MODE_ANNOTATED}.get(self.vm.screen, MODE_NONE)

    def _orb(self) -> None:
        if self._episode is not None:
            state = "alert"
        elif self._speaking:
            state = "speaking"
        elif self._hearing:
            state = "listening"
        elif self._thinking:
            state = "thinking"
        else:
            state = "idle"
        transcript = self._last_user if state == "thinking" else ""
        self._set(orb_state=state, transcript=transcript)

    def _system(self) -> None:
        lines = [f"LLM: {self.llm_name or 'local'}, {'online' if self._llm_online else 'OFFLINE'}",
                 f"Speech-to-text: {self._stt}",
                 f"Speech: {self.tts_name or '—'}",
                 f"Renderer: {self.renderer or '—'}"]
        if self._camera:
            lines.append(f"Camera: {self._camera}")
        self._set(system_text="\n".join(lines))

    # ------------------------------------------------------------------ backend -> view
    def start(self, calibration: dict, llm_online: bool, stt: str) -> None:
        """The runtime's snapshot at start-up."""
        self._llm_online, self._stt = llm_online, stt
        enrolled = calibration.get("state") == "calibrated"
        self._set(enrolled=enrolled, calibration_text=self._calibration_text(calibration))
        self._system()
        self._started = True
        if enrolled:
            self._set(screen="alignment")
        else:
            self._set(screen="enrollment", enroll_progress=0.0, enroll_hint="Stand in front of the camera and look at it")
            self._enrolling = True
            self.port.start_enrollment()

    @staticmethod
    def _calibration_text(cal: dict) -> str:
        state = cal.get("state", "")
        src = cal.get("source") or {}
        if state == "calibrated":
            parts = ", ".join(f"{k} {v}" for k, v in src.items()) or "stored"
            return f"Baseline: your enrolled profile ({parts}); viewpoint transform on."
        if state == "enrolling":
            return "Enrolling: stand in front of the camera."
        if state == "failed":
            return "Enrollment incomplete: using the default baseline. Set up your profile from Settings."
        return "No profile yet: using the default baseline. Set up your profile from Settings."

    def handle(self, topic: str, msg) -> None:
        h = getattr(self, f"_on_{topic}", None)
        if h is not None:
            h(msg)

    def _on_telemetry(self, t: dict) -> None:
        pos = (t.get("position") or {})
        state = pos.get("state", "no_driver")
        reasons = pos.get("reasons") or []
        if state == "in_position":
            hint = "In driving position"
        elif state == "settling":
            hint = POSITION_HINTS["hold still"]
        else:
            hint = next((POSITION_HINTS[r] for r in reasons if r in POSITION_HINTS), POSITION_HINTS.get(state, ""))
            if not hint and reasons:
                hint = reasons[0][:1].upper() + reasons[0][1:]
        probs = t.get("probs") or {}
        feats = t.get("features") or {}
        rows = tuple((label, (f"{feats[k]:+.2f}" if k not in ("face_mask", "pose_mask") else f"{feats[k]:.0f}")
                      if k in feats else "—") for k, label in FEATURE_LABELS)
        self._camera = t.get("note") or (t.get("source") or "")
        self._set(position_state=state, position_hint=hint, monitoring_active=True,
                  chip_face=bool(t.get("face_detected")), chip_shoulders=bool(t.get("pose_detected")),
                  chip_still=state in ("in_position", "settling") or ("moving" not in reasons and bool(t.get("pose_detected"))),
                  visual_state=STATE_LABELS.get(t.get("state", ""), t.get("state", "")),
                  p_alert=float(probs.get("alert", 0.0)), p_yawn=float(probs.get("yawn", 0.0)),
                  p_severe=float(probs.get("severe_drowsy", 0.0)),
                  features_left=rows[:6], features_right=rows[6:])
        now = self.clock()
        if state == "in_position":
            self._in_position_since = self._in_position_since or now
        else:
            self._in_position_since = None
        self._system()

    def _on_calibration(self, c: dict) -> None:
        state = c.get("state")
        self._set(calibration_text=self._calibration_text(c))
        if state == "enrolling":
            self._enrolling = True
            self._set(screen="enrollment", enroll_progress=float(c.get("progress", 0.0)),
                      enroll_hint=c.get("hint") or self.vm.enroll_hint)
        elif state in ("calibrated", "failed") and self._enrolling:
            self._enrolling = False
            ok = state == "calibrated"
            self._set(enrolled=ok or self.vm.enrolled, screen="alignment", enroll_progress=1.0 if ok else self.vm.enroll_progress)
            self._add_log("Profile saved: your baseline was measured" if ok
                          else "Enrollment incomplete: the default baseline stays in use")

    def _on_vad(self, m: dict) -> None:
        self._hearing = bool(m.get("speaking"))
        self._orb()

    def _on_audio(self, m: dict) -> None:
        self._speaking = bool(m.get("speaking"))
        if self._speaking:
            self._thinking = False
        self._orb()

    def _on_chat(self, m: dict) -> None:
        role, final, text = m.get("role"), m.get("final"), m.get("text", "")
        if role == "user" and final:
            self._last_user = text
            self._thinking = True
            if self._episode is not None:
                self._episode.replies += 1
            self._add_log(f"Driver: {text}")
        elif role == "assistant" and not final:
            self._thinking = True
        elif role == "assistant" and final:
            self._thinking = False
            if text:
                self._add_log(("Companion: " if m.get("source") != "wake" else "Wake-up: ") + text)
        self._orb()

    def _on_stt(self, m: dict) -> None:
        self._stt = m.get("engine") or m.get("status") or self._stt
        self._system()

    def _on_llm(self, m: dict) -> None:
        self._llm_online = bool(m.get("online"))
        if self._llm_online:
            self._set(agent_error="")
        self._system()

    def _on_tts(self, m: dict) -> None:
        if m.get("kind") == "ready":
            self.tts_name = f"{m.get('engine')} ({m.get('sample_rate', 0) // 1000} kHz)"
            self._system()
        elif m.get("kind") == "error":
            self._add_log("No voice: " + str(m.get("error", ""))[:120])

    def _on_agent_error(self, m: dict) -> None:
        if m.get("error") == "vision_failed":
            self._add_log("The camera process keeps stopping")
            self._set(agent_error="Driver monitoring keeps stopping: please restart the app")
        if m.get("error") == "llm_unavailable":
            if not self.vm.agent_error:          # once, not on every retry
                self._add_log("LLM unavailable during an episode")
            self._set(agent_error="The language model is not running: nobody can talk to you right now")

    def _on_drowsiness(self, msg: dict) -> None:
        e = msg.get("event") or {}
        kind = e.get("type")
        label = {"yawn": "Yawning", "severe_drowsy": "Severe drowsiness"}
        if kind == "episode_started":
            self._episode = _Episode(e.get("episode_id", ""), e.get("cls", ""), e.get("cls", ""), self.clock())
            p = ((e.get("snapshot") or {}).get("probs") or {}).get(e.get("cls", ""))
            self._add_log(f"Episode started: {label.get(e.get('cls'), e.get('cls'))}" + (f" (p {p:.2f})" if p else ""))
        elif self._episode is None:
            return
        elif kind == "episode_escalated":
            self._episode.peak = e.get("cls", self._episode.peak)
            self._add_log(f"Escalated to {label.get(self._episode.peak, self._episode.peak)}")
        elif kind == "episode_confirmed":
            self._episode.decision = "confirmed by the companion"
            self._add_log("The companion confirmed the driver is drowsy")
        elif kind == "episode_ended":
            reason = e.get("reason", "")
            self._add_log({"dismissed": "Dismissed: the driver answered clearly (false alarm)",
                           "cleared": "Episode over: the driver looks alert again"}.get(reason, f"Episode ended ({reason})"))
            self._episode = None
        self._episode_text()
        self._orb()

    def _episode_text(self) -> None:
        ep = self._episode
        if ep is None:
            self._set(episode_active=False, episode_text="No episode.")
            return
        label = {"yawn": "Yawning", "severe_drowsy": "Severe drowsiness"}.get(ep.peak, ep.peak)
        secs = int(self.clock() - ep.started)
        replies = f"{ep.replies} repl{'y' if ep.replies == 1 else 'ies'} from the driver"
        text = f"{label} candidate for {secs} s. The companion is talking to the driver; {replies}."
        if ep.decision:
            text += f" {ep.decision[0].upper()}{ep.decision[1:]}."
        self._set(episode_active=True, episode_text=text)

    def _on_load(self, m: dict) -> None:
        self._set(animation_hz=float(m.get("animation_hz") or 0.0))

    def _on_metrics(self, m: dict) -> None:
        self._set(debug_lines=tuple(m.get("lines") or ()))

    # ------------------------------------------------------------------ periodic
    def tick(self) -> None:
        now = self.clock()
        if (self.vm.screen == "alignment" and self._in_position_since is not None
                and now - self._in_position_since >= AUTO_COCKPIT_S):
            self._set(screen="cockpit")
        if self._episode is not None:
            self._episode_text()

    def set_camera_live(self, live: bool) -> None:
        if live != self.vm.camera_live:
            self._set(camera_live=live)

    # ------------------------------------------------------------------ view -> backend
    def navigate(self, screen: str) -> None:
        if self._enrolling or screen not in ("cockpit", "monitoring", "alignment"):
            return
        self._set(screen=screen)

    def start_enrollment(self) -> None:
        self._enrolling = True
        self._set(screen="enrollment", enroll_progress=0.0, enroll_hint="Stand in front of the camera and look at it")
        self.port.start_enrollment()

    def cancel_enrollment(self) -> None:
        if self._enrolling:
            self._enrolling = False
            self.port.cancel_enrollment()
            self._set(screen="alignment")
            self._add_log("Enrollment cancelled")

    def cancel_speech(self) -> None:
        self.port.cancel_speech()

    def clear_memory(self) -> None:
        self.port.clear_memory()
        self._add_log("Long-term memory cleared")

    def toggle_debug(self) -> None:
        self._set(debug_visible=not self.vm.debug_visible)
