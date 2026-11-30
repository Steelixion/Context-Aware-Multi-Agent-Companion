"""The UI's logic without a window: backend messages -> ViewModel, UI actions -> backend commands."""
import pytest

from app.ui.frames import MODE_ANNOTATED, MODE_NONE, MODE_RAW, FrameChannel
from app.ui.presenter import POSITION_HINTS, Presenter


class Port:
    def __init__(self):
        self.calls = []

    def start_enrollment(self):
        self.calls.append("enroll")

    def cancel_enrollment(self):
        self.calls.append("cancel_enroll")

    def cancel_speech(self):
        self.calls.append("cancel_speech")

    def clear_memory(self):
        self.calls.append("clear_memory")


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(enrolled=True):
    port, clock = Port(), Clock()
    p = Presenter(port, clock=clock, renderer="winit-skia (GPU)", tts_name="pocket-tts", llm_name="gemma")
    p.start(dict(state="calibrated" if enrolled else "not_calibrated", source={"face": "enrolled"}), True, "listening")
    return p, port, clock


def tel(position="in_position", reasons=(), state="alert", probs=None, face=True, pose=True, feats=None):
    return dict(position=dict(state=position, reasons=list(reasons)), state=state, face_detected=face, pose_detected=pose,
                probs=probs or {"alert": 0.9, "yawn": 0.05, "severe_drowsy": 0.05}, features=feats or {}, source="camera")


def test_first_start_without_a_profile_asks_the_driver_to_enroll():
    p, port, _ = make(enrolled=False)
    assert p.vm.screen == "enrollment" and port.calls == ["enroll"]
    assert "Stand in front of the camera" in p.vm.enroll_hint
    p.handle("calibration", dict(state="enrolling", progress=0.4, hint="Hold still"))
    assert p.vm.enroll_progress == pytest.approx(0.4) and p.vm.enroll_hint == "Hold still"
    p.navigate("cockpit")                                     # no navigating away mid-enrollment
    assert p.vm.screen == "enrollment"
    p.handle("calibration", dict(state="calibrated", source={"face": "enrolled", "pose": "enrolled"}))
    assert p.vm.screen == "alignment" and p.vm.enrolled and "enrolled profile" in p.vm.calibration_text


def test_enrolled_driver_goes_to_the_cockpit_once_seated():
    p, _, clock = make()
    assert p.vm.screen == "alignment"
    p.handle("telemetry", tel(position="not_in_position", reasons=["shoulders too high (standing?)"]))
    assert p.vm.position_hint == "Please sit down in the driver's seat"
    p.handle("telemetry", tel())
    p.tick()
    assert p.vm.screen == "alignment"                        # not yet 1.5 s
    clock.t += 1.6
    p.handle("telemetry", tel())
    p.tick()
    assert p.vm.screen == "cockpit"
    p.handle("telemetry", tel(position="not_in_position", reasons=["moving"]))
    p.tick()
    assert p.vm.screen == "cockpit" and p.vm.position_hint == POSITION_HINTS["moving"]   # no screen jump while driving


def test_never_shows_the_old_confusing_copy():
    for hint in POSITION_HINTS.values():
        assert "natural driving posture" not in hint and "look straight ahead" not in hint.lower()


def test_orb_states_and_live_transcript():
    p, _, _ = make()
    assert p.vm.orb_state == "idle" and p.vm.transcript == ""             # idle: no status text
    p.handle("vad", dict(speaking=True))
    assert p.vm.orb_state == "listening"
    p.handle("vad", dict(speaking=False))
    p.handle("chat", dict(role="user", final=True, text="Navigate to the nearest coffee shop"))
    assert p.vm.orb_state == "thinking" and p.vm.transcript == "Navigate to the nearest coffee shop"
    p.handle("chat", dict(role="assistant", final=False, text=""))
    p.handle("audio", dict(speaking=True))
    assert p.vm.orb_state == "speaking" and p.vm.transcript == ""
    p.handle("audio", dict(speaking=False))
    p.handle("chat", dict(role="assistant", final=True, text="Turning left in 200 m."))
    assert p.vm.orb_state == "idle"


def test_an_episode_turns_the_orb_to_alert_and_is_logged():
    p, _, clock = make()
    p.handle("drowsiness", dict(event=dict(type="episode_started", episode_id="e", cls="severe_drowsy",
                                           snapshot=dict(probs={"severe_drowsy": 0.81}))))
    assert p.vm.orb_state == "alert" and p.vm.episode_active
    p.handle("audio", dict(speaking=True))
    assert p.vm.orb_state == "alert"                                     # the episode wins
    p.handle("chat", dict(role="user", final=True, text="uh what"))
    clock.t += 12
    p.tick()
    assert "12 s" in p.vm.episode_text and "1 reply" in p.vm.episode_text
    p.handle("drowsiness", dict(event=dict(type="episode_ended", episode_id="e", reason="dismissed")))
    assert not p.vm.episode_active and p.vm.orb_state == "speaking"
    texts = [t for _, t in p.vm.log]
    assert texts[0].startswith("Dismissed") and any("Episode started" in t and "0.81" in t for t in texts)


def test_monitoring_values_and_camera_modes():
    p, _, _ = make()
    feats = dict(ear_norm=0.62, mar_rel=0.01, pitch=-2.1, yaw=0.4, roll=-14.8, gaze_h=0.02, gaze_v=0.11,
                 face_mask=1.0, tilt=1.2, lean=-0.03, head_h=-0.08, pose_mask=1.0)
    p.handle("telemetry", tel(state="severe_drowsy", probs={"alert": 0.18, "yawn": 0.07, "severe_drowsy": 0.75}, feats=feats))
    assert p.vm.visual_state == "Severe drowsiness" and p.vm.p_severe == pytest.approx(0.75)
    assert len(p.vm.features_left) == 6 and p.vm.features_left[4] == ("head nod", "-14.80")
    assert p.vm.features_right[1] == ("face found", "1")
    assert p.camera_mode() == MODE_RAW                                   # alignment shows the plain camera
    p.navigate("monitoring")
    assert p.camera_mode() == MODE_ANNOTATED
    p.navigate("cockpit")
    assert p.camera_mode() == MODE_NONE                                  # cockpit: no preview work at all


def test_actions_reach_the_backend():
    p, port, _ = make()
    p.cancel_speech()
    p.clear_memory()
    p.start_enrollment()
    assert p.vm.screen == "enrollment"
    p.cancel_enrollment()
    assert port.calls == ["cancel_speech", "clear_memory", "enroll", "cancel_enroll"] and p.vm.screen == "alignment"
    p.toggle_debug()
    assert p.vm.debug_visible
    p.handle("metrics", dict(lines=["budget: 12 CPUs"]))
    assert p.vm.debug_lines == ("budget: 12 CPUs",)


def test_llm_errors_are_shown_until_it_is_back():
    p, _, _ = make()
    p.handle("agent_error", dict(error="llm_unavailable"))
    p.handle("agent_error", dict(error="llm_unavailable"))                # retries: logged once
    assert "not running" in p.vm.agent_error
    assert [t for _, t in p.vm.log].count("LLM unavailable during an episode") == 1
    p.handle("llm", dict(online=True))
    assert p.vm.agent_error == "" and "online" in p.vm.system_text


def test_frame_channel_publishes_and_detects_overwrites():
    import numpy as np
    w = FrameChannel(8, 6, create=True)
    r = FrameChannel(8, 6, name=w.name)
    try:
        assert r.read(0) == (0, None)                                    # nothing published yet
        r.want(MODE_RAW)
        assert w.wanted() == MODE_RAW
        w.write(np.full((6, 8, 3), 7, np.uint8))
        seq, arr = r.read(0)
        assert seq == 1 and arr[0, 0, 0] == 7 and r.still_valid(seq)
        assert r.read(seq) == (seq, None)                                # no new frame
        w.write(np.full((6, 8, 3), 9, np.uint8))
        w.write(np.full((6, 8, 3), 11, np.uint8))
        assert not r.still_valid(seq)                                    # two writes: the old view may be stale
        seq, arr = r.read(seq)
        assert arr[0, 0, 0] == 11
    finally:
        r.close()
        w.close()


def test_list_models_are_updated_in_place():
    """Replacing a model lets Slint release it on the backend thread; the same object is reused."""
    slint = pytest.importorskip("slint")
    from app.ui.view import fill_model
    model = slint.ListModel([])
    for rows in (["a", "b", "c"], ["a", "x"], [], ["q", "r", "s", "t"]):
        fill_model(model, rows)
        assert [model[i] for i in range(len(model))] == rows
