"""TCN wrapper, thresholds, the 2-of-3 gate, episodes, the driver-position check and the pipeline."""
import copy
import json

import numpy as np
import pytest

from app import settings
from app.drowsiness.features import RawFrame
from app.drowsiness.gate import AgreementGate, EpisodeTracker
from app.drowsiness.pipeline import NO_RELIABLE_DATA, WARMING_UP, DrowsinessPipeline
from app.drowsiness.readiness import IN_POSITION, NO_DRIVER, NOT_IN_POSITION, SETTLING, Readiness
from app.drowsiness.tcn import NO_DATA, TcnMeta, TcnModel, classify, softmax
from app.drowsiness.window import Baseline

CFG = settings.load()
META_PATH = settings.resolve(CFG["tcn"]["meta"])
MODEL_PATH = settings.resolve(CFG["tcn"]["model"])
needs_tcn = pytest.mark.skipif(not MODEL_PATH.is_file(), reason="TCN model not in models/tcn")
DT = 1 / 15

META_DICT = dict(window_frames=45, fps=15,
                 features=["ear_norm", "mar_rel", "pitch", "yaw", "roll", "gaze_h", "gaze_v", "face_mask",
                           "tilt", "lean", "head_h", "pose_mask"],
                 classes=["alert", "yawn", "severe_drowsy"],
                 norm_mean=[0.0] * 12, norm_std=[1.0] * 12,
                 thresholds={"severe_drowsy": 0.375, "yawn": 0.35})


def meta(tmp_path, **over):
    p = tmp_path / "m.json"
    p.write_text(json.dumps(META_DICT | over))
    return TcnMeta.load(p)


# ---------------------------------------------------------------- meta, softmax, thresholds
def test_meta_is_validated(tmp_path):
    assert meta(tmp_path).classes == ("alert", "yawn", "severe_drowsy")
    with pytest.raises(ValueError, match="feature order"):
        meta(tmp_path, features=list(reversed(META_DICT["features"])))
    bad = list(META_DICT["norm_std"]); bad[7] = 2.0
    with pytest.raises(ValueError, match="mask"):
        meta(tmp_path, norm_std=bad)


def test_softmax_is_stable_and_sums_to_one():
    p = softmax(np.array([1000.0, 999.0, -1000.0]))
    assert p.sum() == pytest.approx(1.0) and np.all(np.isfinite(p)) and p[0] > p[1] > p[2]


@pytest.mark.parametrize("probs, expected", [
    ([0.60, 0.30, 0.10], "alert"),          # yawn below its threshold
    ([0.55, 0.35, 0.10], "yawn"),           # exactly at the yawn threshold
    ([0.20, 0.40, 0.40], "severe_drowsy"),  # drowsy overrides yawn
    ([0.62, 0.00, 0.38], "severe_drowsy"),  # thresholds, not argmax: alert is the largest
    ([0.40, 0.25, 0.35], "alert"),          # argmax-free: neither threshold reached
])
def test_thresholds_not_argmax(tmp_path, probs, expected):
    m = meta(tmp_path)
    assert m.classes[classify(np.array(probs, np.float32), m)] == expected


@needs_tcn
def test_real_model_loads_from_meta_and_checksum():
    m = TcnModel(MODEL_PATH, META_PATH, CFG["tcn"]["sha256"])
    p = m.probs(np.zeros((45, 12), np.float32))
    assert p.shape == (3,) and p.sum() == pytest.approx(1.0, abs=1e-5)
    with pytest.raises(ValueError, match="checksum"):
        TcnModel(MODEL_PATH, META_PATH, "0" * 64)


# ---------------------------------------------------------------- gate
def test_gate_needs_two_of_last_three():
    g = AgreementGate(3, 2, {1: 1, 2: 2})
    assert g.push(2) is None                # 1 of 1
    assert g.push(0) is None                # 1 of 2
    assert g.push(2) == 2                   # 2 of 3
    assert g.push(0) is None                # window now [0, 2, 0]
    assert g.push(1) is None                # [2, 0, 1]
    assert g.push(1) == 1                   # [0, 1, 1]


def test_gate_no_data_never_agrees_and_alert_is_never_gated():
    g = AgreementGate(3, 2, {1: 1, 2: 2})
    assert [g.push(c) for c in (NO_DATA, NO_DATA, 0, 0, 0)] == [None] * 5
    assert [g.push(c) for c in (2, NO_DATA, NO_DATA)] == [None, None, None]


def test_gate_is_configurable_and_prefers_the_more_severe_class():
    g = AgreementGate(5, 2, {1: 1, 2: 2})
    for c in (1, 1, 2):
        g.push(c)
    assert g.push(2) == 2                   # both reach 2 of 5 -> the more severe one
    with pytest.raises(ValueError):
        AgreementGate(3, 4, {1: 1})


# ---------------------------------------------------------------- episodes
GCFG = dict(window=3, agree=2, classes=["yawn", "severe_drowsy"], clear_s=10.0, update_interval_s=2.0,
            cooldown_s={"yawn": 60.0, "severe_drowsy": 20.0},
            dismiss_cooldown_s={"yawn": 120.0, "severe_drowsy": 45.0})
SEV = {"yawn": 1, "severe_drowsy": 2}


def run(tr, t0, seconds, agreed=None, observed=True, out="alert"):
    events, t = [], t0
    while t < t0 + seconds - 1e-9:
        events += tr.step(t, observed=observed, agreed=agreed, output=out)
        t += DT
    return events, t


def kinds(events):
    return [e["type"] for e in events]


def test_one_episode_per_sustained_condition_with_updates_and_clearing():
    tr = EpisodeTracker(GCFG, SEV)
    ev, t = run(tr, 0.0, 6.0, agreed="severe_drowsy", out="severe_drowsy")
    assert kinds(ev).count("episode_started") == 1          # 90 agreements -> one event
    assert kinds(ev).count("episode_update") == 2            # every 2 s
    ev, t = run(tr, t, 10.2, agreed=None)                    # 10 s of observed alert -> cleared
    assert kinds(ev)[-1] == "episode_ended" and ev[-1]["reason"] == "cleared"
    assert not tr.active


def test_no_data_time_does_not_clear_an_episode():
    tr = EpisodeTracker(GCFG, SEV)
    _, t = run(tr, 0.0, 1.0, agreed="yawn", out="yawn")
    ev, t = run(tr, t, 30.0, agreed=None, observed=False, out="no_reliable_data")
    assert tr.active and "episode_ended" not in kinds(ev)


def test_escalation_stays_in_the_same_episode():
    tr = EpisodeTracker(GCFG, SEV)
    ev1, t = run(tr, 0.0, 1.0, agreed="yawn", out="yawn")
    ev2, t = run(tr, t, 1.0, agreed="severe_drowsy", out="severe_drowsy")
    assert kinds(ev2).count("episode_escalated") == 1 and "episode_started" not in kinds(ev2)
    assert ev2[0]["episode_id"] == ev1[0]["episode_id"]


def test_cooldown_after_an_episode_but_more_severe_class_is_not_blocked():
    tr = EpisodeTracker(GCFG, SEV)
    _, t = run(tr, 0.0, 1.0, agreed="yawn", out="yawn")
    _, t = run(tr, t, 10.5)                                  # cleared at ~11 s
    ev, t2 = run(tr, t, 5.0, agreed="yawn", out="yawn")      # within the 60 s yawn cooldown
    assert ev == []
    ev, _ = run(tr, t2, 1.0, agreed="severe_drowsy", out="severe_drowsy")
    assert kinds(ev)[0] == "episode_started" and ev[0]["cls"] == "severe_drowsy"


def test_dismissal_ends_the_episode_with_the_longer_cooldown():
    tr = EpisodeTracker(GCFG, SEV)
    _, t = run(tr, 0.0, 1.0, agreed="severe_drowsy", out="severe_drowsy")
    e = tr.dismiss(t)
    assert e["reason"] == "dismissed" and not tr.active
    assert tr.cooldown_until["severe_drowsy"] == pytest.approx(t + 45.0)
    assert tr.cooldown_until["yawn"] == pytest.approx(t + 120.0)
    assert run(tr, t, 40.0, agreed="severe_drowsy")[0] == []
    assert kinds(run(tr, t + 46.0, 0.2, agreed="severe_drowsy", out="severe_drowsy")[0]) == ["episode_started"]


# ---------------------------------------------------------------- driver-position check
def seated(t, nose_y=0.40, mid_y=0.75, width=0.40, face=True):
    """A synthetic seated driver (normalized landmarks); MediaPipe's left shoulder is image right."""
    pose = np.zeros((33, 4), np.float32)
    pose[[0, 11, 12], 3] = 0.95
    pose[0, :2] = (0.5, nose_y)
    pose[11, :2] = (0.5 + width / 2, mid_y)
    pose[12, :2] = (0.5 - width / 2, mid_y)
    from app.drowsiness.features import posture_features
    pts = None
    if face:
        pts = np.zeros((478, 3), np.float32)
        pts[:, 0] = np.linspace(0.40, 0.60, 478)
        pts[:, 1] = np.linspace(nose_y - 0.12, nose_y + 0.12, 478)
    f = RawFrame(face=np.ones(7, np.float32) if face else None, pose=posture_features(pose),
                 face_pts=pts, face_rotation=np.eye(3) if face else None, pose_pts=pose)
    return f


def drive(r, frames):
    """Feed frames at 15 Hz, continuing the clock across calls."""
    states, t = [], getattr(r, "_test_clock", 0.0)
    for f in frames:
        states.append(r.update(f(t), t).state)
        t += DT
    r._test_clock = t
    return states


def test_position_needs_to_hold_before_in_position():
    r = Readiness(CFG["readiness"])
    s = drive(r, [seated] * 45)
    assert s[0] in (SETTLING, NOT_IN_POSITION) and s[-1] == IN_POSITION
    assert s.index(IN_POSITION) == pytest.approx(round(CFG["readiness"]["enter_s"] * 15), abs=2)


def test_standing_up_leaves_position_within_half_a_second():
    """Standing up: the shoulders rise ~1.1 shoulder widths per second (assumed: 1-2 w/s; to be
    confirmed on real recordings). The seated golden drivers stay under the 0.6 w/s limit 99.8 % of
    the time (docs/reports/phase1_installation_estimates.json)."""
    r = Readiness(CFG["readiness"])
    drive(r, [seated] * 45)
    rise = [lambda t, k=k: seated(t, nose_y=0.40 - 0.04 * k, mid_y=0.75 - 0.04 * k) for k in range(15)]
    s = drive(r, rise)
    assert NOT_IN_POSITION in s[:9]                         # out within 0.6 s of starting to rise
    assert IN_POSITION not in s[9:]
    assert "moving" in r.state.reasons or "shoulders too high (standing?)" in r.state.reasons


def test_sitting_down_needs_two_still_seconds_before_anything_is_inferred():
    r = Readiness(CFG["readiness"])
    sit = [lambda t, k=k: seated(t, nose_y=0.10 + 0.02 * k, mid_y=0.45 + 0.02 * k) for k in range(15)]
    s = drive(r, sit) + drive(r, [seated] * 40)
    first_in = s.index(IN_POSITION)
    assert first_in >= 15 + int(CFG["readiness"]["enter_s"] * 15) - 2   # only after settling


def test_head_drop_does_not_leave_position():
    """Drowsy head drop: face lost and nose lower, shoulders still -> still in position."""
    r = Readiness(CFG["readiness"])
    drive(r, [seated] * 45)
    s = drive(r, [lambda t: seated(t, nose_y=0.52, face=False)] * 60)
    assert set(s) == {IN_POSITION}


def test_slumping_and_nodding_off_does_not_leave_position():
    """A driver falling asleep: shoulders sink slowly, the nose drops almost to the shoulder line
    (head_h far below the entry range) and the face is lost. Still in position, so still monitored."""
    r = Readiness(CFG["readiness"])
    drive(r, [seated] * 45)
    slump = [lambda t, k=k: seated(t, nose_y=0.40 + 0.0055 * k, mid_y=0.75 + 0.002 * k, face=k < 30)
             for k in range(90)]                                            # 6 s
    s = drive(r, slump)
    assert set(s) == {IN_POSITION}
    assert seated(0, nose_y=0.89, mid_y=0.928).pose[2] < CFG["readiness"]["head_h_range"][0]


def test_nobody_in_front_of_the_camera():
    r = Readiness(CFG["readiness"])
    s = drive(r, [lambda t: RawFrame()] * 30)
    assert s[-1] == NO_DRIVER


# ---------------------------------------------------------------- pipeline
def pipeline_cfg(**gate):
    c = copy.deepcopy(CFG)
    c["gate"].update(gate)
    return c


def fake_predict(seq_probs):
    it = iter(seq_probs)
    return lambda window: np.asarray(next(it), np.float32)


def test_pipeline_warms_up_then_gates_and_never_infers_out_of_position(tmp_path):
    m = meta(tmp_path)
    calls = []
    probs = [[0.1, 0.1, 0.8]] * 200

    def predict(w):
        calls.append(w.shape)
        return np.asarray(probs[len(calls) - 1], np.float32)

    p = DrowsinessPipeline(m, predict, Baseline.fallback(CFG["calibration"]), pipeline_cfg())
    t, states, events = 0.0, [], []
    for _ in range(30):                                     # standing: nothing runs
        states.append(p.step(RawFrame(), t).state)
        t += DT
    assert calls == [] and states[-1] == NO_DRIVER
    for _ in range(150):                                    # enter (2 s) + window (3 s) + gate + delay
        r = p.step(seated(t), t)
        states.append(r.state)
        events += r.events
        t += DT
    assert WARMING_UP in states and calls and all(s == (45, 12) for s in calls)
    started = [e for e in events if e["type"] == "episode_started"]
    assert len(started) == 1 and started[0]["cls"] == "severe_drowsy"
    snap = started[0]["snapshot"]
    assert snap["probs"]["severe_drowsy"] == pytest.approx(0.8) and snap["calibration"]["face"] == "fallback"


def test_low_face_coverage_is_no_reliable_data_not_alert(tmp_path):
    m = meta(tmp_path)
    calls = []
    p = DrowsinessPipeline(m, lambda w: calls.append(1) or np.array([1, 0, 0], np.float32),
                           Baseline.fallback(CFG["calibration"]), pipeline_cfg())
    t, out = 0.0, []
    for i in range(120):                                    # face visible 1 frame in 5 (< 30 %)
        r = p.step(seated(t, face=(i % 5 == 0)) if i >= 40 else seated(t), t)
        out.append(r.state)
        t += DT
    assert NO_RELIABLE_DATA in out[-20:] and calls                    # face lost long enough -> no inference
    assert out[-1] == NO_RELIABLE_DATA


def test_new_baseline_restarts_the_window(tmp_path):
    m = meta(tmp_path)
    p = DrowsinessPipeline(m, lambda w: np.array([1, 0, 0], np.float32), Baseline.fallback(CFG["calibration"]),
                           pipeline_cfg())
    t = 0.0
    for _ in range(90):
        p.step(seated(t), t)
        t += DT
    assert p.window.full
    p.set_baseline(Baseline.fallback(CFG["calibration"]))
    assert len(p.window.frames) == 0


def test_model_outputs_while_standing_up_never_open_an_episode(tmp_path):
    """The model says severe_drowsy from the moment the driver starts to stand up: the confirmation
    delay discards those outputs because the driver left the position."""
    m = meta(tmp_path)
    standing = [False]
    p = DrowsinessPipeline(m, lambda w: np.array([0.05, 0.05, 0.9] if standing[0] else [0.9, 0.05, 0.05], np.float32),
                           Baseline.fallback(CFG["calibration"]), pipeline_cfg())
    t, events = 0.0, []
    for _ in range(120):                                     # seated and alert, window full
        events += p.step(seated(t), t).events
        t += DT
    standing[0] = True
    for k in range(30):
        events += p.step(seated(t, nose_y=0.40 - 0.04 * k, mid_y=0.75 - 0.04 * k), t).events
        t += DT
    assert [e for e in events if e["type"] == "episode_started"] == []


def test_confirmation_delay_postpones_but_keeps_real_episodes(tmp_path):
    m = meta(tmp_path)
    p = DrowsinessPipeline(m, lambda w: np.array([0.05, 0.05, 0.9], np.float32),
                           Baseline.fallback(CFG["calibration"]), pipeline_cfg())
    t, first_agree, started = 0.0, None, None
    for _ in range(150):
        r = p.step(seated(t), t)
        if r.agreed and first_agree is None:
            first_agree = t
        for e in r.events:
            if e["type"] == "episode_started" and started is None:
                started = t
                assert e["ts"] == pytest.approx(first_agree) and e["emitted_at"] == pytest.approx(t)
        t += DT
    assert started is not None and started - first_agree == pytest.approx(CFG["readiness"]["confirm_delay_s"], abs=DT)
