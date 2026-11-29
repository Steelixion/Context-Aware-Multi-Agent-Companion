"""The vision process's simulator and telemetry on the TCN pipeline (plumbing, not model quality:
the simulator feeds synthetic numbers, not a face)."""
import json

import numpy as np
import pytest

from app import settings
from app.drowsiness.pipeline import DrowsinessPipeline
from app.drowsiness.tcn import TcnModel
from app.drowsiness.window import Baseline
from app.vision.worker import SIM_MODES, SimSource, telemetry

S = settings.load()
needs_tcn = pytest.mark.skipif(not settings.resolve(S["tcn"]["model"]).is_file(), reason="TCN model not in models/tcn")


def drive(mode, seconds, seed=1):
    t = [0.0]
    sim = SimSource(seed=seed, clock=lambda: t[0])
    sim.set_mode(mode)
    m = TcnModel(settings.resolve(S["tcn"]["model"]), settings.resolve(S["tcn"]["meta"]))
    pipe = DrowsinessPipeline(m.meta, m.probs, Baseline.fallback(S["calibration"]), S, calibrated=False)
    out = []
    for _ in range(int(seconds * 15)):
        raw, _ = sim.read()
        r = pipe.step(raw, t[0])
        out.append(telemetry(r, raw, pipe, t[0], "sim", "", dict(state="not_calibrated")))
        t[0] += 1 / 15
    return out


@needs_tcn
@pytest.mark.parametrize("mode", [m for m in SIM_MODES if m != "no_face"])
def test_every_seated_simulator_scenario_reaches_the_model(mode):
    tel = drive(mode, 8)
    assert tel[-1]["position"]["state"] == "in_position"
    states = {x["state"] for x in tel[-30:]}
    assert states <= {"alert", "yawn", "severe_drowsy", "no_reliable_data"}
    last = tel[-1]
    assert last["probs"] is not None and sum(last["probs"].values()) == pytest.approx(1.0, abs=1e-3)
    assert json.loads(json.dumps(last)) == last                     # JSON-safe


@needs_tcn
def test_no_face_simulator_is_no_driver_and_never_inferred():
    tel = drive("no_face", 4)
    assert tel[-1]["state"] == "no_driver" and tel[-1]["probs"] is None and not tel[-1]["face_detected"]


def test_enrolling_simulator_faces_the_camera():
    sim = SimSource(seed=2, clock=lambda: 0.0)
    sim.frontal = True
    raw, _ = sim.read()
    assert abs(raw.face[2]) < 6 and abs(raw.face[4]) < 6           # turn and nod near 0
