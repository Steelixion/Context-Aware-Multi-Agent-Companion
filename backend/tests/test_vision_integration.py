"""Whole app, vision side: separate vision process -> bus -> runtime / SQLite / WebSocket.

The simulator only exercises the plumbing (it feeds synthetic numbers to the TCN); the camera test
runs MediaPipe on a real photo played as a video file."""
import time

import cv2
import pytest

from app import settings

from .conftest import ASSETS, needs_vision

CFG = settings.load()
needs_tcn = pytest.mark.skipif(not settings.resolve(CFG["tcn"]["model"]).is_file(), reason="TCN model not in models/tcn")
NEW_FIELDS = ("state", "position", "probs", "face_coverage", "features", "episode", "calibration")


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("DC_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DC_ENABLE_MIC", "0")
    monkeypatch.setenv("DC_ENABLE_SPEAKER", "0")
    monkeypatch.setenv("DC_LLM_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("DC_SYNC_INTERVAL", "3600")
    return monkeypatch


def app():
    from fastapi.testclient import TestClient

    from app.api.server import create_app
    from app.config import Config
    return TestClient(create_app(Config()))


def wait_for(ws, pred, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        msg = ws.receive_json()
        if pred(msg):
            return msg
    raise AssertionError("timed out")


@needs_tcn
def test_enrollment_lifecycle_and_telemetry_in_sim_mode(env):
    env.setenv("DC_VISION_MODE", "sim")
    with app() as client, client.websocket_connect("/ws") as ws:
        snap = ws.receive_json()
        assert snap["type"] == "snapshot" and snap["calibration"]["state"] == "not_calibrated"
        tel = wait_for(ws, lambda m: m["type"] == "telemetry", 20)["data"]
        assert all(k in tel for k in NEW_FIELDS) and tel["calibration"]["state"] == "not_calibrated"
        assert tel["calibration"]["face"] == "fallback"                    # fallback baseline until enrolled
        assert client.post("/api/calibrate").json() == {"ok": True}
        prog = wait_for(ws, lambda m: m["type"] == "calibration" and m["data"]["state"] == "enrolling"
                        and m["data"].get("progress", 0) > 0, 20)["data"]
        assert prog["hint"]
        done = wait_for(ws, lambda m: m["type"] == "calibration" and m["data"]["state"] == "calibrated", 30)["data"]
        assert done["stored"] and done["source"] == {"face": "enrolled", "pose": "enrolled"}
        stored = client.get("/api/calibration").json()
        assert stored["state"] == "calibrated"
        tel = wait_for(ws, lambda m: m["type"] == "telemetry" and m["data"]["position"]["state"] == "in_position", 20)
        assert tel["data"]["calibration"]["state"] == "calibrated"
        ws.send_text("not json")                      # malformed input must not drop the socket
        ws.send_json(["also", "not", "an", "object"])
        assert wait_for(ws, lambda m: m["type"] == "telemetry", 5)


@needs_tcn
def test_stored_baseline_is_used_from_the_first_frame_after_restart(env):
    env.setenv("DC_VISION_MODE", "sim")
    with app() as client, client.websocket_connect("/ws") as ws:
        ws.receive_json()
        client.post("/api/calibrate")
        wait_for(ws, lambda m: m["type"] == "calibration" and m["data"]["state"] == "calibrated", 40)
    with app() as client, client.websocket_connect("/ws") as ws:
        snap = ws.receive_json()
        assert snap["calibration"]["stored"] and snap["calibration"]["state"] == "calibrated"
        first = wait_for(ws, lambda m: m["type"] == "telemetry", 15)["data"]
        assert first["calibration"]["state"] == "calibrated" and first["calibration"]["face"] == "enrolled"
        assert len(client.get("/api/history").json()["records"]) == 2


@needs_tcn
@needs_vision
def test_camera_mode_runs_mediapipe_and_enrolls_from_a_photo(env, tmp_path):
    # a 4:3 camera's view of the photo: the head and shoulders, not the whole portrait
    im = cv2.resize(cv2.imread(str(ASSETS / "business-person.png")), (640, 906))[:480]
    path = str(tmp_path / "drive.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15, (640, 480))
    for _ in range(30):
        out.write(im)
    out.release()
    env.setenv("DC_VISION_MODE", "camera")
    env.setenv("DC_VIDEO_FILE", path)
    with app() as client, client.websocket_connect("/ws") as ws:
        ws.receive_json()
        tel = wait_for(ws, lambda m: m["type"] == "telemetry" and m["data"]["face_detected"], 60)["data"]
        assert tel["source"] == "camera" and tel["raw"]["ear"] > 0 and tel["posture"]["visible"]
        assert wait_for(ws, lambda m: m["type"] == "frame", 10)["data"][:4] == "/9j/"    # base64 JPEG
        client.post("/api/calibrate")
        ev = wait_for(ws, lambda m: m["type"] == "calibration" and m["data"]["state"] in ("calibrated", "failed"), 60)
        assert ev["data"]["state"] == "calibrated" and ev["data"]["source"]["face"] == "enrolled"
        prof = client.get("/api/calibration").json()
        assert prof["state"] == "calibrated"
