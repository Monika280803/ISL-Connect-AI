"""WebSocket protocol tests through the real FastAPI app (real MediaPipe on real photos)."""
import asyncio
import json
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import state
from app.main import app
from app.services.inference import ModelService
from app.routes.recognition import recognition_ws
from tests.conftest import ASSETS


def frame_msg(img, fid, ts, quality=80):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return struct.pack("<Id", fid, ts) + buf.tobytes()


@pytest.fixture
def client():
    with TestClient(app, headers={"origin": "http://localhost:5173"}) as c:
        yield c


def test_rejects_untrusted_websocket_origin():
    with TestClient(app) as c:
        with pytest.raises(WebSocketDisconnect) as exc:
            with c.websocket_connect("/ws/recognition", headers={"origin": "https://untrusted.example"}):
                pass
    assert exc.value.code == 1008


def test_accepts_production_vercel_origin(client):
    with client.websocket_connect(
        "/ws/recognition", headers={"origin": "https://isl-connect-ai.vercel.app"}
    ) as ws:
        assert ws.receive_json()["type"] == "ready"


@pytest.fixture
def loaded_model(tiny_model_dir, monkeypatch):
    ms = ModelService(tiny_model_dir); ms.load()
    monkeypatch.setattr(state, "model_service", ms)
    return ms


def test_ready_and_landmarks_without_model(client, monkeypatch):
    monkeypatch.setattr(state, "model_service", ModelService(ASSETS / "nope"))
    state.model_service.load()
    img = cv2.imread(str(ASSETS / "woman_hands.jpg"))
    with client.websocket_connect("/ws/recognition") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["model_loaded"] is False
        r = None
        for i in range(3):   # VIDEO-mode tracking: a few frames
            ws.send_bytes(frame_msg(img, i + 1, 1000.0 + 66 * i))
            r = ws.receive_json()
        assert r["type"] == "result" and r["frame_id"] == 3
        assert r["hands_detected"] == 2 and r["pose_detected"]
        assert len(r["hands"][0]["points"]) == 21 and len(r["pose"]) == 33
        assert r["rejection_reason"] == "model_not_loaded"   # camera/landmarks work without a model


def test_invalid_frames_keep_connection_open(client):
    with client.websocket_connect("/ws/recognition") as ws:
        ws.receive_json()
        ws.send_bytes(b"short")
        assert ws.receive_json()["type"] == "error"
        ws.send_bytes(struct.pack("<Id", 1, 5.0) + b"not a jpeg at all")
        assert "decoded" in ws.receive_json()["message"]
        ws.send_bytes(struct.pack("<Id", 1, 5.0) + b"\0" * 1_000_100)
        assert "larger" in ws.receive_json()["message"]
        ws.send_text("{bad json")
        assert ws.receive_json()["type"] == "error"
        ws.send_text(json.dumps({"type": "ping"}))
        assert ws.receive_json()["type"] == "pong"
        ws.send_text(json.dumps({"type": "reset"}))
        assert ws.receive_json()["type"] == "reset_done"


def test_disconnect_during_ready_releases_session(client, loaded_model):
    class DisconnectDuringReady:
        headers = {"origin": "http://localhost:5173"}

        async def accept(self):
            pass

        async def send_json(self, message):
            raise OSError("client disconnected before ready")

    before = state.sessions.count
    asyncio.run(recognition_ws(DisconnectDuringReady()))
    assert state.sessions.count == before


def test_full_pipeline_with_model(client, loaded_model):
    """Real photo -> MediaPipe -> shared features -> buffer -> (untrained) LSTM -> decision fields."""
    img = cv2.imread(str(ASSETS / "woman_hands.jpg"))
    with client.websocket_connect("/ws/recognition") as ws:
        assert ws.receive_json()["model_loaded"] is True
        results = []
        for i in range(25):  # 25 frames x 100 ms = 2.4 s > window (1 s in the test model)
            ws.send_bytes(frame_msg(img, i + 1, 100.0 * i))
            results.append(ws.receive_json())
        assert results[0]["rejection_reason"] == "buffer_filling"
        ran = [r for r in results if r["ran_model"]]
        assert ran, "model never ran"
        r = ran[-1]
        assert r["raw_prediction"] in ["Hello", "Happy", "Loud", "Good Morning", "Thank You"]
        assert len(r["top3"]) == 3 and 0 <= r["confidence"] <= 1
        assert r["rejection_reason"] in (None, "low_confidence", "unstable", "holding_same_sign", "cooldown")
        last = results[-1]
        assert last["frames_processed"] == 25 and last["frames_dropped"] == 0 and last["expected_sequence_length"] == 30


def test_reference_video_runs_trained_inference_and_releases_session(client, monkeypatch):
    """A shipped reference clip exercises the deployed model through the real WS protocol."""
    project_root = Path(__file__).resolve().parents[1]
    model = ModelService(project_root / "models" / "trained")
    assert model.load(), model.error
    monkeypatch.setattr(state, "model_service", model)

    video_path = project_root / "gesture_practice" / "videos" / "hello.mp4"
    capture = cv2.VideoCapture(str(video_path))
    assert capture.isOpened(), f"could not open local reference video: {video_path}"
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    sample_every = max(1, round(fps / 12))
    frame_id = 0
    results = []
    sessions_before = state.sessions.count

    try:
        with client.websocket_connect("/ws/recognition") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready" and ready["model_loaded"] is True
            assert state.sessions.count == sessions_before + 1

            source_index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if source_index % sample_every:
                    source_index += 1
                    continue
                height, width = frame.shape[:2]
                if width > 640:
                    frame = cv2.resize(frame, (640, round(height * 640 / width)))
                frame_id += 1
                timestamp_ms = source_index * 1000.0 / fps
                ws.send_bytes(frame_msg(frame, frame_id, timestamp_ms))
                result = ws.receive_json()
                assert result["type"] == "result", result
                results.append(result)
                source_index += 1
    finally:
        capture.release()

    assert any(r["hands_detected"] > 0 and r["pose_detected"] for r in results)
    inferred = [r for r in results if r["ran_model"]]
    assert inferred, "the trained model did not run on the reference video"
    assert inferred[-1]["raw_prediction"] in model.display_names
    assert state.sessions.count == sessions_before
