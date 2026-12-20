"""REST API integration tests (FastAPI TestClient)."""
import pytest
from fastapi.testclient import TestClient

from app import state
from app.main import app
from app.services.inference import ModelService


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["mediapipe_models_present"] is True
    assert isinstance(h["model_loaded"], bool)


def test_model_info_with_loaded_model(client, tiny_model_dir, monkeypatch):
    ms = ModelService(tiny_model_dir); ms.load()
    monkeypatch.setattr(state, "model_service", ms)
    info = client.get("/api/model/info").json()
    assert info["loaded"] and info["input_shape"] == [None, 30, 225] and len(info["classes"]) == 5
    g = client.get("/api/gestures").json()
    assert [x["display_name"] for x in g] == ["Hello", "Happy", "Loud", "Good Morning", "Thank You"]


def test_performance_returns_saved_reports_or_none(client):
    p = client.get("/api/model/performance").json()
    assert set(p) >= {"evaluation", "dataset_summary", "calibration", "test_results"}


def test_report_download_whitelist(client):
    assert client.get("/api/reports/..%2F..%2Fbackend%2Fapp%2Fconfig.py").status_code == 404
    assert client.get("/api/reports/secret.txt").status_code == 404


def test_cors_allows_only_local_frontend(client):
    ok = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = client.get("/api/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in bad.headers


def test_speech_endpoint_validates_input(client):
    assert client.post("/api/speech/speak", json={"text": ""}).status_code == 422


def test_local_camera_stream_requires_running_camera(client):
    assert client.get("/api/camera/local/stream").status_code == 409
