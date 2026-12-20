"""Shared pytest fixtures. Run all tests from the project root:  .venv\Scripts\python.exe -m pytest"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ASSETS = Path(__file__).parent / "assets"


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    """A tiny UNTRAINED model with the real input/output contract (for mechanics tests only)."""
    import keras
    from ml.model import build_small_lstm
    from ml.preprocessing import PreprocessingConfig
    d = tmp_path_factory.mktemp("model")
    cfg = PreprocessingConfig(window_seconds=1.0)
    keras.utils.set_random_seed(0)
    m = build_small_lstm(cfg.sequence_length, cfg.features_per_frame, 5)
    m.save(d / "isl_model.keras")
    names = ["Hello", "Happy", "Loud", "Good Morning", "Thank You"]
    (d / "labels.json").write_text(json.dumps({"classes": [
        {"index": i, "id": n.lower().replace(" ", "_"), "official_label": n, "category": "x", "display_name": n}
        for i, n in enumerate(names)]}))
    (d / "preprocessing.json").write_text(json.dumps(cfg.to_dict()))
    return d


def make_frame_landmarks(hands=None, pose=True, w=640, h=480, ts=0.0):
    from ml.preprocessing import FrameLandmarks
    p = None
    if pose:
        p = np.zeros((33, 4), np.float32)
        p[:, 3] = 1.0
        p[:, 0] = 0.5
        p[:, 1] = 0.6
        p[11, :2] = [0.6, 0.5]   # left shoulder (image right)
        p[12, :2] = [0.4, 0.5]
    return FrameLandmarks(timestamp_ms=ts, image_width=w, image_height=h, hands=hands or {}, pose=p)
