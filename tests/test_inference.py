import json
import shutil

import numpy as np
import pytest

from app.services.inference import ModelService


def test_loads_and_verifies(tiny_model_dir):
    ms = ModelService(tiny_model_dir)
    assert ms.load() and ms.loaded and ms.error is None
    info = ms.info()
    assert info["input_shape"] == [None, 30, 225] and info["output_shape"] == [None, 5]
    p = ms.predict(np.zeros((30, 225), np.float32))
    assert p.shape == (5,) and abs(p.sum() - 1) < 1e-4


def test_missing_model_is_reported_not_raised(tmp_path):
    ms = ModelService(tmp_path)
    assert ms.load() is False and "isl_model.keras" in ms.error
    with pytest.raises(RuntimeError):
        ms.predict(np.zeros((30, 225), np.float32))


def test_label_count_mismatch_detected(tiny_model_dir, tmp_path):
    d = tmp_path / "m"
    shutil.copytree(tiny_model_dir, d)
    labels = json.loads((d / "labels.json").read_text())
    labels["classes"] = labels["classes"][:4]
    (d / "labels.json").write_text(json.dumps(labels))
    ms = ModelService(d)
    assert ms.load() is False and "4" in ms.error


def test_sequence_length_mismatch_detected(tiny_model_dir, tmp_path):
    d = tmp_path / "m"
    shutil.copytree(tiny_model_dir, d)
    cfg = json.loads((d / "preprocessing.json").read_text())
    cfg["sequence_length"] = 40
    (d / "preprocessing.json").write_text(json.dumps(cfg))
    ms = ModelService(d)
    assert ms.load() is False and "input" in ms.error


def test_predict_rejects_wrong_shape(tiny_model_dir):
    ms = ModelService(tiny_model_dir); ms.load()
    with pytest.raises(ValueError):
        ms.predict(np.zeros((10, 225), np.float32))
