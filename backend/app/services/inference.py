"""
Loads the trained Keras model ONCE at startup, verifies it against labels.json and
preprocessing.json, and provides a thread-safe predict function.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from ml.preprocessing import FEATURES_PER_FRAME, PreprocessingConfig, validate_sequence
from ml.recognizer import RecognizerConfig

log = logging.getLogger("isl.inference")


class ModelService:
    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self.model = None
        self.labels: list[dict] = []
        self.pcfg = PreprocessingConfig()
        self.rcfg = RecognizerConfig()
        self.training_config: Optional[dict] = None
        self.error: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    @property
    def display_names(self) -> list[str]:
        return [c["display_name"] for c in self.labels]

    def load(self) -> bool:
        """Load and verify. On any problem the service stays usable (camera + landmarks) and reports why."""
        d = self.model_dir
        try:
            model_path = d / "isl_model.keras"
            for p in (model_path, d / "labels.json", d / "preprocessing.json"):
                if not p.exists():
                    raise FileNotFoundError(f"missing {p.name} - train the model first (see README)")
            self.labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))["classes"]
            self.pcfg = PreprocessingConfig.from_dict(json.loads((d / "preprocessing.json").read_text(encoding="utf-8")))
            if (d / "recognizer.json").exists():
                self.rcfg = RecognizerConfig.from_dict(json.loads((d / "recognizer.json").read_text(encoding="utf-8")))
            if (d / "training_config.json").exists():
                self.training_config = json.loads((d / "training_config.json").read_text(encoding="utf-8"))
            import keras
            model = keras.models.load_model(model_path)
            in_shape = tuple(model.input_shape[1:])
            out_dim = model.output_shape[-1]
            expected_in = (self.pcfg.sequence_length, self.pcfg.features_per_frame)
            if in_shape != expected_in:
                raise ValueError(f"model input {in_shape} != preprocessing {expected_in}")
            if self.pcfg.features_per_frame != FEATURES_PER_FRAME:
                raise ValueError("preprocessing.json feature size differs from the code")
            if out_dim != len(self.labels):
                raise ValueError(f"model outputs {out_dim} classes but labels.json has {len(self.labels)}")
            for i, c in enumerate(self.labels):
                if c["index"] != i:
                    raise ValueError("labels.json indices are not 0..N-1 in order")
            # warm-up so the first live prediction is not slow
            model.predict_on_batch(np.zeros((1, *expected_in), np.float32))
            self.model = model
            self.error = None
            log.info("Model loaded: input %s, %d classes", in_shape, out_dim)
            return True
        except Exception as e:  # reported via /api/health and diagnostics, never hidden
            self.model = None
            self.error = f"{type(e).__name__}: {e}"
            log.warning("Model not loaded: %s", self.error)
            return False

    def predict(self, seq: np.ndarray) -> np.ndarray:
        validate_sequence(seq, self.pcfg)
        if self.model is None:
            raise RuntimeError("model not loaded")
        with self._lock:
            # predict_on_batch runs the compiled graph: ~4 ms vs ~85 ms for an eager model(x) call
            out = self.model.predict_on_batch(seq[None])
        return np.asarray(out)[0]

    def info(self) -> dict:
        return {
            "loaded": self.loaded,
            "error": self.error,
            "input_shape": [None, *self.model.input_shape[1:]] if self.model is not None else None,
            "output_shape": [None, self.model.output_shape[-1]] if self.model is not None else None,
            "classes": self.display_names,
            "preprocessing": self.pcfg.to_dict(),
            "recognizer": self.rcfg.to_dict(),
            "training_config": self.training_config,
        }
