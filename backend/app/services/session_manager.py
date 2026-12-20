"""
One RecognitionSession per WebSocket connection: its own MediaPipe trackers, its own
temporal buffer, its own decision state. Nothing is shared between users/tabs except the
read-only model.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import numpy as np

from ml.preprocessing import frame_to_features
from ml.recognizer import Recognizer

from .diagnostics import FpsMeter
from .inference import ModelService
from .landmarks import LandmarkExtractor, landmarks_for_overlay
from .sentence_builder import SentenceBuilder

log = logging.getLogger("isl.session")


class RecognitionSession:
    def __init__(self, session_id: str, model: ModelService, camera_mode: str = "browser"):
        self.id = session_id
        self.model = model
        self.camera_mode = camera_mode
        self.pcfg = model.pcfg
        self.extractor = LandmarkExtractor(self.pcfg)  # created once per session, never per frame
        self.recognizer = Recognizer(self._predict, model.display_names or ["?"], self.pcfg, model.rcfg)
        self.sentence = SentenceBuilder()
        self.frames_received = 0
        self.frames_processed = 0
        self.frames_dropped = 0
        self.fps = FpsMeter()
        self.last_error: Optional[str] = None
        self._lock = threading.Lock()
        self._last_ts = None

    def _predict(self, seq):
        return self.model.predict(seq)

    def reset(self):
        with self._lock:
            self.recognizer.reset()

    def process_frame(self, frame_bgr: np.ndarray, timestamp_ms: float, frame_id: int) -> dict:
        """Blocking: landmarks -> features -> buffer -> (maybe) model -> decision. Runs in a worker thread."""
        t0 = time.perf_counter()
        with self._lock:
            if self._last_ts is not None and timestamp_ms <= self._last_ts:
                timestamp_ms = self._last_ts + 1.0
            self._last_ts = timestamp_ms
            fl = self.extractor.process(frame_bgr, timestamp_ms)
            feats = frame_to_features(fl, self.pcfg)
            hands, pose = landmarks_for_overlay(fl, self.pcfg)
            result = {
                "type": "result", "frame_id": frame_id, "timestamp_ms": timestamp_ms,
                "camera_mode": self.camera_mode, "hands_detected": fl.num_hands,
                "pose_detected": fl.has_pose, "hands": hands, "pose": pose,
                "window_ms": self.pcfg.window_seconds * 1000.0,
                "expected_sequence_length": self.pcfg.sequence_length,
                "threshold": self.model.rcfg.confidence_threshold,
                "stability_required": self.model.rcfg.stability_count,
                "model_loaded": self.model.loaded,
            }
            if not self.model.loaded:
                result.update(buffer_frames=0, buffer_span_ms=0.0, ran_model=False,
                              rejection_reason="model_not_loaded", error=self.model.error)
            else:
                try:
                    d = self.recognizer.add_frame(timestamp_ms, feats, fl.num_hands)
                    result.update(
                        buffer_frames=d.buffer_frames, buffer_span_ms=round(d.buffer_span_ms, 1),
                        ran_model=d.ran_model, raw_prediction=d.raw_label, confidence=round(d.confidence, 4),
                        top3=[{"label": l, "confidence": round(p, 4)} for l, p in d.top],
                        stability=d.stability, accepted_gesture=d.accepted,
                        rejection_reason=d.rejection_reason, inference_ms=round(d.inference_ms, 2),
                        extra={"hand_fraction": round(d.hand_fraction, 3)})
                    if d.accepted:
                        self.sentence.add(d.accepted)
                except Exception as e:
                    self.last_error = f"{type(e).__name__}: {e}"
                    log.exception("recognition error")
                    result.update(buffer_frames=len(self.recognizer.ts), buffer_span_ms=0.0, ran_model=False,
                                  rejection_reason="error", error=self.last_error)
            self.frames_processed += 1
            self.fps.tick()
        result.update(processing_ms=round((time.perf_counter() - t0) * 1000, 2),
                      frames_received=self.frames_received, frames_processed=self.frames_processed,
                      frames_dropped=self.frames_dropped, processing_fps=round(self.fps.fps, 2))
        if self.last_error and "error" not in result:
            result["error"] = self.last_error
        return result

    def close(self):
        self.extractor.close()


class SessionManager:
    def __init__(self, max_sessions: int):
        self.max_sessions = max_sessions
        self.sessions: dict[str, RecognitionSession] = {}
        self._lock = threading.Lock()

    def create(self, session_id: str, model: ModelService, camera_mode="browser") -> RecognitionSession:
        with self._lock:
            if len(self.sessions) >= self.max_sessions:
                raise RuntimeError("too many active recognition sessions - close other tabs")
            s = RecognitionSession(session_id, model, camera_mode)
            self.sessions[session_id] = s
            return s

    def remove(self, session_id: str) -> None:
        with self._lock:
            s = self.sessions.pop(session_id, None)
        if s:
            s.close()

    @property
    def count(self) -> int:
        return len(self.sessions)
