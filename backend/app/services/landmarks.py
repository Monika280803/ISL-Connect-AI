"""Landmark extraction for the backend = the shared ml.landmarks implementation + JSON helpers."""
from __future__ import annotations

import cv2
import numpy as np

from ml.landmarks import (HAND_CONNECTIONS, HAND_MODEL, POSE_CONNECTIONS, POSE_MODEL,  # noqa: F401
                          LandmarkExtractor)
from ml.preprocessing import FrameLandmarks, PreprocessingConfig


def decode_jpeg(data: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes into a BGR image. Raises ValueError on invalid data."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError("frame could not be decoded as an image")
    return img


def landmarks_for_overlay(fl: FrameLandmarks, cfg: PreprocessingConfig):
    """Compact landmark data for the browser overlay (coordinates of the UN-mirrored image)."""
    hands = []
    for label, pts in fl.hands.items():
        slot = "A" if label == cfg.hand_slot_a else "B"
        hands.append({"mediapipe_label": label, "slot": slot,
                      "points": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in pts]})
    pose = None
    if fl.pose is not None:
        pose = [[round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[3]), 3)] for p in fl.pose]
    return hands, pose


def models_present() -> bool:
    return HAND_MODEL.exists() and POSE_MODEL.exists()
