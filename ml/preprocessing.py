"""
THE single shared preprocessing implementation.

Used by:
  * ml/extract_features.py   (offline: dataset videos -> numbers)
  * ml/test_reference_videos.py
  * backend/app/services/inference.py (live webcam frames -> numbers)

Nothing else in the project converts landmarks into model features.
If you change anything here, you must re-extract features and retrain.

Per-frame feature vector (225 numbers):
    [ hand slot A (21 x 3 = 63) | hand slot B (21 x 3 = 63) | pose (33 x 3 = 99) ]

Hand slots use MediaPipe's handedness label computed on the UN-MIRRORED image:
slot A = MediaPipe label "Left", slot B = MediaPipe label "Right".
Which physical hand a label corresponds to does not matter to the model; what matters
is that training videos (camera recordings) and live webcam frames (raw getUserMedia
pixels) are both un-mirrored, so the same hand lands in the same slot. Mirroring an
image swaps the labels (verified in tests/test_landmarks.py), which is why the preview
is mirrored only with CSS and never before frames are sent to the model.

Normalisation (makes features independent of image size, aspect ratio, where the
person stands and how far they are from the camera):
    1. convert normalised x,y to pixels (x*W, y*H) so the geometry is isotropic
    2. subtract the mid-point of the shoulders
    3. divide by the shoulder width
    4. z values are multiplied by the same image width before division
If the pose (shoulders) is not visible the frame falls back to the image centre and
a fixed scale (FALLBACK_SCALE_FRACTION of the image width).

Missing hands / invisible pose landmarks are encoded as zeros.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Optional, Sequence

import numpy as np

PREPROCESSING_VERSION = 1

NUM_HAND_LANDMARKS = 21
NUM_POSE_LANDMARKS = 33
HAND_FEATURES = NUM_HAND_LANDMARKS * 3  # 63
POSE_FEATURES = NUM_POSE_LANDMARKS * 3  # 99
FEATURES_PER_FRAME = 2 * HAND_FEATURES + POSE_FEATURES  # 225

SLOT_A_LABEL = "Left"   # MediaPipe handedness label on the un-mirrored image
SLOT_B_LABEL = "Right"

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
POSE_VISIBILITY_THRESHOLD = 0.5
FALLBACK_SCALE_FRACTION = 0.25
MIN_SHOULDER_WIDTH_PX = 1.0


@dataclass
class PreprocessingConfig:
    """Saved next to the model as preprocessing.json and checked at load time."""
    version: int = PREPROCESSING_VERSION
    sequence_length: int = 30
    features_per_frame: int = FEATURES_PER_FRAME
    # frames are sampled from video / webcam at (at most) this rate, by timestamp
    processing_fps: float = 15.0
    # MediaPipe input is resized so that its width is this many pixels
    frame_width: int = 640
    # live recognition looks at the last `window_seconds` of frames
    window_seconds: float = 2.5
    hand_slot_a: str = SLOT_A_LABEL
    hand_slot_b: str = SLOT_B_LABEL
    pose_visibility_threshold: float = POSE_VISIBILITY_THRESHOLD
    fallback_scale_fraction: float = FALLBACK_SCALE_FRACTION
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_pose_detection_confidence: float = 0.5
    num_hands: int = 2
    notes: list = field(default_factory=lambda: [
        "features = [hand slot A 63 | hand slot B 63 | pose 99]",
        "slot A = MediaPipe 'Left' label on un-mirrored frames",
        "coordinates are shoulder-centred and divided by shoulder width",
        "missing landmarks are zeros",
    ])

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PreprocessingConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class FrameLandmarks:
    """Raw MediaPipe output for one frame, in MediaPipe's normalised image coordinates.

    hands: mapping of handedness label ("Left"/"Right") -> array (21, 3) of x, y, z
    pose:  array (33, 4) of x, y, z, visibility, or None if no person detected
    """
    timestamp_ms: float
    image_width: int
    image_height: int
    hands: dict
    pose: Optional[np.ndarray]

    @property
    def num_hands(self) -> int:
        return len(self.hands)

    @property
    def has_pose(self) -> bool:
        return self.pose is not None


def _reference(pose: Optional[np.ndarray], w: int, h: int, cfg: PreprocessingConfig):
    """Return (centre_xy_px, scale_px) used to normalise every coordinate of a frame."""
    if pose is not None:
        ls, rs = pose[LEFT_SHOULDER], pose[RIGHT_SHOULDER]
        if ls[3] >= cfg.pose_visibility_threshold and rs[3] >= cfg.pose_visibility_threshold:
            lp = np.array([ls[0] * w, ls[1] * h])
            rp = np.array([rs[0] * w, rs[1] * h])
            width = float(np.linalg.norm(lp - rp))
            if width >= MIN_SHOULDER_WIDTH_PX:
                return (lp + rp) / 2.0, width
    return np.array([w / 2.0, h / 2.0]), cfg.fallback_scale_fraction * w


def frame_to_features(fl: FrameLandmarks, cfg: PreprocessingConfig) -> np.ndarray:
    """Convert one frame of landmarks into the 225-number feature vector."""
    w, h = fl.image_width, fl.image_height
    centre, scale = _reference(fl.pose, w, h, cfg)
    out = np.zeros(FEATURES_PER_FRAME, dtype=np.float32)

    for slot, label in enumerate((cfg.hand_slot_a, cfg.hand_slot_b)):
        hand = fl.hands.get(label)
        if hand is None:
            continue
        hand = np.asarray(hand, dtype=np.float64).reshape(NUM_HAND_LANDMARKS, 3)
        xy = (hand[:, :2] * np.array([w, h]) - centre) / scale
        z = hand[:, 2:3] * w / scale
        out[slot * HAND_FEATURES:(slot + 1) * HAND_FEATURES] = np.hstack([xy, z]).reshape(-1)

    if fl.pose is not None:
        pose = np.asarray(fl.pose, dtype=np.float64).reshape(NUM_POSE_LANDMARKS, 4)
        xy = (pose[:, :2] * np.array([w, h]) - centre) / scale
        z = pose[:, 2:3] * w / scale
        vals = np.hstack([xy, z])
        vals[pose[:, 3] < cfg.pose_visibility_threshold] = 0.0
        out[2 * HAND_FEATURES:] = vals.reshape(-1)

    out[~np.isfinite(out)] = 0.0
    return out


def resample_sequence(timestamps_ms: Sequence[float], frames: np.ndarray, length: int,
                      start_ms: Optional[float] = None, end_ms: Optional[float] = None) -> np.ndarray:
    """Timestamp-based temporal resampling to a fixed number of frames.

    `length` target times are spaced evenly between start_ms and end_ms (default: first
    and last timestamp). For each target time the nearest available frame is taken.
    This makes the sequence describe the same *duration* regardless of webcam FPS.
    """
    frames = np.asarray(frames, dtype=np.float32)
    if len(frames) == 0:
        return np.zeros((length, FEATURES_PER_FRAME), dtype=np.float32)
    ts = np.asarray(timestamps_ms, dtype=np.float64)
    if len(ts) != len(frames):
        raise ValueError("timestamps and frames must have the same length")
    start = ts[0] if start_ms is None else start_ms
    end = ts[-1] if end_ms is None else end_ms
    targets = np.linspace(start, end, length)
    idx = np.searchsorted(ts, targets)
    idx = np.clip(idx, 0, len(ts) - 1)
    prev = np.clip(idx - 1, 0, len(ts) - 1)
    choose_prev = np.abs(ts[prev] - targets) <= np.abs(ts[idx] - targets)
    idx = np.where(choose_prev, prev, idx)
    return frames[idx].astype(np.float32)


def validate_sequence(seq: np.ndarray, cfg: PreprocessingConfig) -> None:
    """Raise ValueError if a sequence is not exactly what the model expects."""
    if seq.shape != (cfg.sequence_length, cfg.features_per_frame):
        raise ValueError(f"sequence shape {seq.shape} != {(cfg.sequence_length, cfg.features_per_frame)}")
    if seq.dtype != np.float32:
        raise ValueError(f"sequence dtype {seq.dtype} != float32")
    if not np.all(np.isfinite(seq)):
        raise ValueError("sequence contains NaN or infinite values")


def hand_presence(seq: np.ndarray) -> np.ndarray:
    """Boolean per frame: True if at least one hand slot is non-zero."""
    hands = seq[:, :2 * HAND_FEATURES]
    return np.any(hands != 0.0, axis=1)


def frames_to_sequence(timestamps_ms, feature_frames, cfg: PreprocessingConfig,
                       start_ms=None, end_ms=None) -> np.ndarray:
    seq = resample_sequence(timestamps_ms, feature_frames, cfg.sequence_length, start_ms, end_ms)
    validate_sequence(seq, cfg)
    return seq
