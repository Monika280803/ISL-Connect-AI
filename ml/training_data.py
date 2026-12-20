"""
Builds fixed-length (30 x 225) training sequences from the per-video frame features
saved by extract_features.py, and applies landmark augmentation to TRAINING data only.

Per-video files: processed_data/<split>/<video_id>.npz with
    timestamps_ms (T,), features (T, 225), label (str), class_id (int)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .preprocessing import (PreprocessingConfig, frames_to_sequence, HAND_FEATURES,
                            FEATURES_PER_FRAME)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "processed_data"


@dataclass
class AugmentConfig:
    copies_per_video: int = 10          # augmented versions generated per training video per epoch-set
    jitter_std: float = 0.01            # gaussian noise on non-zero coordinates (shoulder-width units)
    scale_range: tuple = (0.92, 1.08)   # global size change
    translate_std: float = 0.05         # global shift
    crop_min_fraction: float = 0.80     # temporal crop keeps >= 80% of the clip
    speed_jitter: float = 0.10          # clip window may extend/shrink by up to 10%
    frame_dropout: float = 0.05         # probability that a hand is dropped (zeroed) in a frame
    live_window_prob: float = 0.5       # share of copies cut like the LIVE recogniser does (fixed window)
    live_min_coverage: float = 0.75     # such a window must contain >= 75% of the sign
    # deliberately NO horizontal flip: mirroring swaps hands and can change sign meaning

    def to_dict(self):
        return asdict(self)


def load_split(split: str, root: Path = PROCESSED):
    items = []
    for p in sorted((root / split).glob("*.npz")):
        d = np.load(p, allow_pickle=False)
        items.append({
            "video_id": p.stem,
            "timestamps_ms": d["timestamps_ms"].astype(np.float64),
            "features": d["features"].astype(np.float32),
            "label": str(d["label"]),
            "class_id": int(d["class_id"]),
        })
    return items


def video_to_sequence(item: dict, cfg: PreprocessingConfig) -> np.ndarray:
    """Un-augmented sequence: the whole clip resampled to sequence_length frames."""
    return frames_to_sequence(item["timestamps_ms"], item["features"], cfg)


def build_plain(items, cfg):
    if not items:
        return np.zeros((0, cfg.sequence_length, FEATURES_PER_FRAME), np.float32), np.zeros((0,), np.int64)
    X = np.stack([video_to_sequence(it, cfg) for it in items]).astype(np.float32)
    y = np.array([it["class_id"] for it in items], dtype=np.int64)
    return X, y


def sample_window(t0: float, t1: float, cfg: PreprocessingConfig, aug: AugmentConfig, rng: np.random.Generator):
    """Choose the time window [start, end] (ms) an augmented sequence is resampled from.

    * live-style (probability live_window_prob): a window of exactly cfg.window_seconds, placed at a
      random offset so that it contains >= live_min_coverage of the sign. Parts outside the clip are
      filled with the clip's first/last frame (resting pose), which is what the live sliding window
      sees before/after a sign. This keeps training and live inference consistent.
    * clip-style: a temporal crop (>= crop_min_fraction of the clip) with a small speed change.
    """
    dur = max(t1 - t0, 1.0)
    if rng.random() < aug.live_window_prob:
        w = cfg.window_seconds * 1000.0
        cover = min(w, dur)
        need = aug.live_min_coverage * cover
        # window start s: overlap(s) = min(s + w, t1) - max(s, t0) >= need
        lo, hi = t0 + need - w, t1 - need
        if hi < lo:
            lo = hi = t0 + (dur - w) / 2.0
        start = rng.uniform(lo, hi)
        return start, start + w
    keep = rng.uniform(aug.crop_min_fraction, 1.0) * dur
    start = t0 + rng.uniform(0, dur - keep)
    end = start + keep * (1.0 + rng.uniform(-aug.speed_jitter, aug.speed_jitter))
    return start, end


def augment_item(item: dict, cfg: PreprocessingConfig, aug: AugmentConfig, rng: np.random.Generator):
    ts, feats = item["timestamps_ms"], item["features"]
    start, end = sample_window(float(ts[0]), float(ts[-1]), cfg, aug, rng)
    seq = frames_to_sequence(ts, feats, cfg, start_ms=start, end_ms=end).copy()

    nonzero = seq != 0.0
    # global scale + translation (x, y only), applied only to present landmarks
    s = rng.uniform(*aug.scale_range)
    shift = rng.normal(0, aug.translate_std, size=2)
    pts = seq.reshape(cfg.sequence_length, -1, 3)
    nz = nonzero.reshape(cfg.sequence_length, -1, 3)
    pts[..., :3] *= s
    pts[..., 0] += shift[0]
    pts[..., 1] += shift[1]
    pts += rng.normal(0, aug.jitter_std, size=pts.shape)
    pts[~nz] = 0.0
    seq = pts.reshape(cfg.sequence_length, -1)
    # occasional hand dropout (simulates a missed detection)
    for f in range(cfg.sequence_length):
        for slot in (0, 1):
            if rng.random() < aug.frame_dropout:
                seq[f, slot * HAND_FEATURES:(slot + 1) * HAND_FEATURES] = 0.0
    return seq.astype(np.float32)


def build_augmented(items, cfg, aug: AugmentConfig, seed: int):
    """Original sequences + `copies_per_video` augmented copies of each TRAINING video."""
    rng = np.random.default_rng(seed)
    X, y = build_plain(items, cfg)
    xs, ys = [X], [y]
    for it in items:
        for _ in range(aug.copies_per_video):
            xs.append(augment_item(it, cfg, aug, rng)[None])
            ys.append(np.array([it["class_id"]]))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.int64)


def load_labels(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["classes"]
