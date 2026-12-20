"""
Real-time decision logic shared by the live backend, threshold calibration and
reference-video testing. It decides WHEN a prediction becomes an accepted word.

Flow for every processed frame:
    add_frame(timestamp, features, n_hands)
    -> if it is time to run the model: build a 30-frame window of the last
       `window_seconds` (shared resampling), predict, then apply the rules below.

Rejection reasons (shown in Developer Diagnostics):
    buffer_filling   - not enough recent frames yet
    no_hands         - hands visible in too few frames of the window
    low_confidence   - top probability below the calibrated threshold
    unstable         - the same top class has not been seen in enough consecutive predictions
    holding_same_sign- the same sign is still being held / repeated without a transition
    cooldown         - a word was accepted very recently
    not_due          - model was not run on this frame (inference frequency limit)

A closed-set softmax classifier ALWAYS spreads 100% over the known classes, so an
unsupported gesture can still produce a confident-looking answer. The thresholds reduce
this but cannot eliminate it.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict, field
from typing import Callable, Optional

import numpy as np

from .preprocessing import PreprocessingConfig, frames_to_sequence


@dataclass
class RecognizerConfig:
    confidence_threshold: float = 0.70
    stability_count: int = 3            # consecutive predictions with the same top class
    min_hand_fraction: float = 0.4      # fraction of window frames that must show a hand
    min_window_fraction: float = 0.8    # buffer must span this fraction of window_seconds
    min_frames: int = 10                # and contain at least this many frames
    inference_interval_ms: float = 200  # run the model at most every 200 ms
    cooldown_ms: float = 1000           # minimum gap between two accepted words
    reset_no_hand_ms: float = 600       # hands absent this long = transition (allows same word again)
    reset_steps: int = 3                # or this many predictions of something else = transition
    calibrated_on: str = "defaults (not calibrated)"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Decision:
    ran_model: bool
    buffer_frames: int
    buffer_span_ms: float
    top: list = field(default_factory=list)  # [(label, prob)] top-3
    raw_label: Optional[str] = None
    confidence: float = 0.0
    stability: int = 0
    accepted: Optional[str] = None
    rejection_reason: Optional[str] = None
    hand_fraction: float = 0.0
    inference_ms: float = 0.0


class Recognizer:
    def __init__(self, predict_fn: Callable[[np.ndarray], np.ndarray], labels: list,
                 pcfg: PreprocessingConfig, rcfg: RecognizerConfig):
        self.predict_fn = predict_fn  # (30,225) float32 -> (n_classes,) probabilities
        self.labels = labels
        self.pcfg = pcfg
        self.rcfg = rcfg
        max_frames = int(pcfg.window_seconds * pcfg.processing_fps * 3) + 10  # bounded buffer
        self.ts = deque(maxlen=max_frames)
        self.feats = deque(maxlen=max_frames)
        self.hands = deque(maxlen=max_frames)
        self.reset()

    def reset(self):
        self.ts.clear(); self.feats.clear(); self.hands.clear()
        self.last_infer_ts = -1e18
        self.stable_label = None
        self.stable_count = 0
        self.last_accept_ts = -1e18
        self.holding_label = None       # last accepted label still being held
        self.other_steps = 0
        self.no_hand_since = None

    def add_frame(self, timestamp_ms: float, features: np.ndarray, n_hands: int) -> Decision:
        import time
        self.ts.append(float(timestamp_ms))
        self.feats.append(features)
        self.hands.append(n_hands > 0)
        # drop frames older than the window
        while len(self.ts) > 1 and self.ts[-1] - self.ts[0] > self.pcfg.window_seconds * 1000.0:
            self.ts.popleft(); self.feats.popleft(); self.hands.popleft()

        # transition detection by absence of hands
        if n_hands == 0:
            if self.no_hand_since is None:
                self.no_hand_since = timestamp_ms
            if timestamp_ms - self.no_hand_since >= self.rcfg.reset_no_hand_ms:
                self.holding_label = None
                self.stable_label, self.stable_count = None, 0
        else:
            self.no_hand_since = None

        span = self.ts[-1] - self.ts[0]
        d = Decision(ran_model=False, buffer_frames=len(self.ts), buffer_span_ms=span)
        hand_frac = float(np.mean(self.hands)) if self.hands else 0.0
        d.hand_fraction = hand_frac

        if timestamp_ms - self.last_infer_ts < self.rcfg.inference_interval_ms:
            d.rejection_reason = "not_due"
            d.stability = self.stable_count
            return d
        if span < self.rcfg.min_window_fraction * self.pcfg.window_seconds * 1000.0 or \
                len(self.ts) < self.rcfg.min_frames:
            d.rejection_reason = "buffer_filling"
            return d
        self.last_infer_ts = timestamp_ms
        if hand_frac < self.rcfg.min_hand_fraction:
            d.rejection_reason = "no_hands"
            self.stable_label, self.stable_count = None, 0
            return d

        end = self.ts[-1]
        start = end - self.pcfg.window_seconds * 1000.0
        seq = frames_to_sequence(list(self.ts), np.stack(self.feats), self.pcfg, start_ms=start, end_ms=end)
        t0 = time.perf_counter()
        probs = np.asarray(self.predict_fn(seq), dtype=np.float64)
        d.inference_ms = (time.perf_counter() - t0) * 1000.0
        d.ran_model = True
        order = np.argsort(probs)[::-1]
        d.top = [(self.labels[i], float(probs[i])) for i in order[:3]]
        top_label, conf = self.labels[order[0]], float(probs[order[0]])
        d.raw_label, d.confidence = top_label, conf
        return self._decide(d, top_label, conf, timestamp_ms)

    def _decide(self, d: Decision, label: str, conf: float, now: float) -> Decision:
        confident = conf >= self.rcfg.confidence_threshold
        # transition detection by a different/unsure prediction
        if self.holding_label is not None:
            if not confident or label != self.holding_label:
                self.other_steps += 1
                if self.other_steps >= self.rcfg.reset_steps:
                    self.holding_label = None
            else:
                self.other_steps = 0

        if not confident:
            self.stable_label, self.stable_count = None, 0
            d.rejection_reason = "low_confidence"
            return d
        if label == self.stable_label:
            self.stable_count += 1
        else:
            self.stable_label, self.stable_count = label, 1
        d.stability = self.stable_count
        if self.stable_count < self.rcfg.stability_count:
            d.rejection_reason = "unstable"
            return d
        if self.holding_label == label:
            d.rejection_reason = "holding_same_sign"
            return d
        if now - self.last_accept_ts < self.rcfg.cooldown_ms:
            d.rejection_reason = "cooldown"
            return d
        d.accepted = label
        self.last_accept_ts = now
        self.holding_label = label
        self.other_steps = 0
        return d
