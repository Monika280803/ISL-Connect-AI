"""Decision rules of ml.recognizer (used live + in calibration) with a scripted fake model."""
import numpy as np

from ml.preprocessing import PreprocessingConfig
from ml.recognizer import Recognizer, RecognizerConfig

LABELS = ["Hello", "Happy", "Loud"]
PCFG = PreprocessingConfig(window_seconds=1.0, processing_fps=10)


class FakeModel:
    def __init__(self):
        self.probs = np.array([0.9, 0.05, 0.05])
        self.calls = 0

    def __call__(self, seq):
        assert seq.shape == (30, 225) and seq.dtype == np.float32
        self.calls += 1
        return self.probs


def make(**kw):
    fm = FakeModel()
    rc = RecognizerConfig(inference_interval_ms=0, cooldown_ms=0, **kw)
    return fm, Recognizer(fm, LABELS, PCFG, rc)


def feed(rec, t0, n, hands=1, step=100.0):
    out = []
    for i in range(n):
        out.append(rec.add_frame(t0 + i * step, np.ones(225, np.float32), hands))
    return out


def test_buffer_filling_then_prediction():
    fm, rec = make(stability_count=1)
    ds = feed(rec, 0, 12)
    assert ds[0].rejection_reason == "buffer_filling"
    assert any(d.ran_model for d in ds)


def test_no_hands_rejected_without_running_model():
    fm, rec = make(stability_count=1)
    ds = feed(rec, 0, 15, hands=0)
    assert ds[-1].rejection_reason == "no_hands" and fm.calls == 0


def test_low_confidence_rejected():
    fm, rec = make(stability_count=1, confidence_threshold=0.95)
    ds = feed(rec, 0, 15)
    assert all(d.accepted is None for d in ds)
    assert ds[-1].rejection_reason == "low_confidence"
    assert ds[-1].top[0] == ("Hello", 0.9)


def test_stability_required_before_accepting():
    fm, rec = make(stability_count=3)
    ds = [d for d in feed(rec, 0, 20) if d.ran_model]
    assert ds[0].rejection_reason == "unstable" and ds[1].rejection_reason == "unstable"
    assert ds[2].accepted == "Hello"


def test_held_sign_accepted_only_once():
    fm, rec = make(stability_count=2)
    ds = feed(rec, 0, 40)
    assert [d.accepted for d in ds if d.accepted] == ["Hello"]
    assert ds[-1].rejection_reason == "holding_same_sign"


def test_repeat_allowed_after_hands_lowered():
    fm, rec = make(stability_count=2, reset_no_hand_ms=500)
    feed(rec, 0, 20)
    feed(rec, 2000, 8, hands=0)             # hands down 800 ms = transition
    ds = feed(rec, 2800, 20)
    assert [d.accepted for d in ds if d.accepted] == ["Hello"]


def test_different_sign_accepted_after_change():
    fm, rec = make(stability_count=2)
    feed(rec, 0, 20)
    fm.probs = np.array([0.05, 0.9, 0.05])
    ds = feed(rec, 2000, 10)
    assert [d.accepted for d in ds if d.accepted] == ["Happy"]


def test_cooldown_blocks_fast_second_word():
    fm = FakeModel()
    rec = Recognizer(fm, LABELS, PCFG, RecognizerConfig(inference_interval_ms=0, cooldown_ms=5000, stability_count=1))
    feed(rec, 0, 12)
    fm.probs = np.array([0.05, 0.9, 0.05])
    ds = feed(rec, 1200, 5)
    assert all(d.accepted is None for d in ds) and ds[-1].rejection_reason == "cooldown"


def test_inference_frequency_limit():
    fm = FakeModel()
    rec = Recognizer(fm, LABELS, PCFG, RecognizerConfig(inference_interval_ms=500, stability_count=1))
    feed(rec, 0, 40, step=50)                # 2 s of frames
    assert fm.calls <= 4


def test_buffer_is_bounded_and_windowed():
    fm, rec = make()
    feed(rec, 0, 500, step=10)
    assert len(rec.ts) <= rec.ts.maxlen
    assert rec.ts[-1] - rec.ts[0] <= PCFG.window_seconds * 1000
