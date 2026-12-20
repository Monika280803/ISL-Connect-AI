"""Model mechanics. Uses small SYNTHETIC arrays only to test shapes/training mechanics - not accuracy."""
import numpy as np
import pytest

from ml.model import ARCHITECTURES
from ml.preprocessing import HAND_FEATURES, PreprocessingConfig
from ml.training_data import AugmentConfig, augment_item, build_augmented, build_plain

CFG = PreprocessingConfig()


@pytest.mark.parametrize("arch", list(ARCHITECTURES))
def test_architecture_shapes(arch):
    m = ARCHITECTURES[arch](30, 225, 5)
    assert m.input_shape == (None, 30, 225)
    assert m.output_shape == (None, 5)
    p = m.predict(np.zeros((2, 30, 225), np.float32), verbose=0)
    assert np.allclose(p.sum(1), 1, atol=1e-5)


def test_baseline_layers_match_brief():
    m = ARCHITECTURES["lstm"](30, 225, 5)
    names = [l.__class__.__name__ for l in m.layers]
    assert names == ["LSTM", "Dropout", "LSTM", "Dense", "Dropout", "Dense"]
    assert m.layers[0].units == 64 and m.layers[0].return_sequences and m.layers[2].units == 128


def test_fit_save_load_roundtrip(tmp_path):
    import keras
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 30, 225)).astype(np.float32)
    y = np.arange(20) % 5
    m = ARCHITECTURES["small_lstm"](30, 225, 5)
    h = m.fit(X, y, epochs=2, batch_size=8, verbose=0, validation_data=(X, y))
    assert len(h.history["loss"]) == 2 and "val_accuracy" in h.history
    m.save(tmp_path / "m.keras")
    m2 = keras.models.load_model(tmp_path / "m.keras")
    assert np.allclose(m.predict(X[:2], verbose=0), m2.predict(X[:2], verbose=0), atol=1e-5)


def _item(cls=0, n=40):
    ts = np.arange(n) * 66.0
    f = np.zeros((n, 225), np.float32)
    f[:, :HAND_FEATURES] = np.random.default_rng(1).normal(size=(n, HAND_FEATURES))
    f[:, 2 * HAND_FEATURES:] = 0.3
    return {"video_id": f"v{cls}", "timestamps_ms": ts, "features": f, "label": "x", "class_id": cls}


def test_augmentation_keeps_missing_hand_zero_and_no_flip():
    it = _item()
    rng = np.random.default_rng(0)
    for _ in range(10):
        s = augment_item(it, CFG, AugmentConfig(frame_dropout=0.0), rng)
        assert s.shape == (30, 225) and np.all(np.isfinite(s))
        assert np.all(s[:, HAND_FEATURES:2 * HAND_FEATURES] == 0)   # missing slot B stays missing (no hand swap)
        assert np.any(s[:, :HAND_FEATURES] != 0)


def test_augmented_set_size_and_originals_included():
    items = [_item(c) for c in range(3)]
    X, y = build_augmented(items, CFG, AugmentConfig(copies_per_video=4), seed=0)
    Xp, yp = build_plain(items, CFG)
    assert len(X) == 3 + 3 * 4
    assert np.allclose(X[:3], Xp) and list(y[:3]) == list(yp)


def test_live_style_windows_have_fixed_length_and_enough_coverage():
    from ml.training_data import sample_window
    cfg = PreprocessingConfig(window_seconds=2.0)
    aug = AugmentConfig(live_window_prob=1.0)
    rng = np.random.default_rng(0)
    for t0, t1 in ((0, 1500), (0, 2600), (500, 4000)):
        for _ in range(50):
            s, e = sample_window(t0, t1, cfg, aug, rng)
            assert e - s == pytest.approx(2000)
            overlap = min(e, t1) - max(s, t0)
            assert overlap >= 0.75 * min(2000, t1 - t0) - 1e-6
