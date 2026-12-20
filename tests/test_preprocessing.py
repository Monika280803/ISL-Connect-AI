import numpy as np
import pytest

from ml.preprocessing import (FEATURES_PER_FRAME, HAND_FEATURES, PreprocessingConfig, frame_to_features,
                              frames_to_sequence, hand_presence, resample_sequence, validate_sequence)
from tests.conftest import make_frame_landmarks

CFG = PreprocessingConfig()


def hand(x0=0.5, y0=0.4):
    pts = np.zeros((21, 3), np.float32)
    pts[:, 0] = x0 + np.linspace(0, 0.05, 21)
    pts[:, 1] = y0 + np.linspace(0, 0.05, 21)
    pts[:, 2] = -0.01
    return pts


def test_feature_dimension_is_225():
    assert FEATURES_PER_FRAME == 225
    f = frame_to_features(make_frame_landmarks({"Left": hand()}), CFG)
    assert f.shape == (225,) and f.dtype == np.float32


def test_landmark_slot_ordering():
    f = frame_to_features(make_frame_landmarks({"Left": hand()}), CFG)
    assert np.any(f[:HAND_FEATURES] != 0)                      # slot A = MediaPipe "Left"
    assert np.all(f[HAND_FEATURES:2 * HAND_FEATURES] == 0)     # slot B empty
    g = frame_to_features(make_frame_landmarks({"Right": hand()}), CFG)
    assert np.all(g[:HAND_FEATURES] == 0) and np.any(g[HAND_FEATURES:2 * HAND_FEATURES] != 0)


def test_missing_landmarks_are_zero():
    f = frame_to_features(make_frame_landmarks({}, pose=False), CFG)
    assert np.all(f == 0)
    f = frame_to_features(make_frame_landmarks({}, pose=True), CFG)
    assert np.all(f[:2 * HAND_FEATURES] == 0) and np.any(f[2 * HAND_FEATURES:] != 0)


def test_low_visibility_pose_points_are_zeroed():
    fl = make_frame_landmarks({})
    fl.pose[25:, 3] = 0.1
    f = frame_to_features(fl, CFG).reshape(-1, 3)[42:]
    assert np.all(f[25:] == 0) and np.any(f[:25] != 0)


def test_normalisation_is_translation_and_scale_invariant():
    a = make_frame_landmarks({"Left": hand(0.5, 0.4)})
    b = make_frame_landmarks({"Left": hand(0.5, 0.4)})
    # move and shrink the whole person in the image (shoulders + hand)
    b.pose[:, 0] = 0.3 + (b.pose[:, 0] - 0.5) * 0.5 + 0.0
    b.pose[:, 1] = 0.3 + (b.pose[:, 1] - 0.5) * 0.5
    h = b.hands["Left"].copy()
    h[:, 0] = 0.3 + (h[:, 0] - 0.5) * 0.5
    h[:, 1] = 0.3 + (h[:, 1] - 0.5) * 0.5
    b.hands["Left"] = h
    fa, fb = frame_to_features(a, CFG), frame_to_features(b, CFG)
    xy = lambda f: f[:HAND_FEATURES].reshape(21, 3)[:, :2]
    assert np.allclose(xy(fa), xy(fb), atol=1e-4)


def test_aspect_ratio_handled_in_pixels():
    # same physical geometry captured at 16:9 vs 4:3 gives the same hand x,y features
    a = make_frame_landmarks({"Left": hand()}, w=640, h=480)
    b = make_frame_landmarks({"Left": hand()}, w=640, h=360)
    b.pose[:, 1] = 0.5 + (b.pose[:, 1] - 0.5) * 480 / 360
    hb = b.hands["Left"].copy(); hb[:, 1] = 0.5 + (hb[:, 1] - 0.5) * 480 / 360; b.hands["Left"] = hb
    fa, fb = frame_to_features(a, CFG), frame_to_features(b, CFG)
    assert np.allclose(fa[:63].reshape(21, 3)[:, :2], fb[:63].reshape(21, 3)[:, :2], atol=1e-3)


def test_no_pose_uses_fallback_reference():
    f = frame_to_features(make_frame_landmarks({"Left": hand()}, pose=False), CFG)
    assert np.all(np.isfinite(f)) and np.any(f != 0)


def test_resample_fixed_length_and_float32():
    ts = np.arange(50) * 66.0
    frames = np.random.rand(50, 225).astype(np.float32)
    s = resample_sequence(ts, frames, 30)
    assert s.shape == (30, 225) and s.dtype == np.float32
    assert np.allclose(s[0], frames[0]) and np.allclose(s[-1], frames[-1])


def test_temporal_sampling_is_fps_independent():
    """The same 2-second movement at 10 fps and at 30 fps gives (almost) the same sequence."""
    def motion(t):
        v = np.zeros(225, np.float32); v[0] = np.sin(t / 300.0); return v
    t10 = np.arange(0, 2000.1, 100.0)
    t30 = np.arange(0, 2000.1, 1000 / 30)
    s10 = resample_sequence(t10, np.stack([motion(t) for t in t10]), 30)
    s30 = resample_sequence(t30, np.stack([motion(t) for t in t30]), 30)
    assert np.max(np.abs(s10[:, 0] - s30[:, 0])) < 0.2


def test_empty_input_gives_zeros():
    assert np.all(resample_sequence([], np.zeros((0, 225)), 30) == 0)


def test_validate_rejects_bad_sequences():
    with pytest.raises(ValueError):
        validate_sequence(np.zeros((29, 225), np.float32), CFG)
    with pytest.raises(ValueError):
        validate_sequence(np.zeros((30, 225), np.float64), CFG)
    bad = np.zeros((30, 225), np.float32); bad[3, 3] = np.nan
    with pytest.raises(ValueError):
        validate_sequence(bad, CFG)


def test_frames_to_sequence_window():
    ts = np.arange(0, 3000, 66.0)
    frames = np.tile(np.arange(len(ts), dtype=np.float32)[:, None], (1, 225))
    s = frames_to_sequence(ts, frames, CFG, start_ms=1000, end_ms=2000)
    assert s[0, 0] == pytest.approx(round(1000 / 66))
    assert s[-1, 0] == pytest.approx(round(2000 / 66))


def test_hand_presence():
    s = np.zeros((30, 225), np.float32); s[5, 10] = 1; s[6, 100] = 1; s[7, 200] = 1
    p = hand_presence(s)
    assert p[5] and p[6] and not p[7] and p.sum() == 2


def test_config_roundtrip():
    c = PreprocessingConfig(window_seconds=2.1)
    assert PreprocessingConfig.from_dict({**c.to_dict(), "unknown": 1}) == c
