"""Uses REAL photos (Google MediaPipe sample images in tests/assets) and real MediaPipe models."""
import cv2
import numpy as np
import pytest

from ml.landmarks import LandmarkExtractor, iter_video_frames, video_info
from ml.preprocessing import HAND_FEATURES, PreprocessingConfig, frame_to_features
from tests.conftest import ASSETS

CFG = PreprocessingConfig()


def detect(img, n=3):
    with LandmarkExtractor(CFG) as ex:
        fl = None
        for i in range(n):
            fl = ex.process(img, i * 66.0)
    return fl


def test_two_real_hands_and_pose_detected():
    fl = detect(cv2.imread(str(ASSETS / "woman_hands.jpg")))
    assert fl.num_hands == 2 and fl.has_pose
    assert set(fl.hands) == {"Left", "Right"}
    assert fl.pose.shape == (33, 4)


def test_handedness_labels_are_deterministic_and_slots_distinct():
    """The same un-mirrored image always gives the same labels, and the two hands go to different slots."""
    img = cv2.imread(str(ASSETS / "woman_hands.jpg"))
    a, b = detect(img), detect(img)
    for lab in ("Left", "Right"):
        assert np.allclose(a.hands[lab], b.hands[lab], atol=1e-3)
    f = frame_to_features(a, CFG)
    assert np.any(f[:HAND_FEATURES] != 0) and np.any(f[HAND_FEATURES:2 * HAND_FEATURES] != 0)
    assert not np.allclose(f[:HAND_FEATURES], f[HAND_FEATURES:2 * HAND_FEATURES])


def test_mirroring_swaps_handedness_so_model_input_must_not_be_mirrored():
    img = cv2.imread(str(ASSETS / "thumb_up.jpg"))
    a, b = detect(img), detect(cv2.flip(img, 1))
    assert list(a.hands) != list(b.hands)
    fa, fb = frame_to_features(a, CFG), frame_to_features(b, CFG)
    assert np.any(fa[:HAND_FEATURES] != 0) != np.any(fb[:HAND_FEATURES] != 0)


def test_pose_only_image():
    fl = detect(cv2.imread(str(ASSETS / "pose.jpg")))
    assert fl.has_pose and fl.num_hands == 0


def test_blank_frame_has_no_landmarks():
    fl = detect(np.zeros((480, 640, 3), np.uint8))
    assert fl.num_hands == 0 and not fl.has_pose
    assert np.all(frame_to_features(fl, CFG) == 0)


def test_non_increasing_timestamps_are_safe():
    img = cv2.imread(str(ASSETS / "thumb_up.jpg"))
    with LandmarkExtractor(CFG) as ex:
        ex.process(img, 100.0)
        ex.process(img, 100.0)   # same timestamp must not crash MediaPipe VIDEO mode
        ex.process(img, 50.0)


@pytest.fixture
def synthetic_video(tmp_path):
    p = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
    for i in range(60):
        fr = np.full((240, 320, 3), 40, np.uint8)
        cv2.circle(fr, (20 + 4 * i, 120), 15, (255, 255, 255), -1)
        w.write(fr)
    w.release()
    return p


def test_video_decoding_and_fps_sampling(synthetic_video):
    info = video_info(synthetic_video)
    assert info["readable"] and info["frame_count"] == 60 and info["fps"] == pytest.approx(30, abs=0.5)
    frames = list(iter_video_frames(synthetic_video, processing_fps=15))
    assert 29 <= len(frames) <= 31                           # 2 s at 15 fps
    ts = [t for t, _ in frames]
    assert all(b > a for a, b in zip(ts, ts[1:]))
    assert np.allclose(np.diff(ts), 1000 / 15, atol=34)


def test_unreadable_video(tmp_path):
    p = tmp_path / "bad.mov"
    p.write_bytes(b"not a video")
    assert video_info(p)["readable"] is False
