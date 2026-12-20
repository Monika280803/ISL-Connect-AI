"""
MediaPipe Tasks landmark extraction (hands + upper body pose).

One `LandmarkExtractor` holds a HandLandmarker and a PoseLandmarker in VIDEO mode.
VIDEO mode keeps tracking state between frames, so:
  * offline: create one extractor per video (timestamps restart at 0)
  * live:    create one extractor per recognition session (never per frame)

The same class is used offline and live so the detections are produced identically.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .preprocessing import FrameLandmarks, PreprocessingConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HAND_MODEL = PROJECT_ROOT / "models" / "pretrained" / "hand_landmarker.task"
POSE_MODEL = PROJECT_ROOT / "models" / "pretrained" / "pose_landmarker_lite.task"

# Connections used by the frontend overlay (also exported via the API)
HAND_CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
POSE_CONNECTIONS = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]


def resize_to_width(frame_bgr: np.ndarray, width: int) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w == width:
        return frame_bgr
    new_h = max(1, int(round(h * width / w)))
    interp = cv2.INTER_AREA if w > width else cv2.INTER_LINEAR
    return cv2.resize(frame_bgr, (width, new_h), interpolation=interp)


class LandmarkExtractor:
    def __init__(self, cfg: PreprocessingConfig,
                 hand_model: Path = HAND_MODEL, pose_model: Path = POSE_MODEL):
        for p in (hand_model, pose_model):
            if not Path(p).exists():
                raise FileNotFoundError(f"MediaPipe model missing: {p}. Run scripts/setup (download_models).")
        self.cfg = cfg
        hand_opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(hand_model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=cfg.num_hands,
            min_hand_detection_confidence=cfg.min_hand_detection_confidence,
            min_hand_presence_confidence=cfg.min_hand_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        pose_opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(pose_model)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=cfg.min_pose_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        self._hands = vision.HandLandmarker.create_from_options(hand_opts)
        self._pose = vision.PoseLandmarker.create_from_options(pose_opts)
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: float) -> FrameLandmarks:
        """Detect landmarks on one BGR frame (OpenCV order). Frame must NOT be mirrored."""
        frame = resize_to_width(frame_bgr, self.cfg.frame_width)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        ts = int(timestamp_ms)
        if ts <= self._last_ts:  # MediaPipe VIDEO mode requires strictly increasing timestamps
            ts = self._last_ts + 1
        self._last_ts = ts

        hand_res = self._hands.detect_for_video(image, ts)
        pose_res = self._pose.detect_for_video(image, ts)

        hands: dict = {}
        for lms, handed in zip(hand_res.hand_landmarks, hand_res.handedness):
            label = handed[0].category_name  # "Left" or "Right"
            score = handed[0].score
            arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            # if MediaPipe returns two hands with the same label keep the more confident one
            if label in hands and hands[label][1] >= score:
                continue
            hands[label] = (arr, score)
        pose = None
        if pose_res.pose_landmarks:
            pose = np.array([[p.x, p.y, p.z, p.visibility if p.visibility is not None else 0.0]
                             for p in pose_res.pose_landmarks[0]], dtype=np.float32)
        h, w = frame.shape[:2]
        return FrameLandmarks(timestamp_ms=float(timestamp_ms), image_width=w, image_height=h,
                              hands={k: v[0] for k, v in hands.items()}, pose=pose)

    def close(self):
        for d in (self._hands, self._pose):
            try:
                d.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def iter_video_frames(path: Path, processing_fps: float):
    """Decode a video with OpenCV, yielding (timestamp_ms, frame_bgr) at most `processing_fps` per second.

    Timestamps come from the frame index and the container FPS (CAP_PROP_POS_MSEC is
    unreliable for some .MOV files)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if not (1.0 <= fps <= 240.0):
        fps = 25.0
    step_ms = 1000.0 / processing_fps
    next_ts = 0.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = idx * 1000.0 / fps
            idx += 1
            if ts + 1e-6 >= next_ts:
                next_ts += step_ms
                while next_ts <= ts:
                    next_ts += step_ms
                yield ts, frame
    finally:
        cap.release()


def video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return {"readable": False}
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, frame = cap.read()
        return {
            "readable": bool(ok),
            "fps": round(fps, 3),
            "frame_count": n,
            "duration_s": round(n / fps, 3) if fps > 0 else None,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        cap.release()


def extract_video_landmarks(path: Path, cfg: PreprocessingConfig):
    """Return list[FrameLandmarks] for a whole video (fresh extractor = fresh tracking state)."""
    out = []
    with LandmarkExtractor(cfg) as ex:
        for ts, frame in iter_video_frames(path, cfg.processing_fps):
            out.append(ex.process(frame, ts))
    return out
