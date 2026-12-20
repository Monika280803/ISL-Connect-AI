"""
OPTIONAL local OpenCV camera fallback (use only if the browser camera does not work).

A single background thread opens the laptop camera with OpenCV, trying Windows back-ends
in order (DirectShow, Media Foundation, default). It keeps ONLY the latest frame in memory
(nothing is recorded). The browser shows it through an MJPEG stream and the recognition
WebSocket can read the latest frame from it.

Never use this at the same time as the browser camera: the frontend stops one before
starting the other, and Windows usually allows only one application per camera.
"""
from __future__ import annotations

import logging
import platform
import threading
import time
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger("isl.camera")


def candidate_backends() -> list[tuple[str, int]]:
    if platform.system() == "Windows":
        return [("DirectShow", cv2.CAP_DSHOW), ("Media Foundation", cv2.CAP_MSMF), ("Default", cv2.CAP_ANY)]
    if platform.system() == "Linux":
        return [("V4L2", cv2.CAP_V4L2), ("Default", cv2.CAP_ANY)]
    return [("Default", cv2.CAP_ANY)]


class LocalCamera:
    def __init__(self, first_frame_timeout_s: float = 5.0):
        self.first_frame_timeout_s = first_frame_timeout_s
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_ts: float = 0.0
        self._frame_count = 0
        self.backend_name: Optional[str] = None
        self.error: Optional[str] = None

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, index: int = 0) -> dict:
        if self.active:
            return self.status()
        self.error = None
        errors = []
        for name, api in candidate_backends():
            cap = cv2.VideoCapture(index, api)
            if not cap.isOpened():
                errors.append(f"{name}: could not open")
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            # verify REAL frames arrive (an open device / LED is not proof of video)
            deadline = time.time() + self.first_frame_timeout_s
            ok_frame = False
            while time.time() < deadline:
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0 and float(frame.std()) > 1.0:
                    ok_frame = True
                    break
                time.sleep(0.05)
            if not ok_frame:
                errors.append(f"{name}: opened but no usable frames within {self.first_frame_timeout_s}s")
                cap.release()
                continue
            self._cap, self.backend_name = cap, name
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="local-camera", daemon=True)
            self._thread.start()
            log.info("Local camera started with %s", name)
            return self.status()
        self.error = "; ".join(errors) or "no camera back-end available"
        return self.status()

    def _loop(self):
        fails = 0
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                fails += 1
                if fails > 50:
                    self.error = "camera stopped delivering frames (disconnected?)"
                    break
                time.sleep(0.02)
                continue
            fails = 0
            with self._lock:
                self._frame = frame
                self._frame_ts = time.monotonic() * 1000.0
                self._frame_count += 1
        self._release()

    def latest(self) -> tuple[Optional[np.ndarray], float, int]:
        with self._lock:
            return (None if self._frame is None else self._frame.copy()), self._frame_ts, self._frame_count

    def latest_jpeg(self, quality: int = 75) -> Optional[bytes]:
        frame, _, _ = self.latest()
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None

    def _release(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        with self._lock:
            self._frame = None

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._thread = None
        self._release()
        self.backend_name = None
        return self.status()

    def status(self) -> dict:
        return {"active": self.active, "backend": self.backend_name, "frames": self._frame_count,
                "error": self.error}
