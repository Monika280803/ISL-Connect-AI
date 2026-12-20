"""Local OpenCV fallback camera with a MOCKED cv2.VideoCapture (no real hardware here)."""
import time

import numpy as np

from app.services import camera as cam_mod


class FakeCap:
    instances = []

    def __init__(self, index, api, opens=True, frames=True, dark=False):
        self.api, self.opens, self.frames, self.dark = api, opens, frames, dark
        self.released = False
        FakeCap.instances.append(self)

    def isOpened(self): return self.opens
    def set(self, *a): return True

    def read(self):
        if not self.frames:
            return False, None
        fr = np.zeros((480, 640, 3), np.uint8) if self.dark else np.random.randint(0, 255, (480, 640, 3), np.uint8)
        return True, fr

    def release(self): self.released = True


def patch(monkeypatch, behaviour):
    FakeCap.instances = []
    monkeypatch.setattr(cam_mod, "candidate_backends", lambda: [("A", 1), ("B", 2), ("C", 3)])
    monkeypatch.setattr(cam_mod.cv2, "VideoCapture", lambda i, api: FakeCap(i, api, **behaviour.get(api, {})))


def test_falls_back_to_next_backend_and_stops_cleanly(monkeypatch):
    patch(monkeypatch, {1: {"opens": False}, 2: {"frames": False}})
    c = cam_mod.LocalCamera(first_frame_timeout_s=0.3)
    st = c.start()
    assert st["active"] and st["backend"] == "C"
    assert FakeCap.instances[0].released and FakeCap.instances[1].released
    time.sleep(0.1)
    frame, ts, n = c.latest()
    assert frame is not None and n > 0
    assert c.latest_jpeg()[:2] == b"\xff\xd8"
    c.stop()
    assert not c.active and FakeCap.instances[2].released and c.latest()[0] is None


def test_open_but_black_frames_is_not_ready(monkeypatch):
    patch(monkeypatch, {1: {"dark": True}, 2: {"dark": True}, 3: {"dark": True}})
    c = cam_mod.LocalCamera(first_frame_timeout_s=0.2)
    st = c.start()
    assert not st["active"] and "no usable frames" in st["error"]
    assert all(i.released for i in FakeCap.instances)


def test_double_start_does_not_open_twice(monkeypatch):
    patch(monkeypatch, {})
    c = cam_mod.LocalCamera(first_frame_timeout_s=0.3)
    c.start(); n = len(FakeCap.instances); c.start()
    assert len(FakeCap.instances) == n
    c.stop()
