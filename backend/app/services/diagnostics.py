"""Small rolling FPS meter used by sessions."""
from __future__ import annotations

import time
from collections import deque


class FpsMeter:
    def __init__(self, window_s: float = 3.0):
        self.window_s = window_s
        self.times: deque = deque(maxlen=512)

    def tick(self, now: float | None = None) -> None:
        self.times.append(time.monotonic() if now is None else now)

    @property
    def fps(self) -> float:
        if len(self.times) < 2:
            return 0.0
        now = self.times[-1]
        recent = [t for t in self.times if now - t <= self.window_s]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        return (len(recent) - 1) / span if span > 0 else 0.0
