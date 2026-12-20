"""
OPTIONAL offline speech fallback with pyttsx3 (Windows SAPI5 voices).
The main speech output is the browser's Speech Synthesis API; this is only used when the
user picks "Use computer speech (offline)" in Speech settings.
Speech plays on the computer running the backend (it is a local app). Runs in its own
thread so it never blocks camera frames or recognition.
"""
from __future__ import annotations

import logging
import threading
from typing import Optional

log = logging.getLogger("isl.speech")


class OfflineSpeech:
    def __init__(self):
        self._lock = threading.Lock()
        self.error: Optional[str] = None
        self._available: Optional[bool] = None

    def available(self) -> bool:
        if self._available is None:
            try:
                import pyttsx3
                eng = pyttsx3.init()
                eng.stop()
                self._available = True
            except Exception as e:
                self._available = False
                self.error = f"pyttsx3 unavailable: {type(e).__name__}: {e}"
        return self._available

    def speak(self, text: str, rate: Optional[int] = None) -> bool:
        if not self.available():
            return False

        def run():
            with self._lock:  # one utterance at a time
                try:
                    import pyttsx3
                    eng = pyttsx3.init()
                    if rate:
                        eng.setProperty("rate", rate)
                    eng.say(text)
                    eng.runAndWait()
                    eng.stop()
                except Exception as e:
                    self.error = f"{type(e).__name__}: {e}"
                    log.warning("offline speech failed: %s", self.error)

        threading.Thread(target=run, name="offline-speech", daemon=True).start()
        return True
