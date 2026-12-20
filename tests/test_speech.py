"""Offline speech fallback (mocked pyttsx3 - real audio must be checked manually)."""
import sys
import types

from app.services.speech import OfflineSpeech


def test_unavailable_engine_reports_error(monkeypatch):
    fake = types.ModuleType("pyttsx3")
    def boom():
        raise RuntimeError("no driver")
    fake.init = boom
    monkeypatch.setitem(sys.modules, "pyttsx3", fake)
    s = OfflineSpeech()
    assert s.speak("hello") is False
    assert "no driver" in s.error


def test_speaks_in_background_thread(monkeypatch):
    said = []
    class Eng:
        def say(self, t): said.append(t)
        def runAndWait(self): pass
        def stop(self): pass
        def setProperty(self, k, v): said.append((k, v))
    fake = types.ModuleType("pyttsx3"); fake.init = lambda: Eng()
    monkeypatch.setitem(sys.modules, "pyttsx3", fake)
    s = OfflineSpeech()
    assert s.speak("Hello", rate=150) is True
    import time
    for _ in range(50):
        if "Hello" in said:
            break
        time.sleep(0.02)
    assert ("rate", 150) in said and "Hello" in said
