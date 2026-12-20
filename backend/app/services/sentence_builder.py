"""Keeps the words accepted during one recognition session (history + undo/clear)."""
from __future__ import annotations

import time
from collections import deque


class SentenceBuilder:
    def __init__(self, max_history: int = 200):
        self.words: list[str] = []
        self.history: deque = deque(maxlen=max_history)

    def add(self, word: str) -> None:
        word = word.strip()
        if not word:
            return
        self.words.append(word)
        self.history.append({"word": word, "time": time.time()})

    def undo(self) -> str | None:
        return self.words.pop() if self.words else None

    def clear(self) -> None:
        self.words.clear()

    @property
    def text(self) -> str:
        return " ".join(self.words)
