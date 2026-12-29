"""pyttsx3 text-to-speech implementation.

Uses the system's native TTS (SAPI on Windows, NSSpeechSynthesizer on
macOS, espeak on Linux) via the pyttsx3 library. Fully offline, no API
key required.
"""

from __future__ import annotations

from typing import Optional

import pyttsx3

from .base import TTS


class Pyttsx3TTS(TTS):
    """TTS backed by pyttsx3 (system-native voices)."""

    def __init__(self, rate: int = 170, voice_id: Optional[str] = None):
        self._engine: Optional[pyttsx3.Engine] = None
        self.rate = rate
        self.voice_id = voice_id

    @property
    def engine(self) -> pyttsx3.Engine:
        if self._engine is None:
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self.rate)
            if self.voice_id:
                self._engine.setProperty("voice", self.voice_id)
        return self._engine

    # -- TTS interface ---------------------------------------------------

    def speak(self, text: str) -> None:
        """Speak text aloud using pyttsx3."""
        print(f"\nCHATBOT: {text}")
        try:
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as exc:  # noqa: BLE001
            print(f"[TTS error: {exc}]")

    @classmethod
    def is_available(cls) -> bool:
        """True if pyttsx3 can initialize an engine."""
        try:
            import pyttsx3  # type: ignore
            _ = pyttsx3.init()
            return True
        except Exception:
            return False


__all__ = ["Pyttsx3TTS"]
