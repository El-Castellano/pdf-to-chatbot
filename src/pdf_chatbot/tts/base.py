"""Abstract base class for Text-to-Speech (TTS) models.

Implementations must turn a text string into spoken audio.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class TTS(ABC):
    """Text-to-speech model.

    Subclasses handle engine initialization and speaking a text string
    aloud (and optionally returning the audio data).
    """

    @abstractmethod
    def speak(self, text: str) -> None:
        """Speak text aloud.

        Args:
            text: The text to synthesize and speak.
        """
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """Return True if the TTS engine is ready to use."""
        raise NotImplementedError


__all__ = ["TTS"]
