"""Abstract base class for Speech-to-Text (STT) models.

Implementations must turn an audio file path into transcribed text.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class STT(ABC):
    """Speech-to-text model.

    Subclasses handle model downloading/loading and transcription of a
    single audio file into text.
    """

    @abstractmethod
    def transcribe(self, audio_path: Path) -> str:
        """Transcribe an audio file to text.

        Args:
            audio_path: Path to a WAV/MP3/OGG audio file (16 kHz mono
                preferred, but implementations may resample).

        Returns:
            The transcribed text string.
        """
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """Return True if the STT engine and model are ready to use."""
        raise NotImplementedError


__all__ = ["STT"]
