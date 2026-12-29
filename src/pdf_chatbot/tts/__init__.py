"""Text-to-speech modules."""

from .base import TTS
from .pyttsx3 import Pyttsx3TTS

__all__ = ["TTS", "Pyttsx3TTS"]


def create_tts(
    provider: str = "pyttsx3",
    **kwargs,
) -> TTS:
    """Factory function to create a TTS instance.

    Args:
        provider: ``"pyttsx3"`` (default, system-native voices).
        **kwargs: Passed to the TTS constructor.

    Returns:
        A configured TTS instance.
    """
    if provider == "pyttsx3":
        return Pyttsx3TTS(**kwargs)
    raise ValueError(f"Unknown TTS provider: {provider!r}")
