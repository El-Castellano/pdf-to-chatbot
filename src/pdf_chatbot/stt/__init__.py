"""Speech-to-text modules."""

from .base import STT
from .tinyasr import TinyASRSTT
from .whisper import WhisperSTT

__all__ = ["STT", "TinyASRSTT", "WhisperSTT"]


def create_stt(
    provider: str = "whisper",
    **kwargs,
) -> STT:
    """Factory function to create an STT instance.

    Args:
        provider: ``"whisper"`` (faster-whisper, default) or
            ``"tinyasr"`` (Telegram's TinyASR).
        **kwargs: Passed to the STT constructor.

    Returns:
        A configured STT instance.
    """
    if provider == "whisper":
        return WhisperSTT(**kwargs)
    if provider == "tinyasr":
        return TinyASRSTT(**kwargs)
    raise ValueError(f"Unknown STT provider: {provider!r}")
