"""Whisper speech-to-text implementation using faster-whisper.

OpenAI Whisper models run locally via the faster-whisper CTranslate2
backend. Supports many languages including Persian/Farsi.

Recommended models:

* ``tiny`` — ~39 MB, fast, lower accuracy
* ``base`` — ~74 MB, good balance
* ``small`` — ~244 MB, better accuracy
* ``medium`` — ~769 MB, high accuracy
* ``large-v3`` — ~1550 MB, best accuracy (slower)

For Persian/Farsi, ``small`` or ``medium`` is recommended.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import STT


class WhisperSTT(STT):
    """STT backed by faster-whisper (OpenAI Whisper, local inference)."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        language: Optional[str] = None,
    ):
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as exc:  # noqa: BLE001
            raise ImportError(
                "faster-whisper is not installed. "
                "Install it with: pip install faster-whisper"
            ) from exc

        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
        )
        self.language = language  # None = auto-detect

    # -- STT interface ---------------------------------------------------

    def transcribe(self, audio_path: Path) -> str:
        """Transcribe an audio file using faster-whisper."""
        segments, _info = self.model.transcribe(
            str(audio_path),
            language=self.language,
            vad_filter=True,
        )
        return "".join(segment.text for segment in segments).strip()

    @classmethod
    def is_available(cls) -> bool:
        """True if faster-whisper is installed."""
        try:
            import faster_whisper  # type: ignore

            return True
        except ImportError:
            return False


__all__ = ["WhisperSTT"]
