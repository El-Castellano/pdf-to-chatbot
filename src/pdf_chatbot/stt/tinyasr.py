"""Telegram TinyASR speech-to-text implementation.

Uses Telegram's open-source TinyASR engine
(https://github.com/dkaraush/tinyasr, models at
https://huggingface.co/TelegramMessenger/TinyASR) for local, offline
speech recognition. 75 languages are supported including Persian/Farsi.

The tinyasr engine is a Rust library with a C API. This wrapper:

1. Downloads the quantized model pack (``*.tzf.gz``) and Silero VAD from
   Hugging Face.
2. Attempts to locate a pre-built ``asr_cli`` or ``tinyasr`` binary on
   ``PATH`` for transcription.
3. Falls back to clear setup instructions if no binary is found.

Model packs (default: ``en-fa`` for English + Persian):

* ``en-fa`` — English + Persian (recommended for this project)
* ``fa`` — Persian only
* See https://huggingface.co/TelegramMessenger/TinyASR/tree/main/models
  for all 38 language packs (~30–38 MiB each).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import requests

from ..config import AppConfig
from .base import STT

MODEL_REPO = "TelegramMessenger/TinyASR"
DEFAULT_MODEL_PACK = "en-fa"  # English + Persian
MODEL_URL_TEMPLATE = (
    "https://huggingface.co/{repo}/resolve/main/models/{pack}.tzf.gz"
)
VAD_URL_TEMPLATE = (
    "https://huggingface.co/{repo}/resolve/main/models/silero_vad.onnx.gz"
)


class TinyASRSTT(STT):
    """STT backed by Telegram's TinyASR engine.

    Requires the tinyasr CLI binary (``asr_cli`` or ``tinyasr``) on PATH.
    Model files are downloaded automatically on first use.
    """

    def __init__(
        self,
        model_pack: str = DEFAULT_MODEL_PACK,
        model_dir: Optional[Path] = None,
        threads: int = 4,
    ):
        self.model_pack = model_pack
        self.threads = threads
        self.model_dir = model_dir or Path.home() / ".cache" / "pdf-chatbot" / "stt" / "tinyasr"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.model_dir / f"{model_pack}.tzf.gz"
        self.vad_path = self.model_dir / "silero_vad.onnx.gz"

    # -- STT interface ---------------------------------------------------

    def transcribe(self, audio_path: Path) -> str:
        """Transcribe an audio file using the TinyASR CLI."""
        self._ensure_model()
        cli = self._find_cli()
        if cli is None:
            raise RuntimeError(
                "TinyASR CLI binary not found on PATH. "
                "Build from https://github.com/dkaraush/tinyasr "
                "(cargo build --release --features c-api) and ensure the "
                "binary is on PATH, or install a faster-whisper-based STT "
                "instead."
            )

        # tinyasr CLI expects 16 kHz mono WAV. Convert if needed.
        wav_path = self._to_wav16k(audio_path)

        # Build a manifest file (tab-separated: id<TAB>path)
        with tempfile.NamedTemporaryFile(
            "w", suffix=".tsv", delete=False, encoding="utf-8"
        ) as manifest:
            manifest.write(f"0\t{wav_path}\n")
            manifest_path = Path(manifest.name)

        try:
            result = subprocess.run(
                [
                    str(cli),
                    str(self.model_path),
                    str(self.vad_path),
                    str(manifest_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"TinyASR failed (exit {result.returncode}): {result.stderr}"
                )
            # Output format: id\ttranscript
            line = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
            parts = line.split("\t", 1)
            return parts[1] if len(parts) == 2 else line
        finally:
            manifest_path.unlink(missing_ok=True)

    @classmethod
    def is_available(cls) -> bool:
        """True if a TinyASR CLI binary is on PATH."""
        return shutil.which("asr_cli") is not None or shutil.which("tinyasr") is not None

    # -- internal helpers ------------------------------------------------

    def _ensure_model(self) -> None:
        """Download the model pack and VAD if missing."""
        if not self.model_path.exists():
            url = MODEL_URL_TEMPLATE.format(repo=MODEL_REPO, pack=self.model_pack)
            print(f"Downloading TinyASR model pack ({self.model_pack}) ...")
            self._download(url, self.model_path)
        if not self.vad_path.exists():
            url = VAD_URL_TEMPLATE.format(repo=MODEL_REPO)
            print("Downloading Silero VAD ...")
            self._download(url, self.vad_path)

    @staticmethod
    def _download(url: str, dest: Path) -> None:
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

    def _find_cli(self) -> Optional[Path]:
        for name in ("asr_cli", "tinyasr"):
            path = shutil.which(name)
            if path:
                return Path(path)
        return None

    @staticmethod
    def _to_wav16k(audio_path: Path) -> Path:
        """Convert an audio file to 16 kHz mono WAV using ffmpeg if needed."""
        import wave

        # Quick check: if it's already 16 kHz mono WAV, return as-is.
        try:
            with wave.open(str(audio_path), "rb") as w:
                if w.getframerate() == 16000 and w.getnchannels() == 1:
                    return audio_path
        except Exception:
            pass

        wav_path = audio_path.with_suffix(".wav")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(audio_path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ],
            capture_output=True,
            timeout=120,
        )
        return wav_path


__all__ = ["TinyASRSTT"]
