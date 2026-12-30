"""Configuration for pdf-chatbot.

Reads from environment variables (and a `.env` file if python-dotenv is
available) with sensible defaults pointing at the local Ollama stack.
All values can be overridden per-instance when constructing models directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def _getenv(key: str, default: Optional[str] = None) -> Optional[str]:
    return os.getenv(key, default)


def _getenv_bool(key: str, default: bool = False) -> bool:
    val = _getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _getenv_float(key: str, default: float) -> float:
    val = _getenv(key)
    if val is None:
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _getenv_int(key: str, default: int) -> int:
    val = _getenv(key)
    if val is None:
        return default
    try:
        return int(val)
    except ValueError:
        return default


@dataclass
class EmbedderConfig:
    provider: str = "ollama"
    base_url: str = "http://localhost:11434"
    model: str = "nomic-embed-text:latest"
    api_endpoint: Optional[str] = None
    api_key: Optional[str] = None
    api_model: Optional[str] = None

    @classmethod
    def from_env(cls) -> "EmbedderConfig":
        return cls(
            provider=_getenv("EMBEDDER_PROVIDER", "ollama"),
            base_url=_getenv("EMBEDDER_BASE_URL", "http://localhost:11434"),
            model=_getenv("EMBEDDER_MODEL", "nomic-embed-text:latest"),
            api_endpoint=_getenv("EMBEDDER_API_ENDPOINT"),
            api_key=_getenv("EMBEDDER_API_KEY"),
            api_model=_getenv("EMBEDDER_API_MODEL"),
        )


@dataclass
class ChatModelConfig:
    provider: str = "ollama"
    base_url: str = "http://localhost:11434"
    model: str = "lfm3-omni:latest"
    api_endpoint: Optional[str] = None
    api_key: Optional[str] = None
    api_model: Optional[str] = None
    max_tokens: int = 2048
    # Ollama "think" flag for reasoning models (Qwen3.5 etc.).
    # None = server default; false disables hidden reasoning (much faster).
    think: Optional[bool] = False

    @classmethod
    def from_env(cls) -> "ChatModelConfig":
        think_raw = _getenv("LLM_THINK")
        think: Optional[bool]
        if think_raw is None:
            think = False
        else:
            think = think_raw.strip().lower() in {"1", "true", "yes", "on"}
        return cls(
            provider=_getenv("LLM_PROVIDER", "ollama"),
            base_url=_getenv("LLM_BASE_URL", "http://localhost:11434"),
            model=_getenv("LLM_MODEL", "lfm3-omni:latest"),
            api_endpoint=_getenv("LLM_API_ENDPOINT"),
            api_key=_getenv("LLM_API_KEY"),
            api_model=_getenv("LLM_API_MODEL"),
            max_tokens=_getenv_int("LLM_MAX_TOKENS", 2048),
            think=think,
        )


@dataclass
class RAGConfig:
    sim_threshold: float = 0.45
    max_context_chunks: int = 40
    chunk_chars: int = 900
    chunk_overlap: int = 150

    @classmethod
    def from_env(cls) -> "RAGConfig":
        return cls(
            sim_threshold=_getenv_float("RAG_SIM_THRESHOLD", 0.45),
            max_context_chunks=_getenv_int("RAG_MAX_CONTEXT_CHUNKS", 40),
            chunk_chars=_getenv_int("RAG_CHUNK_CHARS", 900),
            chunk_overlap=_getenv_int("RAG_CHUNK_OVERLAP", 150),
        )


@dataclass
class PathConfig:
    pdf_path: str = "data/Book - Chapter 8.pdf"
    md_path: str = "data/Book - Chapter 8.md"
    index_dir: str = "rag_index"

    @classmethod
    def from_env(cls) -> "PathConfig":
        return cls(
            pdf_path=_getenv("PDF_PATH", "data/Book - Chapter 8.pdf"),
            md_path=_getenv("MD_PATH", "data/Book - Chapter 8.md"),
            index_dir=_getenv("INDEX_DIR", "rag_index"),
        )


@dataclass
class VoiceConfig:
    rate: int = 170
    tts_provider: str = "pyttsx3"
    stt_provider: str = "whisper"
    stt_model: str = "small"
    stt_language: Optional[str] = None  # None = auto-detect
    stt_model_pack: str = "en-fa"  # TinyASR model pack (English + Persian)

    @classmethod
    def from_env(cls) -> "VoiceConfig":
        return cls(
            rate=_getenv_int("VOICE_RATE", 170),
            tts_provider=_getenv("TTS_PROVIDER", "pyttsx3"),
            stt_provider=_getenv("STT_PROVIDER", "whisper"),
            stt_model=_getenv("STT_MODEL", "small"),
            stt_language=_getenv("STT_LANGUAGE"),
            stt_model_pack=_getenv("STT_MODEL_PACK", "en-fa"),
        )


@dataclass
class LanguageConfig:
    code: str = "en"  # "en" or "fa"
    khatkhan_command: str = "khatkhan"
    nastaliq: bool = False

    @classmethod
    def from_env(cls) -> "LanguageConfig":
        return cls(
            code=_getenv("LANGUAGE_CODE", "en"),
            khatkhan_command=_getenv("KHATKHAN_COMMAND", "khatkhan"),
            nastaliq=_getenv_bool("KHATKHAN_NASTALIQ", False),
        )


@dataclass
class AppConfig:
    embedder: EmbedderConfig
    chat: ChatModelConfig
    rag: RAGConfig
    paths: PathConfig
    voice: VoiceConfig
    language: LanguageConfig

    @classmethod
    def from_env(cls) -> "AppConfig":
        return cls(
            embedder=EmbedderConfig.from_env(),
            chat=ChatModelConfig.from_env(),
            rag=RAGConfig.from_env(),
            paths=PathConfig.from_env(),
            voice=VoiceConfig.from_env(),
            language=LanguageConfig.from_env(),
        )
