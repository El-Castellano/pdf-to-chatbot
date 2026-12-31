"""Command-line interface for pdf-chatbot.

Subcommands:
    transcribe    PDF -> Markdown (vision transcription)
    build-index   Build the RAG index from the Markdown
    chat          Interactive voice/typed chatbot
    config        Print resolved configuration
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import AppConfig
from .models.factory import create_embedder
from .models.ollama import OllamaChatModel
from .ocr.khatkhan import KhatkhanOCR
from .pipeline.transcribe import run as transcribe_run
from . import rag as rag_mod
from .stt import create_stt
from .tts import create_tts
from .ui import ChatTUI
from .web import run as run_web


def _safe_str(s: str) -> str:
    """Make a string safe for console output on Windows (cp1252)."""
    return s.encode("ascii", "replace").decode("ascii")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdf-chatbot",
        description="Modular PDF-to-chatbot pipeline (local Ollama / LFM3-Omni).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_transcribe = sub.add_parser("transcribe", help="Transcribe PDF to Markdown")
    p_transcribe.add_argument("pdf", nargs="?", help="Path to PDF file")
    p_transcribe.add_argument("--md", help="Output Markdown path")
    p_transcribe.add_argument("--dpi", type=int, default=150, help="Render DPI")
    p_transcribe.add_argument(
        "--language",
        choices=["en", "fa"],
        default=None,
        help="Transcription language: en (vision LLM) or fa (khatkhan OCR for Farsi). Defaults to LANGUAGE_CODE in .env.",
    )

    p_index = sub.add_parser("build-index", help="Build the RAG index")
    p_index.add_argument("--md", help="Markdown file to index")

    p_chat = sub.add_parser("chat", help="Start the interactive chatbot")
    p_chat.add_argument(
        "--voice",
        action="store_true",
        default=None,
        help="Enable voice input (microphone + STT). Default: ON when STT_PROVIDER is set.",
    )
    p_chat.add_argument(
        "--no-voice",
        action="store_false",
        dest="voice",
        default=None,
        help="Disable voice input (typing only).",
    )
    p_chat.add_argument(
        "--no-tts",
        action="store_true",
        default=False,
        help="Disable text-to-speech (show answers as text only).",
    )

    p_web = sub.add_parser("web", help="Start the local web UI")
    p_web.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind the web server to (default: 127.0.0.1, localhost only)",
    )
    p_web.add_argument(
        "--port",
        type=int,
        default=48092,
        help="Port to bind the web server to (default: 48092). Must be 0-65535.",
    )

    p_config = sub.add_parser("config", help="Print resolved configuration")

    return parser


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    config = AppConfig.from_env()

    if args.command == "config":
        print("Embedder provider :", config.embedder.provider)
        print("Embedder model    :", config.embedder.model)
        print("Embedder base URL :", config.embedder.base_url)
        print("Chat provider     :", config.chat.provider)
        print("Chat model        :", config.chat.model)
        print("Chat base URL     :", config.chat.base_url)
        print("RAG threshold     :", config.rag.sim_threshold)
        print("RAG max chunks    :", config.rag.max_context_chunks)
        print("Language code     :", config.language.code)
        print("Khatkhan command  :", config.language.khatkhan_command)
        print("Khatkhan Nastaliq :", config.language.nastaliq)
        print("STT provider      :", config.voice.stt_provider)
        print("STT model         :", config.voice.stt_model)
        print("STT language      :", config.voice.stt_language)
        print("TTS provider      :", config.voice.tts_provider)
        print("TTS rate          :", config.voice.rate)
        print("PDF path          :", _safe_str(str(config.paths.pdf_path)))
        print("MD path           :", _safe_str(str(config.paths.md_path)))
        print("Index dir         :", _safe_str(str(config.paths.index_dir)))
        return 0

    if args.command == "transcribe":
        language = args.language or config.language.code

        pdf_path = Path(args.pdf) if args.pdf else Path(config.paths.pdf_path)
        md_path = Path(args.md) if args.md else Path(config.paths.md_path)

        if language == "fa":
            ocr = KhatkhanOCR(
                command=config.language.khatkhan_command,
                nastaliq=config.language.nastaliq,
            )
            if not ocr.is_available():
                print(
                    "ERROR: khatkhan CLI not found. Install with: "
                    "pip install 'khatkhan[convert]' && khatkhan fetch",
                    file=sys.stderr,
                )
                return 1
            transcribe_run(
                pdf_path, md_path, language="fa", ocr=ocr, dpi=args.dpi
            )
        else:
            chat_model = OllamaChatModel(
                base_url=config.chat.base_url, model=config.chat.model
            )
            transcribe_run(
                pdf_path, md_path, language="en", chat_model=chat_model, dpi=args.dpi
            )
        return 0

    if args.command == "build-index":
        md_path = Path(args.md) if args.md else Path(config.paths.md_path)
        index_dir = Path(config.paths.index_dir)
        embedder = create_embedder(config=config.embedder)
        rag_mod.build_index(md_path, index_dir, embedder, config.rag)
        return 0

    if args.command == "chat":
        # Determine voice mode
        if args.voice is not None:
            voice_enabled = args.voice
        else:
            voice_enabled = config.voice.stt_provider != "none"

        # Build STT only if voice is enabled
        stt = None
        if voice_enabled:
            try:
                stt = create_stt(
                    provider=config.voice.stt_provider,
                    model_size=config.voice.stt_model,
                    language=config.voice.stt_language,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[WARNING] Could not initialize STT: {exc}", file=sys.stderr)
                print("[INFO] Falling back to typing mode.", file=sys.stderr)
                voice_enabled = False

        # Build TTS unless disabled
        tts = None
        if not args.no_tts and config.voice.tts_provider != "none":
            try:
                tts = create_tts(
                    provider=config.voice.tts_provider,
                    rate=config.voice.rate,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[WARNING] Could not initialize TTS: {exc}", file=sys.stderr)
                print("[INFO] Falling back to text-only mode.", file=sys.stderr)

        tui = ChatTUI.from_config(
            config=config,
            stt=stt,
            tts=tts,
            voice_enabled=voice_enabled,
            tts_enabled=not args.no_tts,
        )
        tui.run()
        return 0

    if args.command == "web":
        run_web(host=args.host, port=args.port, config=config)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
