"""Web UI package for pdf-chatbot.

A FastAPI-based local web interface with:
- Language selector (English / Farsi)
- Chat functionality with RAG + cited sources
- Configurable host and port via environment variables
- Optional voice (STT/TTS) toggle
"""

from .app import app, create_app, run

__all__ = ["app", "create_app", "run"]
