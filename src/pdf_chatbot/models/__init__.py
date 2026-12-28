"""Model package: embedders and chat models.

Default implementations live in :mod:`pdf_chatbot.models.ollama` (local Ollama /
LFM3-Omni + nomic-embed-text). Generic HTTP clients for bring-your-own-API are
in :mod:`pdf_chatbot.models.custom`. Factory functions for wiring providers are
in :mod:`pdf_chatbot.models.factory`.
"""

from .factory import create_embedder, create_chat_model
from .ollama import OllamaEmbedder, OllamaChatModel
from .custom import HTTPEmbedder, HTTPChatModel
from .base import Embedder, ChatModel

__all__ = [
    "Embedder",
    "ChatModel",
    "OllamaEmbedder",
    "OllamaChatModel",
    "HTTPEmbedder",
    "HTTPChatModel",
    "create_embedder",
    "create_chat_model",
]
