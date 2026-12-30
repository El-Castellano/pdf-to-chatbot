"""Factory functions to build embedders and chat models from config.

The default/recommended provider is ``ollama`` (local LFM3-Omni +
nomic-embed-text). Users can switch providers via config/environment or by
constructing models directly and passing them to the RAG / chatbot pipeline.
"""

from __future__ import annotations

from typing import Optional

from ..config import EmbedderConfig, ChatModelConfig
from .base import Embedder, ChatModel
from .ollama import OllamaEmbedder, OllamaChatModel
from .custom import HTTPEmbedder, HTTPChatModel


def create_embedder(
    provider: Optional[str] = None,
    config: Optional[EmbedderConfig] = None,
) -> Embedder:
    """Create an :class:`~pdf_chatbot.models.base.Embedder`.

    Args:
        provider: ``"ollama"`` or ``"custom"``. Defaults to the config's
            provider or ``"ollama"``.
        config: An :class:`~pdf_chatbot.config.EmbedderConfig`. If omitted,
            it is built from environment variables.

    Returns:
        A configured embedder instance.
    """
    if config is None:
        config = EmbedderConfig.from_env()
    provider = provider or config.provider or "ollama"

    if provider == "ollama":
        return OllamaEmbedder(
            base_url=config.base_url,
            model=config.model,
        )
    if provider == "custom":
        if not config.api_endpoint:
            raise ValueError(
                "EMBEDDER_API_ENDPOINT is required when EMBEDDER_PROVIDER=custom"
            )
        return HTTPEmbedder(
            endpoint=config.api_endpoint,
            api_key=config.api_key,
            model=config.api_model,
        )
    raise ValueError(f"Unknown embedder provider: {provider!r}")


def create_chat_model(
    provider: Optional[str] = None,
    config: Optional[ChatModelConfig] = None,
) -> ChatModel:
    """Create a :class:`~pdf_chatbot.models.base.ChatModel`.

    Args:
        provider: ``"ollama"`` or ``"custom"``. Defaults to the config's
            provider or ``"ollama"``.
        config: An :class:`~pdf_chatbot.config.ChatModelConfig`. If omitted,
            it is built from environment variables.

    Returns:
        A configured chat model instance.
    """
    if config is None:
        config = ChatModelConfig.from_env()
    provider = provider or config.provider or "ollama"

    if provider == "ollama":
        return OllamaChatModel(
            base_url=config.base_url,
            model=config.model,
            max_tokens=config.max_tokens,
            think=config.think,
        )
    if provider == "custom":
        if not config.api_endpoint:
            raise ValueError(
                "LLM_API_ENDPOINT is required when LLM_PROVIDER=custom"
            )
        return HTTPChatModel(
            endpoint=config.api_endpoint,
            api_key=config.api_key,
            model=config.api_model,
        )
    raise ValueError(f"Unknown chat model provider: {provider!r}")


__all__ = ["create_embedder", "create_chat_model"]
