"""Abstract base classes for the two pluggable models:

* :class:`Embedder` — turns text into vectors (for RAG retrieval)
* :class:`ChatModel` — turns messages into a text answer (the chatbot brain)

Users who want to bring their own API should subclass these (or use the generic
HTTP clients in :mod:`pdf_chatbot.models.custom`) and wire them in via
:func:`pdf_chatbot.models.factory.create_embedder` /
:func:`pdf_chatbot.models.factory.create_chat_model`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator, List, Dict


class Embedder(ABC):
    """Text embedding model.

    Implementations must turn a list of strings into a list of vector
    embeddings (one vector per input text).
    """

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts.

        Args:
            texts: A list of text strings to embed.

        Returns:
            A list of embedding vectors, one per input text, each a list of
            floats. The i-th vector corresponds to texts[i].
        """
        raise NotImplementedError


class ChatModel(ABC):
    """Chat / language model.

    Implementations must take a list of message dicts (with ``role`` and
    ``content`` keys) and return a text string response.
    """

    @abstractmethod
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
    ) -> str:
        """Generate a chat completion.

        Args:
            messages: Conversation history, each item a dict with ``role``
                ("system", "user", "assistant") and ``content``.
            temperature: Sampling temperature (0 = deterministic).

        Returns:
            The model's text response.
        """
        raise NotImplementedError

    @abstractmethod
    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
    ) -> Iterator[str]:
        """Stream chat completion tokens as they arrive.

        Args:
            messages: Conversation history, each item a dict with ``role``
                ("system", "user", "assistant") and ``content``.
            temperature: Sampling temperature (0 = deterministic).

        Yields:
            Text chunks as the model generates them.
        """
        raise NotImplementedError


__all__ = ["Embedder", "ChatModel"]
