"""Default model implementations backed by a local Ollama server.

These are the recommended setup: ``nomic-embed-text:latest`` for embeddings and
``lfm3-omni:latest`` for chat, both running on ``http://localhost:11434``.

Users can use these directly, or subclass them to tweak behavior (e.g. custom
headers, retries, timeouts) without rewriting the HTTP logic.
"""

from __future__ import annotations

import json
from typing import Iterator, List, Dict
import requests

from .base import Embedder, ChatModel


class OllamaEmbedder(Embedder):
    """Embed texts via Ollama's ``/api/embeddings`` endpoint.

    Default model: ``nomic-embed-text:latest``.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text:latest",
        timeout: int = 120,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def embed(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for text in texts:
            resp = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            vectors.append(resp.json()["embedding"])
        return vectors


class OllamaChatModel(ChatModel):
    """Chat via Ollama's ``/api/chat`` endpoint.

    Default model: ``lfm3-omni:latest`` (vision-capable omni model).
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "lfm3-omni:latest",
        timeout: int = 300,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
    ) -> str:
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "messages": messages,
                "options": {"temperature": temperature},
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
    ) -> Iterator[str]:
        """Stream chat response tokens as they arrive from Ollama.

        Yields text chunks as the model generates them.
        """
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": True,
                "messages": messages,
                "options": {"temperature": temperature},
            },
            stream=True,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            message = data.get("message", {})
            content = message.get("content", "")
            if content:
                yield content
            if data.get("done", False):
                break


__all__ = ["OllamaEmbedder", "OllamaChatModel"]
