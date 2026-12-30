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
        max_tokens: int = 2048,
        think: bool | None = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        # Hard cap on generated tokens. Without it, a reasoning/thinking loop
        # (common with Qwen3-family models) can generate indefinitely and block
        # Ollama's single inference slot for every other request.
        self.max_tokens = max_tokens
        # Thinking models (e.g. Qwen3.5) spend most of their budget on hidden
        # reasoning by default, which starves the actual answer. ``think``
        # maps to Ollama's top-level "think" flag; None = server default.
        self.think = think

    def _payload(self, messages: List[Dict[str, str]], temperature: float, stream: bool) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "model": self.model,
            "stream": stream,
            "messages": messages,
            "options": {
                "temperature": temperature,
                "num_predict": self.max_tokens,
            },
        }
        if self.think is not None:
            payload["think"] = self.think
        return payload

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
    ) -> str:
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=self._payload(messages, temperature, stream=False),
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
            json=self._payload(messages, temperature, stream=True),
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
