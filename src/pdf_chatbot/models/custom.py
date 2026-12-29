"""Generic HTTP clients for plugging in your own embedder / chat model API.

These are provider-agnostic: point them at any endpoint (OpenAI-compatible,
Anthropic, Azure, a private endpoint, etc.) via environment variables or
constructor arguments.

Example (OpenAI-compatible chat API)::

    from pdf_chatbot.models.custom import HTTPChatModel
    llm = HTTPChatModel(
        endpoint="https://api.example.com/v1/chat/completions",
        api_key="sk-...",
        model="gpt-4o",
    )
    answer = llm.chat([{"role": "user", "content": "Hello!"}])

Example (custom embedder)::

    from pdf_chatbot.models.custom import HTTPEmbedder
    emb = HTTPEmbedder(
        endpoint="https://api.example.com/v1/embeddings",
        api_key="sk-...",
        model="text-embedding-3-small",
    )
    vectors = emb.embed(["hello world"])
"""

from __future__ import annotations

import json
from typing import Iterator, List, Dict, Optional
import requests

from .base import Embedder, ChatModel


class HTTPEmbedder(Embedder):
    """Generic embedder that POSTs texts to an arbitrary HTTP endpoint.

    The request body and response parsing are deliberately simple so you can
    subclass and override :meth:`_build_request` / :meth:`_parse_response` to
    match your API's contract.
    """

    def __init__(
        self,
        endpoint: str,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: int = 120,
    ):
        self.endpoint = endpoint
        self.api_key = api_key
        self.model = model
        self.headers = dict(headers or {})
        if api_key:
            self.headers.setdefault("Authorization", f"Bearer {api_key}")
        self.headers.setdefault("Content-Type", "application/json")
        self.timeout = timeout

    def _build_request(self, texts: List[str]) -> dict:
        """Override this to match your API's request format."""
        payload: dict = {"input": texts}
        if self.model:
            payload["model"] = self.model
        return payload

    def _parse_response(self, data: dict, n_texts: int) -> List[List[float]]:
        """Override this to match your API's response format.

        Default assumes OpenAI-compatible shape:
        {"data": [{"embedding": [...]}, ...]}
        """
        vectors: List[List[float]] = []
        for item in data.get("data", []):
            vec = item.get("embedding") or item.get("vector") or item.get("embedding_vector")
            if vec is None:
                raise ValueError(f"Could not find embedding in response item: {item!r}")
            vectors.append(vec)
        if len(vectors) != n_texts:
            raise ValueError(
                f"Expected {n_texts} embeddings, got {len(vectors)}"
            )
        return vectors

    def embed(self, texts: List[str]) -> List[List[float]]:
        payload = self._build_request(texts)
        resp = requests.post(
            self.endpoint,
            json=payload,
            headers=self.headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return self._parse_response(resp.json(), len(texts))


class HTTPChatModel(ChatModel):
    """Generic chat model that POSTs messages to an arbitrary HTTP endpoint.

    Defaults to an OpenAI-compatible ``/v1/chat/completions`` contract.
    Override :meth:`_build_request` / :meth:`_parse_response` for other APIs.
    """

    def __init__(
        self,
        endpoint: str,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: int = 300,
    ):
        self.endpoint = endpoint
        self.api_key = api_key
        self.model = model
        self.headers = dict(headers or {})
        if api_key:
            self.headers.setdefault("Authorization", f"Bearer {api_key}")
        self.headers.setdefault("Content-Type", "application/json")
        self.timeout = timeout

    def _build_request(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
    ) -> dict:
        """Override this to match your API's request format."""
        payload: dict = {
            "messages": messages,
            "temperature": temperature,
        }
        if self.model:
            payload["model"] = self.model
        return payload

    def _parse_response(self, data: dict) -> str:
        """Override this to match your API's response format.

        Default assumes OpenAI-compatible shape:
        {"choices": [{"message": {"content": "..."}}]}
        """
        choices = data.get("choices", [])
        if not choices:
            raise ValueError(f"No choices in response: {data!r}")
        message = choices[0].get("message", {})
        content = message.get("content")
        if content is None:
            content = choices[0].get("text")
        if content is None:
            raise ValueError(f"Could not find content in response: {data!r}")
        return str(content).strip()

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
    ) -> str:
        payload = self._build_request(messages, temperature)
        resp = requests.post(
            self.endpoint,
            json=payload,
            headers=self.headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return self._parse_response(resp.json())

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
    ) -> Iterator[str]:
        """Stream chat completion tokens from an OpenAI-compatible endpoint.

        Defaults to OpenAI-compatible SSE streaming format.
        Override :meth:`_parse_stream_chunk` for other APIs.
        """
        payload = self._build_request(messages, temperature)
        payload["stream"] = True
        resp = requests.post(
            self.endpoint,
            json=payload,
            headers=self.headers,
            stream=True,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            line_text = line.decode("utf-8") if isinstance(line, bytes) else line
            if line_text.startswith("data:"):
                data_str = line_text[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                content = self._parse_stream_chunk(data)
                if content:
                    yield content

    def _parse_stream_chunk(self, data: dict) -> str:
        """Override this to match your API's streaming response format.

        Default assumes OpenAI-compatible SSE shape:
        {"choices": [{"delta": {"content": "..."}}]}
        """
        choices = data.get("choices", [])
        if not choices:
            return ""
        delta = choices[0].get("delta", {})
        return delta.get("content", "") or ""


__all__ = ["HTTPEmbedder", "HTTPChatModel"]
