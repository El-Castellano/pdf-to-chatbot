from fastapi.testclient import TestClient

from pdf_chatbot.config import AppConfig, ChatModelConfig, EmbedderConfig, LanguageConfig, PathConfig, RAGConfig, VoiceConfig
from pdf_chatbot.web.app import create_app


class FakeEmbedder:
    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class FakeChat:
    def chat(self, messages, temperature=0.3):
        return "ok"

    def chat_stream(self, messages, temperature=0.3):
        yield "ok"


def make_client():
    cfg = AppConfig(
        embedder=EmbedderConfig(),
        chat=ChatModelConfig(),
        rag=RAGConfig(),
        paths=PathConfig(pdf_path="data/nope.pdf", md_path="data/nope.md", index_dir="rag_index_test"),
        voice=VoiceConfig(),
        language=LanguageConfig(),
    )
    return TestClient(create_app(config=cfg, embedder=FakeEmbedder(), chat_model=FakeChat()))


def test_settings_roundtrip_custom_api_key_never_echoed():
    client = make_client()
    payload = {
        "chat": {
            "provider": "custom",
            "base_url": "http://localhost:11434",
            "endpoint": "https://api.example.com/v1/chat/completions",
            "model": "gpt-4o-mini",
            "api_key": "secret-key-123",
        },
        "embedder": {"provider": "ollama", "base_url": "http://localhost:11434", "model": "nomic-embed-text:latest"},
    }
    resp = client.post("/api/settings", json=payload)
    assert resp.status_code == 200, resp.text
    assert "secret-key-123" not in resp.text
    body = resp.json()
    assert body["chat"]["provider"] == "custom"
    assert body["chat"]["model"] == "gpt-4o-mini"
    assert body["chat"]["has_api_key"] is True

    got = client.get("/api/settings")
    assert "secret-key-123" not in got.text
    assert got.json()["chat"]["has_api_key"] is True


def test_settings_custom_requires_endpoint():
    client = make_client()
    resp = client.post(
        "/api/settings",
        json={
            "chat": {"provider": "custom", "endpoint": None},
            "embedder": {"provider": "ollama"},
        },
    )
    assert resp.status_code == 400


def test_upload_rejects_non_pdf_and_chat_validates_message():
    client = make_client()
    assert client.post("/api/documents", files={"file": ("x.txt", b"hi", "text/plain")}).status_code == 400
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
