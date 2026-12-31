from pdf_chatbot.config import AppConfig, ChatModelConfig, PathConfig, RAGConfig


def test_defaults_match_env_example():
    assert ChatModelConfig().model == "lfm3-omni:latest"
    rag = RAGConfig()
    assert (rag.sim_threshold, rag.max_context_chunks, rag.chunk_chars, rag.chunk_overlap) == (0.45, 40, 900, 150)
    assert PathConfig().pdf_path == "data/book.pdf"


def test_from_env(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "qwen3.5:2b")
    monkeypatch.setenv("RAG_CHUNK_CHARS", "500")
    cfg = AppConfig.from_env()
    assert cfg.chat.model == "qwen3.5:2b"
    assert cfg.rag.chunk_chars == 500
