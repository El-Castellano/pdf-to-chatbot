import numpy as np

from pdf_chatbot.config import RAGConfig
from pdf_chatbot.rag import chunk_text, read_pages, retrieve_all


def test_chunk_text_short():
    assert chunk_text("hello", size=900) == ["hello"]


def test_chunk_text_overlap():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_text(text, size=200, overlap=50)
    assert len(chunks) > 1
    assert all(chunks)


def test_read_pages(tmp_path):
    md = tmp_path / "book.md"
    md.write_text("<!-- PAGE 1 -->alpha<!-- END PAGE 1 -->\n<!-- PAGE 2 -->beta<!-- END PAGE 2 -->", encoding="utf-8")
    assert read_pages(md) == [(1, "alpha"), (2, "beta")]


class FakeEmbedder:
    def embed(self, texts):
        return [[1.0, 0.0] if "alpha" in t else [0.0, 1.0] for t in texts]


def test_retrieve_all_threshold():
    chunks = [{"page": 1, "text": "alpha"}, {"page": 2, "text": "beta"}]
    embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    hits = retrieve_all("alpha?", chunks, embeddings, FakeEmbedder(), RAGConfig(sim_threshold=0.45))
    assert hits[0][0] == 0
