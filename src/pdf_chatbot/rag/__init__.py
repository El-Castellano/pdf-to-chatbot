"""RAG index build / load / retrieve.

Retrieval returns **all** chunks above a similarity threshold (not just
top-k best), so the chatbot can synthesize answers from every relevant
excerpt. Works with any :class:`~pdf_chatbot.models.base.Embedder`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np

from ..config import RAGConfig, PathConfig
from ..models.base import Embedder

PAGE_RE = re.compile(r"<!-- PAGE (\d+) -->(.*?)<!-- END PAGE \1 -->", re.DOTALL)


def _safe_str(s: str) -> str:
    """Make a string safe for console output on Windows (cp1252)."""
    return s.encode("ascii", "replace").decode("ascii")


def read_pages(md_path: Path) -> List[Tuple[int, str]]:
    """Split a transcribed markdown file into (page_number, text) tuples."""
    text = md_path.read_text(encoding="utf-8")
    pages: List[Tuple[int, str]] = []
    for m in PAGE_RE.finditer(text):
        page_num = int(m.group(1))
        body = m.group(2).strip()
        if body:
            pages.append((page_num, body))
    if not pages:
        pages.append((1, text.strip()))
    return pages


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> List[str]:
    """Split text into overlapping chunks of ~size characters.

    Tries to break at paragraph/newline boundaries so chunks stay readable.
    """
    if len(text) <= size:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = end
            for sep in ("\n\n", "\n", ". ", "? ", "! "):
                idx = text.rfind(sep, start, end)
                if idx != -1 and idx > start + size // 2:
                    cut = idx + len(sep)
                    break
            end = cut
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def build_index(
    md_path: Path,
    index_dir: Path,
    embedder: Embedder,
    rag: RAGConfig,
) -> None:
    """Build the RAG index: chunk the markdown, embed each chunk, save to disk."""
    index_dir.mkdir(parents=True, exist_ok=True)

    pages = read_pages(md_path)
    print(f"Found {len(pages)} page(s) in {_safe_str(str(md_path))}")

    chunks: List[dict] = []  # {"page": int, "text": str}
    for page_num, body in pages:
        for ch in chunk_text(body, size=rag.chunk_chars, overlap=rag.chunk_overlap):
            chunks.append({"page": page_num, "text": ch})

    print(f"Created {len(chunks)} chunk(s). Embedding ...")
    vectors = embedder.embed([c["text"] for c in chunks])
    embeddings = np.asarray(vectors, dtype="float32")

    chunks_path = index_dir / "chunks.json"
    embeddings_path = index_dir / "embeddings.npy"
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=1)
    np.save(embeddings_path, embeddings)

    print(f"Index saved to {index_dir}/  ({chunks_path.name}, {embeddings_path.name})")


def load_index(
    index_dir: Path,
    embedder: Optional[Embedder] = None,
) -> Tuple[List[dict], np.ndarray]:
    """Load a previously built index from disk."""
    chunks_path = index_dir / "chunks.json"
    embeddings_path = index_dir / "embeddings.npy"
    if not chunks_path.exists() or not embeddings_path.exists():
        raise FileNotFoundError(
            f"Index not found in {index_dir}. Build it first with `build_index`."
        )
    with open(chunks_path, encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load(embeddings_path)
    return chunks, embeddings


def retrieve_all(
    question: str,
    chunks: List[dict],
    embeddings: np.ndarray,
    embedder: Embedder,
    rag: RAGConfig,
) -> List[Tuple[int, float]]:
    """Return every chunk above ``rag.sim_threshold``, sorted by relevance.

    Unlike top-k retrieval, this returns **all** relevant excerpts so the
    chatbot can combine evidence from multiple pages. Capped at
    ``rag.max_context_chunks`` for context-window safety.
    """
    q_emb = np.asarray(embedder.embed([question])[0], dtype="float32")
    norms = np.linalg.norm(embeddings, axis=1)
    q_norm = float(np.linalg.norm(q_emb))
    sims = (embeddings @ q_emb) / (norms * q_norm + 1e-9)

    above = np.where(sims > rag.sim_threshold)[0]
    above = above[np.argsort(sims[above])[::-1]]

    if len(above) == 0:
        # Fallback: still surface the single most relevant chunk.
        above = np.array([int(np.argmax(sims))])

    above = above[: rag.max_context_chunks]
    return [(int(i), float(sims[i])) for i in above]


__all__ = [
    "read_pages",
    "chunk_text",
    "build_index",
    "load_index",
    "retrieve_all",
]
