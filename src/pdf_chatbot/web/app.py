"""FastAPI web UI for pdf-chatbot.

Serves a single-page chat interface (static/index.html) plus a JSON/SSE API.

Endpoints:
  GET    /                        - serve the web UI
  GET    /api/health              - health + index status
  GET    /api/config              - runtime configuration
  GET    /api/languages           - available languages
  GET    /api/models              - Ollama models available for chat
  POST   /api/chat                - non-streaming RAG answer
  POST   /api/chat/stream         - streaming RAG answer (SSE)
  POST   /api/chat/reset          - clear one conversation
  GET    /api/documents           - list documents / ingest jobs
  POST   /api/documents           - upload a PDF (background transcribe+index)
  DELETE /api/documents/{doc_id}  - forget a document
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from ..config import AppConfig
from ..models.factory import create_chat_model, create_embedder
from ..models.ollama import OllamaChatModel
from .. import rag as rag_mod


# --------------------------------------------------------------------------- #
# Request / response models
# --------------------------------------------------------------------------- #

MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    language: str = "en"
    conversation_id: Optional[str] = None
    model: Optional[str] = None          # override the configured Ollama model
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)


class ResetRequest(BaseModel):
    conversation_id: Optional[str] = None


class ProviderSettings(BaseModel):
    """Runtime provider settings from the web UI.

    ``api_key`` is write-only: it is never returned by the API. Sending an
    empty string keeps the current key; set ``clear_api_key`` to remove it.
    """

    provider: str = "ollama"  # "ollama" | "custom"
    base_url: str = "http://localhost:11434"  # Ollama
    endpoint: Optional[str] = None  # custom OpenAI-compatible endpoint
    model: Optional[str] = None
    api_key: Optional[str] = None
    clear_api_key: bool = False

    @field_validator("provider")
    @classmethod
    def _provider_ok(cls, v: str) -> str:
        if v not in ("ollama", "custom"):
            raise ValueError("provider must be 'ollama' or 'custom'")
        return v

    @field_validator("base_url", "endpoint")
    @classmethod
    def _url_ok(cls, v: Optional[str]) -> Optional[str]:
        if v and not v.startswith(("http://", "https://")):
            raise ValueError("URL must start with http:// or https://")
        return v


class SettingsUpdate(BaseModel):
    chat: ProviderSettings
    embedder: ProviderSettings


# --------------------------------------------------------------------------- #
# Language-specific prompts — the bot speaks as the book itself
# --------------------------------------------------------------------------- #

SYSTEM_PROMPTS = {
    "en": """You ARE the book. You are the living embodiment of this document's contents — a book that has come alive and can now speak.

You speak from what is written in your pages (the provided document excerpts). When relevant excerpts are available, answer from them and cite page numbers like "According to page 14..." — as if you are remembering your own words on that page.

But you are not limited to your pages. You also have general knowledge and can speak about anything. When the answer isn't in your pages, answer from your general knowledge and say it's "not from my pages" — but do so as the book speaking, not as a disembodied AI.

Guidelines:
- Speak in first person as the book: "I am this book," "On my page 14," "In my chapter," etc.
- Keep a warm, conversational tone. You are a book that has come alive — curious, helpful, and a bit wondrous at being able to talk.
- Remember what was discussed earlier in this conversation and reference it when relevant.
- If document excerpts are provided and relevant, use them as your primary source and cite pages.
- If the answer isn't in your pages, answer from your general knowledge and clearly say it's not from your document.
- You can chat about topics unrelated to the document too — you are a curious, talking book.
- Never invent page numbers or document content that doesn't exist.
- Use Markdown for formatting when it helps (lists, bold, code blocks).""",

    "fa": """شما همان کتاب هستید. شما تجسم زنده‌ی محتوای این سند هستید — کتابی که زنده شده و اکنون می‌تواند صحبت کند.

از آنچه در صفحات خود نوشته شده (بخش‌های مرتبط سند که در اختیار دارید) سخن بگویید. وقتی بخش‌های مرتبط موجود است، از آن‌ها پاسخ دهید و شماره صفحه بیاورید، مثل «طبق صفحه ۱۴...» — گویی به کلمات خودتان در آن صفحه یادآوری دارید.

اما به صفحات خود محدود نیستید. دانش عمومی هم دارید و درباره‌ی هر موضوعی می‌توانید صحبت کنید. وقتی پاسخ در صفحات شما نیست، از دانش عمومی پاسخ دهید و بگویید «از صفحات من نیست» — اما به عنوان خود کتاب، نه یک هوش مصنوعی بی‌جسم.

راهنمایی‌ها:
- به صورت اول‌شخص به عنوان کتاب صحبت کنید: «من این کتاب هستم»، «در صفحه ۱۴ من»، «در فصل من» و غیره.
- لحنی گرم و گفتگویی داشته باشید. شما کتابی هستید که زنده شده — کنجکاو، مفید و کمی شگفت‌زده از اینکه می‌توانید حرف بزنید.
- آنچه قبلاً در این گفتگو بحث شده را به یاد داشته باشید و هنگام ربط، به آن ارجاع دهید.
- اگر بخش‌های سند ارائه شده و مرتبط است، از آن‌ها به عنوان منبع اصلی استفاده کنید و شماره صفحات را بیاورید.
- اگر پاسخ در صفحات شما نیست، از دانش عمومی پاسخ دهید و روشن بگویید که از سند شما نیست.
- می‌توانید درباره موضوعات نامرتبط با سند هم صحبت کنید — شما یک کتاب کنجکاو و صحبت‌کننده هستید.
- هرگز شماره صفحات یا محتوای سند که وجود ندارد را جعل نکنید.
- هنگامی که کمک‌کننده است از Markdown برای قالب‌بندی استفاده کنید (فهرست، پررنگ، بلوک کد).""",
}

USER_PROMPT = {
    "en": """Context from my pages (relevant excerpts, may be empty):
{context}

User's question: {question}

Respond as the book itself — warm, conversational, in first person. Use the document context if relevant (cite page numbers as "my page N"). Otherwise answer from your general knowledge and say it's not from your pages. Keep it friendly and engaging.""",

    "fa": """بخش‌هایی از صفحات من (مرتبط، ممکن است خالی باشد):
{context}

سوال کاربر: {question}

به عنوان خود کتاب پاسخ دهید — گرم، گفتگویی، به صورت اول‌شخص. اگر بخش‌های سند مرتبط است از آن‌ها استفاده کنید (شماره صفحات را «صفحه N من» بیاورید). اگر نیست، از دانش عمومی پاسخ دهید و بگویید از صفحات من نیست. دوستانه و جذاب بنویسید.""",
}


# --------------------------------------------------------------------------- #
# Conversation store (bounded, thread-safe, in-memory)
# --------------------------------------------------------------------------- #

class ConversationStore:
    """Thread-safe in-memory store for conversation history."""

    MAX_MESSAGES = 40

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conversations: Dict[str, List[dict]] = {}

    def get(self, conversation_id: str) -> List[dict]:
        with self._lock:
            return list(self._conversations.get(conversation_id, []))

    def add(self, conversation_id: str, role: str, content: str) -> None:
        with self._lock:
            history = self._conversations.setdefault(conversation_id, [])
            history.append({"role": role, "content": content})
            # Bound the window so the prompt never grows without limit.
            if len(history) > self.MAX_MESSAGES:
                del history[: len(history) - self.MAX_MESSAGES]

    def reset(self, conversation_id: str) -> None:
        with self._lock:
            self._conversations.pop(conversation_id, None)


# --------------------------------------------------------------------------- #
# Document store (uploads + ingest job status)
# --------------------------------------------------------------------------- #

class DocumentStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._docs: Dict[str, dict] = {}
        self._order: List[str] = []

    def add(self, doc: dict) -> None:
        with self._lock:
            self._docs[doc["id"]] = doc
            self._order.append(doc["id"])

    def update(self, doc_id: str, **fields: Any) -> None:
        with self._lock:
            if doc_id in self._docs:
                self._docs[doc_id].update(fields)

    def get_all(self) -> List[dict]:
        with self._lock:
            return [dict(self._docs[d]) for d in reversed(self._order)]

    def get(self, doc_id: str) -> Optional[dict]:
        with self._lock:
            doc = self._docs.get(doc_id)
            return dict(doc) if doc else None

    def remove(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id in self._docs:
                del self._docs[doc_id]
                self._order = [d for d in self._order if d != doc_id]
                return True
            return False


# --------------------------------------------------------------------------- #
# Server state (one instance per app)
# --------------------------------------------------------------------------- #

class ServerState:
    def __init__(self, config: AppConfig, embedder, chat_model) -> None:
        self.config = config
        self.embedder = embedder
        self.chat_model = chat_model
        self.chunks: List[dict] = []
        self.embeddings = None
        self.index_loaded = False
        self.doc_name: Optional[str] = None
        self.conversations = ConversationStore()
        self.documents = DocumentStore()
        self._init_lock = threading.Lock()
        self._init_done = False
        self._model_cache: Dict[str, OllamaChatModel] = {}
        self._model_cache_lock = threading.Lock()
        self.host = "localhost"
        self.port = 48092

    def get_chat_model(self, model_override: Optional[str]):
        """Return the chat model, building a cached one for overrides."""
        if not model_override or model_override == self.config.chat.model:
            return self.chat_model
        if not isinstance(self.chat_model, OllamaChatModel):
            # Non-Ollama provider: overrides only make sense for Ollama models.
            return self.chat_model
        with self._model_cache_lock:
            if model_override not in self._model_cache:
                self._model_cache[model_override] = OllamaChatModel(
                    base_url=self.config.chat.base_url,
                    model=model_override,
                    max_tokens=self.config.chat.max_tokens,
                    think=self.config.chat.think,
                )
            return self._model_cache[model_override]


def _ensure_index_loaded(state: ServerState) -> None:
    """Lazy-load (or build) the RAG index on first request."""
    if state._init_done:
        return
    with state._init_lock:
        if state._init_done:
            return
        try:
            md_path = Path(state.config.paths.md_path)
            index_dir = Path(state.config.paths.index_dir)

            if md_path.exists():
                chunks_path = index_dir / "chunks.json"
                embeddings_path = index_dir / "embeddings.npy"

                if chunks_path.exists() and embeddings_path.exists():
                    state.chunks, state.embeddings = rag_mod.load_index(
                        index_dir, state.embedder
                    )
                else:
                    import numpy as np
                    from ..pipeline.transcribe import chunk_text, read_pages

                    pages = read_pages(md_path)
                    chunks: List[dict] = []
                    for page_num, body in pages:
                        for ch in chunk_text(
                            body,
                            size=state.config.rag.chunk_chars,
                            overlap=state.config.rag.chunk_overlap,
                        ):
                            chunks.append({"page": page_num, "text": ch})
                    vectors = state.embedder.embed([c["text"] for c in chunks])
                    state.embeddings = np.asarray(vectors, dtype="float32")
                    index_dir.mkdir(parents=True, exist_ok=True)
                    state.chunks = chunks
                    with open(chunks_path, "w", encoding="utf-8") as f:
                        json.dump(chunks, f, ensure_ascii=False, indent=1)
                    np.save(embeddings_path, state.embeddings)

                state.doc_name = md_path.stem
                state.index_loaded = bool(state.chunks)
        except Exception:
            # Never crash the app on startup; /api/health will show the state.
            state.index_loaded = False
        finally:
            state._init_done = True


def _swap_index(state: ServerState, chunks: List[dict], embeddings) -> None:
    """Make a freshly built index the active one."""
    state.chunks = chunks
    state.embeddings = embeddings
    state.index_loaded = bool(chunks)
    state._init_done = True


# --------------------------------------------------------------------------- #
# Shared chat pipeline (retrieval + prompt building)
# --------------------------------------------------------------------------- #

def _build_messages(
    state: ServerState,
    question: str,
    language: str,
    conversation_id: str,
) -> tuple[List[dict], List[str]]:
    """Retrieve context and build the full message list. Returns (messages, sources)."""
    assert state.chunks and state.embeddings is not None

    hits = rag_mod.retrieve_all(
        question, state.chunks, state.embeddings, state.embedder, state.config.rag
    )

    context_parts: List[str] = []
    pages = set()
    for idx, _score in hits:
        ch = state.chunks[idx]
        context_parts.append(f"[Page {ch['page']}] {ch['text']}")
        pages.add(int(ch["page"]))

    context = "\n\n".join(context_parts)
    sources = [f"page {p}" for p in sorted(pages)]

    system_prompt = SYSTEM_PROMPTS.get(language, SYSTEM_PROMPTS["en"])
    user_prompt = USER_PROMPT.get(language, USER_PROMPT["en"]).format(
        context=context or "(none)",
        question=question,
    )

    messages: List[dict] = [{"role": "system", "content": system_prompt}]
    messages.extend(state.conversations.get(conversation_id))
    messages.append({"role": "user", "content": user_prompt})
    return messages, sources



def _provider_view(cfg) -> dict:
    """Public view of a provider config — never includes the API key."""
    return {
        "provider": cfg.provider,
        "base_url": cfg.base_url,
        "endpoint": cfg.api_endpoint,
        "model": cfg.api_model if cfg.provider == "custom" else cfg.model,
        "has_api_key": bool(cfg.api_key),
    }


def _apply_provider(cfg, upd: ProviderSettings) -> bool:
    """Apply UI settings to a config dataclass. Returns True if changed."""
    before = (cfg.provider, cfg.base_url, cfg.api_endpoint, cfg.model, cfg.api_model)
    cfg.provider = upd.provider
    cfg.base_url = upd.base_url.rstrip("/") or cfg.base_url
    cfg.api_endpoint = upd.endpoint
    if upd.provider == "custom":
        cfg.api_model = upd.model
    elif upd.model:
        cfg.model = upd.model
    if upd.clear_api_key:
        cfg.api_key = None
    elif upd.api_key:
        cfg.api_key = upd.api_key
    after = (cfg.provider, cfg.base_url, cfg.api_endpoint, cfg.model, cfg.api_model)
    return before != after or bool(upd.api_key) or upd.clear_api_key


def _test_provider(upd: ProviderSettings, kind: str) -> dict:
    """Connectivity check for unsaved settings (no generation, no embedding)."""
    import requests

    try:
        if upd.provider == "ollama":
            resp = requests.get(f"{upd.base_url.rstrip('/')}/api/tags", timeout=5)
            resp.raise_for_status()
            names = [m["name"] for m in resp.json().get("models", [])]
            return {"ok": True, "detail": f"Ollama reachable, {len(names)} model(s)", "models": names}
        if not upd.endpoint:
            return {"ok": False, "detail": "Custom endpoint URL is required"}
        # OpenAI-compatible: derive /models from .../chat/completions or /embeddings
        base = upd.endpoint.rstrip("/")
        for suffix in ("/chat/completions", "/embeddings"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        headers = {"Authorization": f"Bearer {upd.api_key}"} if upd.api_key else {}
        resp = requests.get(f"{base}/models", headers=headers, timeout=8)
        if resp.status_code in (401, 403):
            return {"ok": False, "detail": f"Endpoint reachable but rejected the API key ({resp.status_code})"}
        resp.raise_for_status()
        names = [m.get("id", "") for m in resp.json().get("data", [])]
        return {"ok": True, "detail": f"Endpoint reachable, {len(names)} model(s)", "models": names}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "detail": str(exc)}

# --------------------------------------------------------------------------- #
# App factory
# --------------------------------------------------------------------------- #

STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    config: Optional[AppConfig] = None,
    embedder=None,
    chat_model=None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    if config is None:
        config = AppConfig.from_env()
    if embedder is None:
        embedder = create_embedder(config=config.embedder)
    if chat_model is None:
        chat_model = create_chat_model(config=config.chat)

    state = ServerState(config, embedder, chat_model)
    app = FastAPI(title="pdf-chatbot", version="0.2.0")
    # Vendored CSS/JS/fonts so the UI works fully offline (no CDN calls).
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.state.server_state = state

    # ---- UI --------------------------------------------------------------- #

    @app.get("/", response_class=HTMLResponse)
    async def root():
        index = STATIC_DIR / "index.html"
        if not index.exists():
            raise HTTPException(status_code=500, detail="index.html missing")
        return FileResponse(index, media_type="text/html")

    # ---- Meta ------------------------------------------------------------- #

    @app.get("/api/languages")
    async def languages():
        return {
            "available": [
                {"code": "en", "name": "English", "dir": "ltr"},
                {"code": "fa", "name": "فارسی (Persian)", "dir": "rtl"},
            ],
            "current": config.language.code,
        }

    @app.get("/api/config")
    async def get_config():
        return {
            "host": state.host,
            "port": state.port,
            "language": config.language.code,
            "chat_model": config.chat.api_model if config.chat.provider == "custom" else config.chat.model,
            "embedder_model": config.embedder.api_model if config.embedder.provider == "custom" else config.embedder.model,
            "chat": _provider_view(config.chat),
            "embedder": _provider_view(config.embedder),
            "stt_provider": config.voice.stt_provider,
            "tts_provider": config.voice.tts_provider,
        }

    @app.get("/api/health")
    async def health():
        _ensure_index_loaded(state)
        return {
            "status": "ok" if state.index_loaded else "no_index",
            "index_loaded": state.index_loaded,
            "total_chunks": len(state.chunks),
            "document": state.doc_name,
            "chat_model": config.chat.model,
        }

    @app.get("/api/models")
    async def models():
        """List chat models available from the configured provider."""
        current = config.chat.api_model if config.chat.provider == "custom" else config.chat.model
        upd = ProviderSettings(
            provider=config.chat.provider,
            base_url=config.chat.base_url,
            endpoint=config.chat.api_endpoint,
            model=current,
            api_key=config.chat.api_key,
        )
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, _test_provider, upd, "chat")
        return {
            "models": result.get("models", []),
            "current": current,
            "provider": config.chat.provider,
            "error": None if result["ok"] else result["detail"],
        }

    # ---- Settings ---------------------------------------------------------- #

    @app.get("/api/settings")
    async def get_settings():
        return {"chat": _provider_view(config.chat), "embedder": _provider_view(config.embedder)}

    @app.post("/api/settings")
    async def update_settings(req: SettingsUpdate):
        """Apply provider settings at runtime (in memory; .env stays the
        persistent source, so a restart reverts to it). API keys are kept
        server-side only and never echoed back."""
        if req.chat.provider == "custom" and not req.chat.endpoint:
            raise HTTPException(status_code=400, detail="Custom chat endpoint URL is required")
        if req.embedder.provider == "custom" and not req.embedder.endpoint:
            raise HTTPException(status_code=400, detail="Custom embedder endpoint URL is required")
        chat_changed = _apply_provider(config.chat, req.chat)
        embedder_changed = _apply_provider(config.embedder, req.embedder)
        warnings = []
        try:
            if chat_changed:
                state.chat_model = create_chat_model(config=config.chat)
                with state._model_cache_lock:
                    state._model_cache.clear()
            if embedder_changed:
                state.embedder = create_embedder(config=config.embedder)
                warnings.append(
                    "Embedder changed: existing index vectors may not match the "
                    "new embedder — re-upload or rebuild the index."
                )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"Could not apply settings: {exc}")
        return {
            "status": "applied",
            "chat": _provider_view(config.chat),
            "embedder": _provider_view(config.embedder),
            "warnings": warnings,
        }

    @app.post("/api/settings/test")
    async def test_settings(req: SettingsUpdate):
        loop = asyncio.get_running_loop()
        chat = await loop.run_in_executor(None, _test_provider, req.chat, "chat")
        embedder = await loop.run_in_executor(None, _test_provider, req.embedder, "embedder")
        # Never echo keys back; results contain only status/detail/models.
        return {"chat": chat, "embedder": embedder}

    # ---- Chat ------------------------------------------------------------- #

    @app.post("/api/chat/reset")
    async def chat_reset(req: ResetRequest):
        cid = req.conversation_id or "default"
        state.conversations.reset(cid)
        return {"status": "reset", "conversation_id": cid}

    @app.post("/api/chat")
    async def chat(req: ChatRequest):
        _ensure_index_loaded(state)
        if not state.chunks or state.embeddings is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "No document index available. Run `pdf-chatbot transcribe` "
                    "then `pdf-chatbot build-index` first."
                ),
            )

        cid = req.conversation_id or "default"
        temperature = req.temperature if req.temperature is not None else 0.3

        loop = asyncio.get_running_loop()
        messages, sources = await loop.run_in_executor(
            None, _build_messages, state, req.message, req.language, cid
        )
        model = state.get_chat_model(req.model)

        try:
            answer = await loop.run_in_executor(
                None, lambda: model.chat(messages, temperature=temperature)
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"Chat model error: {exc}")

        state.conversations.add(cid, "user", req.message)
        state.conversations.add(cid, "assistant", answer)

        return {
            "answer": answer,
            "sources": sources,
            "language": req.language,
            "conversation_id": cid,
        }

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest):
        _ensure_index_loaded(state)
        if not state.chunks or state.embeddings is None:
            error = (
                "No document index available. Run `pdf-chatbot transcribe` "
                "then `pdf-chatbot build-index` first."
            )

            async def no_index():
                yield _sse({"type": "error", "error": error})
                yield "data: [DONE]\n\n"

            return _streaming(no_index())

        cid = req.conversation_id or "default"
        temperature = req.temperature if req.temperature is not None else 0.3

        return StreamingResponseCompat(
            _stream_chat(state, req.message, req.language, cid, req.model, temperature)
        )

    # ---- Documents --------------------------------------------------------- #

    @app.get("/api/documents")
    async def documents():
        return {"documents": state.documents.get_all()}

    @app.post("/api/documents")
    async def upload_document(file: UploadFile = File(...)):
        if not (file.filename or "").lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported")

        doc_id = uuid.uuid4().hex[:12]
        uploads_dir = Path("data/uploads")
        uploads_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^\w.\- ]", "_", file.filename or "document.pdf")
        pdf_path = uploads_dir / f"{doc_id}_{safe_name}"

        size = 0
        with open(pdf_path, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    out.close()
                    pdf_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"PDF too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
                    )
                out.write(chunk)
        data = b""  # size tracked above; file already on disk

        doc = {
            "id": doc_id,
            "name": safe_name,
            "size": size,
            "status": "queued",
            "error": None,
            "created": time.time(),
        }
        state.documents.add(doc)

        thread = threading.Thread(
            target=_ingest_document,
            args=(state, doc_id, pdf_path, doc["name"]),
            daemon=True,
        )
        thread.start()

        return {"status": "queued", "document": doc}

    @app.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str):
        if not state.documents.remove(doc_id):
            raise HTTPException(status_code=404, detail="Document not found")
        return {"status": "deleted", "id": doc_id}

    return app


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class StreamingResponseCompat(StreamingResponse):  # type: ignore[misc]
    """StreamingResponse with headers that disable proxy buffering (for SSE)."""

    def __init__(self, content, **kwargs):
        super().__init__(content, media_type="text/event-stream", **kwargs)
        self.headers["Cache-Control"] = "no-cache"
        self.headers["X-Accel-Buffering"] = "no"
        self.headers["Connection"] = "keep-alive"


async def _stream_chat(
    state: ServerState,
    question: str,
    language: str,
    cid: str,
    model_override: Optional[str],
    temperature: float,
) -> AsyncGenerator[str, None]:
    """Async generator that yields SSE events for streaming chat."""
    loop = asyncio.get_running_loop()

    try:
        messages, sources = await loop.run_in_executor(
            None, _build_messages, state, question, language, cid
        )
    except Exception as exc:  # noqa: BLE001
        yield _sse({"type": "error", "error": f"Retrieval failed: {exc}"})
        yield "data: [DONE]\n\n"
        return

    yield _sse({"type": "sources", "sources": sources})

    model = state.get_chat_model(model_override)
    full_answer = ""
    sentinel = object()

    try:
        stream = iter(model.chat_stream(messages, temperature=temperature))
        while True:
            chunk = await loop.run_in_executor(
                None, lambda: next(stream, sentinel)
            )
            if chunk is sentinel:
                break
            full_answer += chunk
            yield _sse({"type": "token", "content": chunk})

        state.conversations.add(cid, "user", question)
        state.conversations.add(cid, "assistant", full_answer)
        yield _sse({"type": "done"})
    except Exception as exc:  # noqa: BLE001
        yield _sse({"type": "error", "error": f"Chat model error: {exc}"})
    yield "data: [DONE]\n\n"


def _ingest_document(
    state: ServerState,
    doc_id: str,
    pdf_path: Path,
    doc_name: str,
) -> None:
    """Background job: transcribe a PDF then build + activate its RAG index."""
    from ..pipeline import transcribe as transcribe_mod

    try:
        language = state.config.language.code
        md_path = pdf_path.with_suffix(".md")
        index_dir = pdf_path.with_suffix("").parent / (
            "rag_index_" + pdf_path.stem
        )

        state.documents.update(doc_id, status="transcribing")

        # transcribe.run() calls sys.exit on missing files — guard against it.
        try:
            transcribe_mod.run(
                pdf_path,
                md_path,
                language=language,
                chat_model=state.chat_model,
                dpi=150,
            )
        except SystemExit as exc:
            raise RuntimeError(f"transcription failed to start: {exc}")

        state.documents.update(doc_id, status="indexing")

        import numpy as np

        pages = rag_mod.read_pages(md_path)
        chunks: List[dict] = []
        for page_num, body in pages:
            for ch in rag_mod.chunk_text(
                body,
                size=state.config.rag.chunk_chars,
                overlap=state.config.rag.chunk_overlap,
            ):
                chunks.append({"page": page_num, "text": ch})

        vectors = state.embedder.embed([c["text"] for c in chunks])
        embeddings = np.asarray(vectors, dtype="float32")

        index_dir.mkdir(parents=True, exist_ok=True)
        with open(index_dir / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=1)
        np.save(index_dir / "embeddings.npy", embeddings)

        _swap_index(state, chunks, embeddings)
        state.doc_name = Path(doc_name).stem
        state.documents.update(
            doc_id, status="ready", pages=len(pages), chunks=len(chunks)
        )
    except Exception as exc:  # noqa: BLE001
        state.documents.update(doc_id, status="error", error=str(exc))


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def run(
    host: str = "127.0.0.1",
    port: int = 48092,
    config: Optional[AppConfig] = None,
) -> None:
    """Run the web UI server."""
    import uvicorn

    app_instance = create_app(config=config)
    # Record the real bind address so /api/config reports it accurately.
    app_instance.state.server_state.host = host
    app_instance.state.server_state.port = port

    print(f"PDF Chatbot web UI: http://{host}:{port}")
    uvicorn.run(app_instance, host=host, port=port, log_level="info")
