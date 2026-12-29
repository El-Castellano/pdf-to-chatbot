"""FastAPI web UI for pdf-chatbot.

Serves a local HTML/JS chat interface on a configurable host and port
(default: http://localhost:92048).

Endpoints:
  GET  /                 - serve the web UI
  POST /api/chat         - send a message, get a RAG answer with citations
  GET  /api/languages    - list available languages
  GET  /api/config       - return app configuration
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from ..config import AppConfig
from ..models.factory import create_embedder, create_chat_model
from .. import rag as rag_mod


# --------------------------------------------------------------------------- #
# Request / response models
# --------------------------------------------------------------------------- #

class ChatRequest(BaseModel):
    message: str
    language: str = "en"


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    language: str


class ConfigResponse(BaseModel):
    host: str
    port: int
    language: str
    stt_provider: str
    tts_provider: str


# --------------------------------------------------------------------------- #
# HTML UI (single file, embedded for simplicity)
# --------------------------------------------------------------------------- #

HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PDF Chatbot</title>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            margin: 0;
            padding: 0;
            background: #f5f5f7;
            height: 100vh;
            display: flex;
            flex-direction: column;
        }
        header {
            background: #1a1a1a;
            color: white;
            padding: 16px 24px;
            display: flex;
            align-items: center;
            gap: 16px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }
        header h1 {
            font-size: 18px;
            font-weight: 600;
            margin: 0;
            flex: 1;
        }
        .controls {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .control-group {
            display: flex;
            align-items: center;
            gap: 8px;
            background: #2a2a2a;
            padding: 6px 12px;
            border-radius: 6px;
        }
        .control-group label {
            font-size: 13px;
            color: #ccc;
            margin: 0;
        }
        select {
            background: #3a3a3a;
            color: white;
            border: 1px solid #555;
            border-radius: 4px;
            padding: 6px 10px;
            font-size: 13px;
            cursor: pointer;
        }
        select option { background: #3a3a3a; color: white; }
        .toggle {
            background: #4a4a4a;
            color: white;
            border: none;
            border-radius: 4px;
            padding: 6px 12px;
            font-size: 13px;
            cursor: pointer;
        }
        .toggle.active { background: #0a84ff; }
        .toggle:disabled { opacity: 0.5; cursor: not-allowed; }
        main {
            flex: 1;
            overflow-y: auto;
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }
        .message {
            max-width: 700px;
            padding: 14px 18px;
            border-radius: 12px;
            font-size: 15px;
            line-height: 1.5;
        }
        .message.user {
            align-self: flex-end;
            background: #0a84ff;
            color: white;
            border-bottom-right-radius: 4px;
        }
        .message.bot {
            align-self: flex-start;
            background: white;
            color: #1a1a1a;
            border: 1px solid #e0e0e0;
            border-bottom-left-radius: 4px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        }
        .sources {
            font-size: 12px;
            color: #0a84ff;
            margin-top: 8px;
            border-top: 1px solid #e0e0e0;
            padding-top: 8px;
        }
        .sources b { color: #1a1a1a; }
        .empty-state {
            align-self: center;
            color: #888;
            font-size: 15px;
            margin-top: 60px;
        }
        footer {
            background: white;
            border-top: 1px solid #e0e0e0;
            padding: 16px 24px;
            display: flex;
            gap: 12px;
            align-items: center;
        }
        #input {
            flex: 1;
            padding: 12px 18px;
            border: 1px solid #d0d0d0;
            border-radius: 8px;
            font-size: 15px;
            outline: none;
        }
        #input:focus { border-color: #0a84ff; }
        button.send {
            background: #0a84ff;
            color: white;
            border: none;
            border-radius: 8px;
            padding: 12px 24px;
            font-size: 15px;
            font-weight: 500;
            cursor: pointer;
        }
        button.send:disabled { opacity: 0.6; cursor: not-allowed; }
        button.send:hover:not(:disabled) { background: #006ed6; }
        .typing {
            font-size: 13px;
            color: #666;
            font-style: italic;
        }
        .error {
            color: #ff3b30;
            font-size: 13px;
            margin-top: 8px;
        }
        .lang-badge {
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .lang-en { color: #0a84ff; }
        .lang-fa { color: #ff9500; }
        .rtl { direction: rtl; text-align: right; }
    </style>
</head>
<body>
    <header>
        <h1>📖 PDF Chatbot</h1>
        <div class="controls">
            <div class="control-group">
                <label for="language">Language:</label>
                <select id="language">
                    <option value="en">English</option>
                    <option value="fa">Farsi / Persian</option>
                </select>
            </div>
            <button class="toggle" id="voiceToggle" disabled>
                🎙️ Voice: Off
            </button>
        </div>
    </header>
    <main id="chat">
        <div class="empty-state">Ask a question about your document.</div>
    </main>
    <footer>
        <input type="text" id="input" placeholder="Type your question..." autocomplete="off">
        <button class="send" id="send">Send</button>
    </footer>
    <script>
        const languageSelect = document.getElementById('language');
        const voiceToggle = document.getElementById('voiceToggle');
        const chat = document.getElementById('chat');
        const input = document.getElementById('input');
        const sendBtn = document.getElementById('send');
        const emptyState = document.querySelector('.empty-state');

        let isThinking = false;

        function addMessage(text, isUser, language) {
            if (emptyState) emptyState.style.display = 'none';
            const div = document.createElement('div');
            div.className = 'message ' + (isUser ? 'user' : 'bot');
            if (!isUser && language === 'fa') div.classList.add('rtl');
            const langBadge = isUser ? '' : `<span class="lang-badge lang-${language}">${language}</span> `;
            div.innerHTML = langBadge + text.replace(/\n/g, '<br>');
            chat.appendChild(div);
            chat.scrollTop = chat.scrollHeight;
        }

        function showTyping() {
            const div = document.createElement('div');
            div.id = 'typing';
            div.className = 'message bot';
            div.innerHTML = '<span class="typing">Chatbot is thinking...</span>';
            chat.appendChild(div);
            chat.scrollTop = chat.scrollHeight;
        }

        function hideTyping() {
            const el = document.getElementById('typing');
            if (el) el.remove();
        }

        async function sendMessage() {
            const text = input.value.trim();
            if (!text || isThinking) return;
            isThinking = true;
            sendBtn.disabled = true;
            input.disabled = true;

            addMessage(text, true, 'en');
            input.value = '';
            showTyping();

            try {
                const response = await fetch('/api/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        message: text,
                        language: languageSelect.value
                    })
                });
                if (!response.ok) throw new Error('Server error: ' + response.status);
                const data = await response.json();
                hideTyping();
                addMessage(data.answer, false, data.language || 'en');
                if (data.sources && data.sources.length) {
                    const srcDiv = document.createElement('div');
                    srcDiv.className = 'sources';
                    srcDiv.innerHTML = '<b>Sources:</b> ' + data.sources.join(', ');
                    chat.appendChild(srcDiv);
                    chat.scrollTop = chat.scrollHeight;
                }
            } catch (err) {
                hideTyping();
                const errDiv = document.createElement('div');
                errDiv.className = 'error';
                errDiv.textContent = 'Error: ' + err.message;
                chat.appendChild(errDiv);
                chat.scrollTop = chat.scrollHeight;
            } finally {
                isThinking = false;
                sendBtn.disabled = false;
                input.disabled = false;
                input.focus();
            }
        }

        sendBtn.addEventListener('click', sendMessage);
        input.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') sendMessage();
        });
        input.focus();

        // Voice toggle placeholder
        voiceToggle.addEventListener('click', () => {
            alert('Voice input requires local STT setup. Check the console for details.');
        });
    </script>
</body>
</html>"""


# --------------------------------------------------------------------------- #
# App creation
# --------------------------------------------------------------------------- #

def create_app(
    config: Optional[AppConfig] = None,
    embedder=None,
    chat_model=None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    if config is None:
        config = AppConfig.from_env()

    if embedder is None:
        from ..models.factory import create_embedder as _ce
        embedder = _ce(config=config.embedder)
    if chat_model is None:
        from ..models.factory import create_chat_model as _ccm
        chat_model = _ccm(config=config.chat)

    # Load or build RAG index
    from pathlib import Path
    md_path = Path(config.paths.md_path)
    index_dir = Path(config.paths.index_dir)

    chunks = None
    embeddings = None
    if (index_dir / "chunks.json").exists() and (
        index_dir / "embeddings.npy"
    ).exists():
        chunks, embeddings = rag_mod.load_index(index_dir, embedder)
    else:
        # Build index lazily on first request if markdown exists
        if md_path.exists():
            import numpy as np
            vectors = embedder.embed(
                [c["text"] for c in _chunk_markdown(md_path, config.rag)]
            )
            embeddings = np.asarray(vectors, dtype="float32")
            index_dir.mkdir(parents=True, exist_ok=True)
            chunks = _chunk_markdown(md_path, config.rag)
            import json
            with open(index_dir / "chunks.json", "w", encoding="utf-8") as f:
                json.dump(chunks, f, ensure_ascii=False, indent=1)
            np.save(index_dir / "embeddings.npy", embeddings)
        else:
            chunks, embeddings = [], None

    app = FastAPI(title="pdf-chatbot", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    async def root():
        return HTMLResponse(content=HTML_UI)

    @app.get("/api/languages")
    async def languages():
        return {
            "available": [
                {"code": "en", "name": "English"},
                {"code": "fa", "name": "Farsi / Persian"},
            ],
            "current": config.language.code,
        }

    @app.get("/api/config", response_model=ConfigResponse)
    async def config_endpoint():
        return ConfigResponse(
            host=config.voice.stt_provider,  # placeholder; real host set in run()
            port=0,
            language=config.language.code,
            stt_provider=config.voice.stt_provider,
            tts_provider=config.voice.tts_provider,
        )

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest):
        if not chunks or embeddings is None:
            raise HTTPException(
                status_code=400,
                detail="No document index available. Build the index first.",
            )

        # Retrieve all relevant chunks
        hits = rag_mod.retrieve_all(
            req.message, chunks, embeddings, embedder, config.rag
        )

        context_parts = []
        sources = []
        for idx, score in hits:
            ch = chunks[idx]
            context_parts.append(f"[Page {ch['page']}] {ch['text']}")
            sources.append(f"page {ch['page']}")

        context = "\n\n".join(context_parts)

        system = """You are a helpful assistant answering questions about a book chapter.

You are given ALL relevant excerpts from the document (not just the single best one).
Use ALL of the provided context to form a complete answer. If the answer is spread
across multiple excerpts/pages, combine them. Cite the page number(s) you used,
e.g. "According to page 14...". If the answer isn't in the context, say so.
Be concise but complete. Do not invent facts."""

        user = f"""Context (from the document — ALL relevant excerpts):
{context}

Question: {req.message}

Answer using the context above, with page citations."""

        answer = chat_model.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
        )

        return ChatResponse(
            answer=answer,
            sources=sources,
            language=req.language,
        )

    # Stash config on app for run()
    app.state.config = config
    app.state.embedder = embedder
    app.state.chat_model = chat_model
    app.state.chunks = chunks
    app.state.embeddings = embeddings

    return app


def _chunk_markdown(md_path: Path, rag) -> list:
    """Simple chunker for initial index build."""
    text = md_path.read_text(encoding="utf-8")
    import re
    page_re = re.compile(r"<!-- PAGE (\d+) -->(.*?)<!-- END PAGE \1 -->", re.DOTALL)
    pages = []
    for m in page_re.finditer(text):
        page_num = int(m.group(1))
        body = m.group(2).strip()
        if body:
            pages.append((page_num, body))
    if not pages:
        pages = [(1, text.strip())]

    chunks = []
    size = rag.chunk_chars
    overlap = rag.chunk_overlap
    for page_num, body in pages:
        if len(body) <= size:
            chunks.append({"page": page_num, "text": body})
            continue
        start = 0
        while start < len(body):
            end = min(start + size, len(body))
            if end < len(body):
                cut = end
                for sep in ("\n\n", "\n", ". ", "? ", "! "):
                    idx = body.rfind(sep, start, end)
                    if idx != -1 and idx > start + size // 2:
                        cut = idx + len(sep)
                        break
                end = cut
            chunks.append({"page": page_num, "text": body[start:end].strip()})
            if end >= len(body):
                break
            start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def run(
    host: str = "0.0.0.0",
    port: int = 48092,
    config: Optional[AppConfig] = None,
) -> None:
    """Run the web UI server."""
    import uvicorn

    app_instance = create_app(config=config)
    # Override config endpoint with real host/port
    @app_instance.get("/api/config", response_model=ConfigResponse)
    async def config_endpoint():
        return ConfigResponse(
            host=host,
            port=port,
            language=app_instance.state.config.language.code,
            stt_provider=app_instance.state.config.voice.stt_provider,
            tts_provider=app_instance.state.config.voice.tts_provider,
        )

    print(f"PDF Chatbot web UI: http://{host}:{port}")
    uvicorn.run(app_instance, host=host, port=port, log_level="info")


# Default app instance for `uvicorn pdf_chatbot.web.app:app`
app = create_app()
