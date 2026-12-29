"""FastAPI web UI for pdf-chatbot.

Serves a local HTML/JS chat interface on a configurable host and port
(default: http://localhost:48092).

Endpoints:
  GET  /                 - serve the web UI
  POST /api/chat         - send a message, get a RAG answer (non-streaming)
  POST /api/chat/stream  - send a message, stream answer via SSE
  GET  /api/languages    - list available languages
  GET  /api/config       - return app configuration
  GET  /api/health       - health check
  POST /api/chat/reset   - clear conversation history
"""

from __future__ import annotations

import json
import re
import sys
import threading
from pathlib import Path
from typing import AsyncGenerator, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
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
    conversation_id: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    language: str
    conversation_id: str


class ConfigResponse(BaseModel):
    host: str
    port: int
    language: str
    stt_provider: str
    tts_provider: str


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    total_chunks: int


# --------------------------------------------------------------------------- #
# Language-specific system prompts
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
- Never invent page numbers or document content that doesn't exist.""",

    "fa": """شما یک دستیار دوستانه و مصاحبه‌ای هستید که به محتوای یک فصل کتاب دسترسی دارید.

وظیفه شما انجام دادن یک گفتوگوی طبیعی با کاربر است. شما می‌توانید پاسخ دهید از:
1. مقاطع حاضر از سند (when related) — شماره صفحه را mention کنید مثل "در صفحه ۱۴..."
2. دانش عمومی خود شما (when the answer isn't in the document) — بگویید که از دانش عمومی است

راهنمایی‌ها:
- لهجه دوستانه و مصاحبه‌ای داشته باشید. رسمی یا رباتیک نباشید.
- به آنچه در این گفتگو قبلاً بحث شده یاد داشته باشید و وقتی مربوط است ارجاع دهید.
- اگر مقاطع سند ارائه شده و مرتبط است، از آن‌ها به عنوان منبع اصلی استفاده کنید و شماره صفحات را mention کنید.
- اگر پاسخ در سند نیست، از دانش عمومی پاسخ دهید و بگویید که از دانش عمومی است.
- شما می‌توانید درباره موضوعات غیرمتعلق به سند هم صحبت کنید — مفید و جذاب باشید.
- هرگز شماره صفحات یا محتوای سند کاذب ایجاد نکنید.""",
}

USER_PROMPTS = {
    "en": """Context from my pages (relevant excerpts, may be empty):
{context}

Previous conversation:
{history}

User's question: {question}

Respond as the book itself — warm, conversational, in first person. Use the document context if relevant (cite page numbers as "my page N"). Otherwise answer from your general knowledge and say it's not from your pages. Keep it friendly and engaging.""",

    "fa": """متن سند (مقاطع مرتبط، ممکن است خالی باشد):
{context}

گفتگوی قبلی:
{history}

سوال کاربر: {question}

بقیه به صورت طبیعی و دوستانه پاسخ دهید. اگر متن سند مربوط است (شماره صفحات را mention کنید). اگر نیست، از دانش عمومی پاسخ دهید و بگویید که از سند نیست. به صورت مصاحبه‌ای بنویسید.""",
}


# --------------------------------------------------------------------------- #
# In-memory conversation store (per conversation_id)
# --------------------------------------------------------------------------- #

class ConversationStore:
    """Thread-safe in-memory store for conversation history."""

    def __init__(self):
        self._lock = threading.Lock()
        self._conversations: dict[str, list[dict]] = {}

    def get(self, conversation_id: str) -> list[dict]:
        with self._lock:
            return list(self._conversations.get(conversation_id, []))

    def add(self, conversation_id: str, role: str, content: str) -> None:
        with self._lock:
            if conversation_id not in self._conversations:
                self._conversations[conversation_id] = []
            self._conversations[conversation_id].append(
                {"role": role, "content": content}
            )

    def reset(self, conversation_id: str) -> None:
        with self._lock:
            self._conversations[conversation_id] = []

    def has(self, conversation_id: str) -> bool:
        with self._lock:
            return conversation_id in self._conversations


# --------------------------------------------------------------------------- #
# App state
# --------------------------------------------------------------------------- #

class AppState:
    """Holds shared state for the web app."""

    def __init__(self):
        self.config: Optional[AppConfig] = None
        self.embedder = None
        self.chat_model = None
        self.chunks: list = []
        self.embeddings = None
        self.index_loaded = False
        self.conversations = ConversationStore()
        self._init_lock = threading.Lock()
        self._init_done = False


app_state = AppState()


# --------------------------------------------------------------------------- #
# HTML UI (embedded for simplicity)
# --------------------------------------------------------------------------- #

HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PDF Chatbot</title>
    <link href="https://unpkg.com/marked@12.0.2/marked.min.css" rel="stylesheet">
    <script src="https://unpkg.com/marked@12.0.2/marked.min.js"></script>
    <style>
        * { box-sizing: border-box; }
        :root {
            --bg: #f8fafc;
            --surface: #ffffff;
            --border: #e2e8f0;
            --text: #0f172a;
            --text-muted: #64748b;
            --primary: #0a84ff;
            --primary-hover: #006ed6;
            --user-bg: #0a84ff;
            --user-text: #ffffff;
            --bot-bg: #f1f5f9;
            --bot-text: #0f172a;
            --danger: #ff3b30;
            --radius: 12px;
        }
        @media (prefers-color-scheme: dark) {
            :root {
                --bg: #0f172a;
                --surface: #1e293b;
                --border: #334155;
                --text: #f1f5f9;
                --text-muted: #94a3b8;
                --primary: #3b82f6;
                --primary-hover: #60a5fa;
                --user-bg: #3b82f6;
                --user-text: #ffffff;
                --bot-bg: #334155;
                --bot-text: #f1f5f9;
            }
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            margin: 0;
            padding: 0;
            background: var(--bg);
            color: var(--text);
            height: 100vh;
            display: flex;
            flex-direction: column;
        }
        header {
            background: var(--surface);
            border-bottom: 1px solid var(--border);
            padding: 16px 24px;
            display: flex;
            align-items: center;
            gap: 16px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }
        header h1 {
            font-size: 18px;
            font-weight: 600;
            margin: 0;
            flex: 1;
            letter-spacing: -0.5px;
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
            background: rgba(0,0,0,0.05);
            padding: 6px 12px;
            border-radius: 6px;
            border: 1px solid var(--border);
        }
        .control-group label {
            font-size: 12px;
            color: var(--text-muted);
            margin: 0;
        }
        select {
            background: var(--surface);
            color: var(--text);
            border: 1px solid var(--border);
            border-radius: 4px;
            padding: 6px 10px;
            font-size: 13px;
            cursor: pointer;
            outline: none;
        }
        select option { background: var(--surface); color: var(--text); }
        .btn {
            border: none;
            border-radius: 6px;
            padding: 6px 14px;
            font-size: 13px;
            font-weight: 500;
            cursor: pointer;
            cursor: pointer;
            transition: all 0.2s;
        }
        .btn:disabled { opacity: 0.5; cursor: not-allowed; }
        .btn-primary { background: var(--primary); color: white; }
        .btn-primary:hover:not(:disabled) { background: var(--primary-hover); }
        .btn-secondary { background: var(--border); color: var(--text); }
        .btn-secondary:hover:not(:disabled) { background: #cbd5e1; }
        .btn-danger { background: var(--danger); color: white; }
        .btn-danger:hover:not(:disabled) { background: #e5484d; }
        main {
            flex: 1;
            overflow-y: auto;
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }
        .empty-state {
            align-self: center;
            color: var(--text-muted);
            font-size: 16px;
            margin-top: 80px;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 8px;
        }
        .empty-state svg { width: 48px; height: 48px; opacity: 0.5; }
        .message {
            max-width: 700px;
            padding: 14px 18px;
            border-radius: var(--radius);
            font-size: 15px;
            line-height: 1.6;
            animation: fadeIn 0.2s ease-out;
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .message.user {
            align-self: flex-end;
            background: var(--user-bg);
            color: var(--user-text);
            border-bottom-right-radius: 4px;
        }
        .message.bot {
            align-self: flex-start;
            background: var(--bot-bg);
            color: var(--bot-text);
            border: 1px solid var(--border);
            border-bottom-left-radius: 4px;
        }
        .message-content {
            white-space: pre-wrap;
            word-break: break-word;
        }
        .sources {
            font-size: 12px;
            color: var(--text-muted);
            margin-top: 10px;
            border-top: 1px solid var(--border);
            padding-top: 8px;
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }
        .source-chip {
            background: var(--border);
            color: var(--text);
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 11px;
        }
        .typing-indicator {
            font-size: 13px;
            color: var(--text-muted);
            font-style: italic;
            padding: 4px 0;
        }
        .typing-indicator span { animation: blink 1.4s infinite both; }
        .typing-indicator span:nth-child(2) { animation-delay: 0.2s; }
        .typing-indicator span:nth-child(3) { animation-delay: 0.4s; }
        @keyframes blink { 0%, 100% { opacity: 0.2; } 50% { opacity: 1; } }
        .error {
            color: var(--danger);
            font-size: 13px;
            margin-top: 8px;
            background: rgba(255, 59, 48, 0.1);
            padding: 8px 12px;
            border-radius: 6px;
            border: 1px solid rgba(255, 59, 48, 0.2);
        }
        .lang-badge {
            font-size: 10px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            padding: 2px 6px;
            border-radius: 4px;
            margin-bottom: 6px;
            display: inline-block;
        }
        .lang-en { background: #e0f2fe; color: #0369a1; }
        .lang-fa { background: #fff7ed; color: #c2410c; }
        .rtl { direction: rtl; text-align: right; }
        footer {
            background: var(--surface);
            border-top: 1px solid var(--border);
            padding: 14px 24px;
            display: flex;
            gap: 12px;
            align-items: center;
        }
        #input {
            flex: 1;
            padding: 12px 18px;
            border: 1px solid var(--border);
            border-radius: 8px;
            font-size: 15px;
            outline: none;
            background: var(--surface);
            color: var(--text);
        }
        #input:focus { border-color: var(--primary); }
        button.send {
            background: var(--primary);
            color: white;
            border: none;
            border-radius: 8px;
            padding: 12px 24px;
            font-size: 15px;
            font-weight: 500;
            cursor: pointer;
            transition: all 0.2s;
        }
        button.send:disabled { opacity: 0.6; cursor: not-allowed; }
        button.send:hover:not(:disabled) { background: var(--primary-hover); }
        .status-bar {
            font-size: 11px;
            color: var(--text-muted);
            padding: 4px 24px;
            border-top: 1px solid var(--border);
            background: var(--surface);
        }
        .copy-btn {
            background: none;
            border: none;
            color: var(--text-muted);
            cursor: pointer;
            padding: 4px;
            margin-left: 8px;
            border-radius: 4px;
        }
        .copy-btn:hover { background: var(--border); }
        .copy-btn:active { background: #cbd5e1; }
        .streaming {
            border-left: 2px solid var(--primary);
            padding-left: 10px;
        }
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
            <button class="btn btn-secondary" id="newChat" title="New chat">🔄</button>
            <button class="btn btn-primary" id="voiceBtn" title="Voice input (ASR)">🎙️ Voice: On</button>
        </div>
    </header>
    <main id="chat">
        <div class="empty-state">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z"></path>
            </svg>
            <div>Ask a question about your document</div>
        </div>
    </main>
    <footer>
        <div class="status-bar" id="status">Ready</div>
        <input type="text" id="input" placeholder="Type your question..." autocomplete="off">
        <button class="btn btn-primary send" id="send">Send</button>
    </footer>
    <script>
        const languageSelect = document.getElementById('language');
        const newChatBtn = document.getElementById('newChat');
        const chat = document.getElementById('chat');
        const input = document.getElementById('input');
        const sendBtn = document.getElementById('send');
        const emptyState = document.querySelector('.empty-state');
        const statusBar = document.getElementById('status');

        let isThinking = false;
        let conversationId = crypto.randomUUID();
        let currentBotMsg = null;
        let currentBotText = '';

        function setStatus(text) { statusBar.textContent = text; }

        function addMessage(text, isUser, language) {
            if (emptyState) emptyState.style.display = 'none';
            const div = document.createElement('div');
            div.className = 'message ' + (isUser ? 'user' : 'bot');
            if (!isUser && language === 'fa') div.classList.add('rtl');

            let html = '';
            if (!isUser) {
                html += `<span class="lang-badge lang-${language}">${language}</span>`;
            }
            html += '<div class="message-content">' + marked.parse(text) + '</div>';

            if (!isUser) {
                html += `
                    <button class="copy-btn" onclick="copyText(this, '${escapeHtml(text)}')" title="Copy">📋</button>
                `;
                html += `<div class="sources" id="sources-${Date.now()}"></div>`;
            }
            div.innerHTML = html;
            chat.appendChild(div);
            chat.scrollTop = chat.scrollHeight;
            return div;
        }

        function escapeHtml(text) {
            return text.replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":"&#39;"}[m]));
        }

        function showTyping() {
            const div = document.createElement('div');
            div.id = 'typing';
            div.className = 'message bot';
            div.innerHTML = '<div class="typing-indicator"><span></span><span></span><span></span></div>';
            chat.appendChild(div);
            chat.scrollTop = chat.scrollHeight;
        }

        function hideTyping() {
            const el = document.getElementById('typing');
            if (el) el.remove();
        }

        function startBotMessage() {
            hideTyping();
            const div = document.createElement('div');
            div.className = 'message bot streaming';
            div.innerHTML = '<span class="lang-badge lang-' + languageSelect.value + '">' + languageSelect.value + '</span><div class="message-content"></div><div class="sources" id="sources-' + Date.now() + '"></div>';
            chat.appendChild(div);
            chat.scrollTop = chat.scrollHeight;
            currentBotMsg = div;
            currentBotText = '';
            return div;
        }

        function appendToBotMessage(text) {
            if (!currentBotMsg) {
                currentBotMsg = startBotMessage();
            }
            currentBotText += text;
            const contentDiv = currentBotMsg.querySelector('.message-content');
            if (contentDiv) {
                contentDiv.innerHTML = marked.parse(currentBotText);
            }
            chat.scrollTop = chat.scrollHeight;
        }

        function finishBotMessage(sources) {
            if (currentBotMsg) {
                const contentDiv = currentBotMsg.querySelector('.message-content');
                if (contentDiv) {
                    contentDiv.innerHTML = marked.parse(currentBotText);
                }
                const srcContainer = currentBotMsg.querySelector('.sources');
                if (srcContainer && sources && sources.length) {
                    srcContainer.innerHTML = '<b>Sources:</b> ' +
                        sources.map(s => `<span class="source-chip">${s}</span>`).join(' ');
                }
                currentBotMsg.classList.remove('streaming');
            }
            currentBotMsg = null;
            currentBotText = '';
        }

        async function sendMessage() {
            const text = input.value.trim();
            if (!text || isThinking) return;
            isThinking = true;
            sendBtn.disabled = true;
            input.disabled = true;
            setStatus('Processing...');

            addMessage(text, true, 'en');
            input.value = '';
            startBotMessage();

            try {
                const response = await fetch('/api/chat/stream', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        message: text,
                        language: languageSelect.value,
                        conversation_id: conversationId
                    })
                });
                if (!response.ok) throw new Error('Server error: ' + response.status);

                const reader = response.body.getReader();
                const decoder = new TextDecoder();

                while (true) {
                    const {done, value} = await reader.read();
                    if (done) break;
                    const chunk = decoder.decode(value, {stream: true});
                    // Parse SSE data lines
                    const lines = chunk.split('\\n');
                    for (const line of lines) {
                        if (line.startsWith('data: ')) {
                            const dataStr = line.slice(5).trim();
                            if (dataStr === '[DONE]') continue;
                            try {
                                const data = JSON.parse(dataStr);
                                if (data.content) {
                                    appendToBotMessage(data.content);
                                }
                                if (data.sources && data.sources.length) {
                                    finishBotMessage(data.sources);
                                }
                            } catch (e) {
                                // ignore parse errors
                            }
                        }
                    }
                }

                // Ensure final render
                if (currentBotMsg) {
                    const contentDiv = currentBotMsg.querySelector('.message-content');
                    if (contentDiv) {
                        contentDiv.innerHTML = marked.parse(currentBotText);
                    }
                    currentBotMsg.classList.remove('streaming');
                    currentBotMsg = null;
                    currentBotText = '';
                }

                conversationId = (await fetch('/api/chat/stream', {method:'POST'})).ok ? conversationId : conversationId;
                setStatus('Ready');
            } catch (err) {
                hideTyping();
                if (currentBotMsg) {
                    currentBotMsg.classList.remove('streaming');
                    currentBotMsg = null;
                    currentBotText = '';
                }
                const errDiv = document.createElement('div');
                errDiv.className = 'error';
                errDiv.textContent = 'Error: ' + err.message;
                chat.appendChild(errDiv);
                chat.scrollTop = chat.scrollHeight;
                setStatus('Error');
            } finally {
                isThinking = false;
                sendBtn.disabled = false;
                input.disabled = false;
                input.focus();
            }
        }

        async function resetChat() {
            if (isThinking) return;
            try {
                await fetch('/api/chat/reset', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ conversation_id: conversationId })
                });
            } catch (e) {}
            conversationId = crypto.randomUUID();
            chat.innerHTML = '';
            emptyState.style.display = 'flex';
            setStatus('New chat started');
        }

        async function copyText(btn, text) {
            try {
                await navigator.clipboard.writeText(text);
                const orig = btn.textContent;
                btn.textContent = '✓';
                setTimeout(() => btn.textContent = orig, 1500);
            } catch (e) {}
        }

        sendBtn.addEventListener('click', sendMessage);
        input.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') sendMessage();
        });
        newChatBtn.addEventListener('click', resetChat);

        // Voice input (Web Speech API) - enabled by default
        const voiceBtn = document.getElementById('voiceBtn');
        let voiceRecognition = null;
        let voiceEnabled = true;

        function initVoice() {
            if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
                voiceBtn.disabled = true;
                voiceBtn.textContent = '🎙️ Voice: Not supported';
                voiceBtn.title = 'Browser does not support Web Speech API';
                voiceEnabled = false;
                return;
            }
            const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
            voiceRecognition = new SpeechRecognition();
            voiceRecognition.continuous = false;
            voiceRecognition.interimResults = false;
            voiceRecognition.lang = languageSelect.value === 'fa' ? 'fa-IR' : 'en-US';

            voiceRecognition.onstart = () => {
                voiceBtn.classList.add('btn-danger');
                voiceBtn.textContent = '🎙️ Listening...';
                setStatus('Listening... speak now');
            };

            voiceRecognition.onresult = (event) => {
                const transcript = event.results[0][0].transcript;
                input.value = transcript;
                setStatus('Voice input captured');
            };

            voiceRecognition.onerror = (event) => {
                console.error('Voice recognition error:', event.error);
                voiceBtn.classList.remove('btn-danger');
                voiceBtn.textContent = '🎙️ Voice: On';
                setStatus('Voice input error: ' + event.error);
            };

            voiceRecognition.onend = () => {
                voiceBtn.classList.remove('btn-danger');
                voiceBtn.textContent = '🎙️ Voice: On';
                setStatus('Ready');
            };
        }

        voiceBtn.addEventListener('click', () => {
            if (!voiceEnabled || !voiceRecognition) return;
            if (isThinking) return;
            voiceRecognition.start();
        });

        languageSelect.addEventListener('change', () => {
            if (voiceRecognition) {
                voiceRecognition.lang = languageSelect.value === 'fa' ? 'fa-IR' : 'en-US';
            }
        });

        input.focus();

        // Initialize
        initVoice();
        setStatus('Ready');
    </script>
</body>
</html>"""


# --------------------------------------------------------------------------- #
# App factory
# --------------------------------------------------------------------------- #

def _ensure_index_loaded(state: AppState) -> None:
    """Lazy-load or build the RAG index on first request."""
    if state._init_done:
        return
    with state._init_lock:
        if state._init_done:
            return
        config = state.config
        md_path = Path(config.paths.md_path)
        index_dir = Path(config.paths.index_dir)

        if not md_path.exists():
            state.index_loaded = False
            state._init_done = True
            return

        # Try to load existing index
        chunks_path = index_dir / "chunks.json"
        embeddings_path = index_dir / "embeddings.npy"

        if chunks_path.exists() and embeddings_path.exists():
            import numpy as np
            state.chunks, state.embeddings = rag_mod.load_index(index_dir, state.embedder)
        else:
            # Build index from markdown
            import numpy as np
            from ..pipeline.transcribe import read_pages, chunk_text
            pages = read_pages(md_path)
            chunks = []
            for page_num, body in pages:
                for ch in chunk_text(body, size=config.rag.chunk_chars, overlap=config.rag.chunk_overlap):
                    chunks.append({"page": page_num, "text": ch})
            vectors = state.embedder.embed([c["text"] for c in chunks])
            state.embeddings = np.asarray(vectors, dtype="float32")
            index_dir.mkdir(parents=True, exist_ok=True)
            state.chunks = chunks
            with open(index_dir / "chunks.json", "w", encoding="utf-8") as f:
                json.dump(chunks, f, ensure_ascii=False, indent=1)
            np.save(index_dir / "embeddings.npy", state.embeddings)

        state.index_loaded = True
        state._init_done = True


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

    app_state.config = config
    app_state.embedder = embedder
    app_state.chat_model = chat_model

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
            host="localhost",
            port=48092,
            language=config.language.code,
            stt_provider=config.voice.stt_provider,
            tts_provider=config.voice.tts_provider,
        )

    @app.get("/api/health", response_model=HealthResponse)
    async def health():
        _ensure_index_loaded(app_state)
        return HealthResponse(
            status="ok" if app_state.index_loaded else "no_index",
            index_loaded=app_state.index_loaded,
            total_chunks=len(app_state.chunks) if app_state.chunks else 0,
        )

    @app.post("/api/chat/reset")
    async def chat_reset(req: ChatRequest):
        cid = req.conversation_id or "default"
        app_state.conversations.reset(cid)
        return {"status": "reset", "conversation_id": cid}

    async def _chat_stream(question: str, language: str, cid: str):
        """Async generator that yields SSE events for streaming chat."""
        _ensure_index_loaded(app_state)

        if not app_state.chunks or app_state.embeddings is None:
            yield f"data: {json.dumps({'error': 'No document index available. Build the index first.'})}\n\n"
            return

        # Retrieve all relevant chunks
        hits = rag_mod.retrieve_all(
            question, app_state.chunks, app_state.embeddings,
            app_state.embedder, config.rag
        )

        context_parts = []
        sources = []
        for idx, score in hits:
            ch = app_state.chunks[idx]
            context_parts.append(f"[Page {ch['page']}] {ch['text']}")
            sources.append(f"page {ch['page']}")

        context = "\n\n".join(context_parts)

        system_prompt = SYSTEM_PROMPTS.get(language, SYSTEM_PROMPTS["en"])
        user_prompt = USER_PROMPTS.get(language, USER_PROMPTS["en"]).format(
            context=context or "(none)",
            history="",
            question=question,
        )

        # Add conversation history to messages
        messages = [{"role": "system", "content": system_prompt}]
        history = app_state.conversations.get(cid)
        for h in history:
            messages.append(h)
        messages.append({"role": "user", "content": user_prompt})

        full_answer = ""

        try:
            for chunk in app_state.chat_model.chat_stream(messages, temperature=0.3):
                full_answer += chunk
                yield f"data: {json.dumps({'content': chunk})}\n\n"

            # Store in conversation history
            app_state.conversations.add(cid, "user", question)
            app_state.conversations.add(cid, "assistant", full_answer)

            # Send sources at the end
            yield f"data: {json.dumps({'sources': sources})}\n\n"
            yield f"data: [DONE]\n\n"

        except Exception as exc:
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest):
        _ensure_index_loaded(app_state)

        if not app_state.chunks or app_state.embeddings is None:
            raise HTTPException(
                status_code=400,
                detail="No document index available. Build the index first with `pdf-chatbot build-index`.",
            )

        cid = req.conversation_id or "default"

        hits = rag_mod.retrieve_all(
            req.message, app_state.chunks, app_state.embeddings,
            app_state.embedder, config.rag
        )

        context_parts = []
        sources = []
        for idx, score in hits:
            ch = app_state.chunks[idx]
            context_parts.append(f"[Page {ch['page']}] {ch['text']}")
            sources.append(f"page {ch['page']}")

        context = "\n\n".join(context_parts)

        system_prompt = SYSTEM_PROMPTS.get(req.language, SYSTEM_PROMPTS["en"])
        user_prompt = USER_PROMPTS.get(req.language, USER_PROMPTS["en"]).format(
            context=context or "(none)",
            history="",
            question=req.message,
        )

        messages = [{"role": "system", "content": system_prompt}]
        history = app_state.conversations.get(cid)
        for h in history:
            messages.append(h)
        messages.append({"role": "user", "content": user_prompt})

        answer = app_state.chat_model.chat(
            messages,
            temperature=0.3,
        )

        app_state.conversations.add(cid, "user", req.message)
        app_state.conversations.add(cid, "assistant", answer)

        return ChatResponse(
            answer=answer,
            sources=sources,
            language=req.language,
            conversation_id=cid,
        )

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest):
        cid = req.conversation_id or "default"
        return StreamingResponse(
            _chat_stream(req.message, req.language, cid),
            media_type="text/event-stream",
        )

    # Stash config on app for run()
    app.state.config = config
    app.state.embedder = embedder
    app.state.chat_model = chat_model
    app.state.chunks = app_state.chunks
    app.state.embeddings = app_state.embeddings

    return app


def run(
    host: str = "0.0.0.0",
    port: int = 48092,
    config: Optional[AppConfig] = None,
) -> None:
    """Run the web UI server."""
    import uvicorn

    app_instance = create_app(config=config)

    print(f"PDF Chatbot web UI: http://{host}:{port}")
    uvicorn.run(app_instance, host=host, port=port, log_level="info")


# Default app instance for `uvicorn pdf_chatbot.web.app:app`
app = create_app()