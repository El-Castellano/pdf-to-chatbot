"""FastAPI web UI for pdf-chatbot.

Serves a local HTML/JS chat interface on a configurable host and port
(default: http://localhost:48092).

Endpoints:
  GET  /                 - serve the web UI
  POST /api/chat         - send a message, get a RAG answer with citations
  POST /api/chat/stream  - send a message, stream answer via SSE
  GET  /api/languages    - list available languages
  GET  /api/config       - return app configuration
  GET  /api/health       - health check
  POST /api/chat/reset   - clear conversation history
  GET  /api/documents    - list uploaded documents
  POST /api/documents    - upload a new PDF document
  DELETE /api/documents/{doc_id} - delete a document
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import uuid
from pathlib import Path
from typing import AsyncGenerator, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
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


class DocumentInfo(BaseModel):
    id: str
    name: str
    size: int
    pages: int
    status: str  # "ready", "indexing", "error"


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
# Document store
# --------------------------------------------------------------------------- #

class DocumentStore:
    """In-memory store for uploaded documents."""

    def __init__(self):
        self._lock = threading.Lock()
        self._docs: dict[str, dict] = {}
        self._order: list[str] = []

    def add(self, doc_id: str, name: str, size: int, pages: int, status: str = "ready") -> None:
        with self._lock:
            self._docs[doc_id] = {
                "id": doc_id,
                "name": name,
                "size": size,
                "pages": pages,
                "status": status,
            }
            if doc_id not in self._order:
                self._order.append(doc_id)

    def get_all(self) -> list[dict]:
        with self._lock:
            return [dict(self._docs[d]) for d in reversed(self._order)]

    def get(self, doc_id: str) -> Optional[dict]:
        with self._lock:
            d = self._docs.get(doc_id)
            return dict(d) if d else None

    def remove(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id in self._docs:
                del self._docs[doc_id]
                self._order = [d for d in self._order if d != doc_id]
                return True
            return False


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
        self.documents = DocumentStore()
        self._init_lock = threading.Lock()
        self._init_done = False


app_state = AppState()


# --------------------------------------------------------------------------- #
# HTML UI (single embedded file)
# --------------------------------------------------------------------------- #

HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PDF Chatbot</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/highlightjs"></script>
    <script>
        tailwind.config = {
            darkMode: 'class',
            theme: {
                extend: {
                    colors: {
                        book: {
                            50: '#f0f9ff',
                            100: '#e0f2fe',
                            500: '#0ea5e9',
                            600: '#0284c7',
                            900: '#0c4a6e',
                        }
                    }
                }
            }
        }
    </script>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

        body {
            font-family: 'Inter', system-ui, -apple-system, sans-serif;
        }

        .mono {
            font-family: 'JetBrains Mono', monospace;
        }

        /* Custom scrollbar */
        .custom-scrollbar::-webkit-scrollbar {
            width: 8px;
        }
        .custom-scrollbar::-webkit-scrollbar-track {
            background: transparent;
        }
        .custom-scrollbar::-webkit-scrollbar-thumb {
            background: #cbd5e1;
            border-radius: 4px;
        }
        .custom-scrollbar::-webkit-scrollbar-thumb:hover {
            background: #94a3b8;
        }

        /* Message bubble animations */
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .message-fade-in {
            animation: fadeIn 0.3s ease-out forwards;
        }

        @keyframes typing {
            0%, 60%, 100% { transform: translateY(0); }
            30% { transform: translateY(-5px); }
        }

        .typing-dot {
            animation: typing 1.4s infinite both;
        }
        .typing-dot:nth-child(1) { animation-delay: 0s; }
        .typing-dot:nth-child(2) { animation-delay: 0.2s; }
        .typing-dot:nth-child(3) { animation-delay: 0.4s; }

        /* Citation chip */
        .source-chip {
            cursor: pointer;
            transition: all 0.2s;
        }
        .source-chip:hover {
            background: #bfdbfe;
            transform: translateY(-1px);
        }

        /* Dark mode */
        [data-theme='dark'] {
            --bg-body: #0f172a;
            --bg-surface: #1e293b;
            --border-color: #334155;
            --text-main: #f1f5f9;
            --text-muted: #94a3b8;
        }

        /* Drag over highlight */
        .drag-over {
            border-color: #0ea5e9 !important;
            background: rgba(14, 165, 239, 0.1) !important;
        }

        /* Loader */
        .loader {
            width: 24px;
            height: 24px;
            border: 2px solid #f3f3f3;
            border-top: 2px solid #0ea5e9;
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body class="bg-gray-50 dark:bg-gray-900 text-gray-900 dark:text-gray-100 h-screen flex flex-col overflow-hidden transition-colors duration-300">

    <!-- Sidebar -->
    <aside id="sidebar" class="hidden lg:flex flex-col w-72 bg-white dark:bg-gray-800 border-r border-gray-200 dark:border-gray-700 z-20">
        <div class="p-5 border-b border-gray-200 dark:border-gray-700">
            <h1 class="text-lg font-bold text-gray-900 dark:text-white flex items-center gap-2">
                <i class="fa-solid fa-book text-blue-500"></i>
                <span>Book Chat</span>
            </h1>
            <p class="text-xs text-gray-500 dark:text-gray-400 mt-1">
                <span id="doc-status" class="flex items-center gap-1">
                    <span class="w-2 h-2 rounded-full bg-green-500 animate-pulse"></span>
                    Connected
                </span>
            </p>
        </div>

        <!-- Conversations -->
        <div class="flex-1 overflow-y-auto custom-scrollbar p-4 space-y-4">
            <h2 class="text-xs font-semibold text-gray-500 dark:text-gray-400 uppercase tracking-wider mb-3">Conversations</h2>
            <div id="conversations-list" class="space-y-2">
                <!-- Conversations populated by JS -->
            </div>
            <button id="new-chat-btn" class="w-full flex items-center gap-2 px-3 py-2 text-sm text-gray-600 dark:text-gray-300 bg-gray-50 dark:bg-gray-700 rounded-lg hover:bg-gray-100 dark:hover:bg-gray-600 transition-colors">
                <i class="fa-solid fa-plus"></i>
                <span>New chat</span>
            </button>
        </div>

        <!-- Documents -->
        <div class="flex-1 overflow-y-auto custom-scrollbar p-4 space-y-4 border-t border-gray-200 dark:border-gray-700 mt-4">
            <div class="flex items-center justify-between mb-3">
                <h2 class="text-xs font-semibold text-gray-500 dark:text-gray-400 uppercase tracking-wider">Documents</h2>
                <button id="upload-doc-btn" class="text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline">
                    <i class="fa-solid fa-plus mr-1"></i>Upload
                </button>
            </div>
            <div id="documents-list" class="space-y-2">
                <!-- Documents populated by JS -->
            </div>
            <!-- Hidden file input -->
            <input type="file" id="file-input" accept=".pdf" class="hidden">
        </div>
    </aside>

    <!-- Main content -->
    <div class="flex-1 flex flex-col h-screen overflow-hidden">
        <!-- Header -->
        <header class="h-14 bg-white dark:bg-gray-800 border-b border-gray-200 dark:border-gray-700 flex items-center justify-between px-6 z-10">
            <div class="flex items-center gap-4">
                <button id="toggle-sidebar" class="lg:hidden p-2 text-gray-500 hover:text-gray-700 dark:hover:text-white rounded-lg hover:bg-gray-100 dark:hover:bg-gray-700">
                    <i class="fa-solid fa-bars"></i>
                </button>
                <div class="flex items-center gap-3">
                    <div class="w-8 h-8 rounded-lg bg-blue-100 dark:bg-blue-900 flex items-center justify-center text-blue-600 dark:text-blue-400 font-bold">
                        <i class="fa-solid fa-book-open-reader"></i>
                    </div>
                    <div>
                        <h1 class="text-sm font-bold text-gray-900 dark:text-white">Book Chat</h1>
                        <p class="text-xs text-gray-500 dark:text-gray-400">Ask questions about your document</p>
                    </div>
                </div>
            </div>
            <div class="flex items-center gap-3">
                <!-- Language selector -->
                <div class="flex items-center gap-2 px-3 py-2 bg-gray-50 dark:bg-gray-700 rounded-lg border border-gray-200 dark:border-gray-600">
                    <i class="fa-solid fa-globe text-gray-400 text-xs"></i>
                    <select id="language-select" class="text-xs text-gray-900 dark:text-white bg-transparent border-none focus:ring-0">
                        <option value="en">English</option>
                        <option value="fa">فارسی (Persian)</option>
                    </select>
                </div>
                <!-- Settings -->
                <button id="settings-btn" class="p-2 text-gray-500 hover:text-blue-600 dark:text-gray-300 dark:hover:text-white rounded-lg hover:bg-gray-100 dark:hover:bg-gray-600" title="Settings">
                    <i class="fa-solid fa-gear"></i>
                </button>
                <!-- Settings modal -->
                <div id="settings-modal" class="fixed inset-0 z-50 hidden">
                    <div class="absolute inset-0 bg-black/50 backdrop-blur-sm" onclick="document.getElementById('settings-modal').classList.add('hidden')"></div>
                    <div class="absolute top-4 left-4 right-4 bottom-4 bg-white dark:bg-gray-800 rounded-xl shadow-2xl border border-gray-200 dark:border-gray-600 flex flex-col w-full max-w-md max-h-[80vh]">
                        <div class="p-4 border-b border-gray-200 dark:border-gray-600">
                            <h2 class="text-lg font-bold text-gray-900 dark:text-white">Settings</h2>
                            <button onclick="document.getElementById('settings-modal').classList.add('hidden')" class="absolute right-3 top-3 text-gray-400 hover:text-gray-600 dark:text-gray-300 dark:hover:text-white">
                                <i class="fa-solid fa-xmark"></i>
                            </button>
                        </div>
                        <div class="p-4 overflow-y-auto custom-scrollbar">
                            <div class="mb-4">
                                <label class="text-xs font-semibold text-gray-500 dark:text-gray-400 uppercase tracking-wider mb-2">Model</label>
                                <select id="settings-model" class="w-full px-3 py-2 bg-white dark:bg-gray-700 border border-gray-300 dark:border-gray-600 rounded-lg text-sm text-gray-900 dark:text-white focus:ring-2 focus:ring-blue-500 outline-none">
                                    <option value="qwen3.5:2b">Qwen3.5:2b</option>
                                    <option value="lfm3-omni:latest">LFM3-Omni:latest</option>
                                    <option value="gemma3:1b">Gemma3:1b</option>
                                </select>
                            </div>
                            <div class="mb-4">
                                <label class="text-xs font-semibold text-gray-500 dark:text-gray-400 uppercase tracking-wider mb-2">Temperature</label>
                                <input type="range" id="settings-temperature" min="0" max="1" step="0.1" class="w-full accent-blue-500">
                                <div class="flex justify-between text-xs text-gray-500 mt-1">
                                    <span>0.0</span>
                                    <span>0.5</span>
                                    <span>1.0</span>
                                </div>
                            </div>
                            <div class="mb-4 flex items-center gap-2">
                                <input type="checkbox" id="settings-tts" class="w-4 h-4 rounded bg-gray-200 dark:bg-gray-600 border-gray-300 dark:border-gray-500 accent-blue-500">
                                <label class="text-sm text-gray-700 dark:text-gray-200">Enable voice output (TTS)</label>
                            </div>
                            <div class="mb-4 flex items-center gap-2">
                                <input type="checkbox" id="settings-stt" class="w-4 h-4 rounded bg-gray-200 dark:bg-gray-600 border-gray-300 dark:border-gray-500 accent-blue-500">
                                <label class="text-sm text-gray-700 dark:text-gray-200">Enable voice input (STT)</label>
                            </div>
                        </div>
                        <div class="p-3 border-t border-gray-200 dark:border-gray-600 bg-gray-50 dark:bg-gray-700 flex justify-end gap-2">
                            <button onclick="document.getElementById('settings-modal').classList.add('hidden')" class="px-4 py-2 text-sm text-gray-600 dark:text-gray-300 hover:bg-gray-200 dark:hover:bg-gray-600 rounded-lg">
                                Cancel
                            </button>
                            <button onclick="saveSettings()" class="px-4 py-2 text-sm text-white bg-blue-600 hover:bg-blue-700 rounded-lg">
                                Save
                            </button>
                        </div>
                    </div>
                </div>
            </div>
        </header>

        <!-- Chat area -->
        <main id="chat-container" class="flex-1 overflow-hidden relative">
            <!-- Empty state -->
            <div id="empty-state" class="absolute inset-0 flex flex-col items-center justify-center p-8 text-center">
                <div class="w-24 h-24 bg-blue-50 dark:bg-blue-900/20 rounded-full flex items-center justify-center mb-6">
                    <i class="fa-solid fa-book-open-reader text-4xl text-blue-500 dark:text-blue-400"></i>
                </div>
                <h2 class="text-xl font-bold text-gray-900 dark:text-white mb-2">Ask me anything</div>
                <p class="text-gray-600 dark:text-gray-400 max-w-md mx-auto">
                    I'm your book assistant. I've read the document and can answer questions about it — or chat about anything else.
                </p>
                <div class="mt-8 grid grid-cols-2 gap-2">
                    <button onclick="setExampleQuestion('What are the key topics covered in this document?')" class="px-4 py-2 text-sm text-gray-600 dark:text-gray-300 bg-gray-50 dark:bg-gray-700 rounded-lg hover:bg-gray-200 dark:hover:bg-gray-600 text-left">
                        Key topics
                    </button>
                    <button onclick="setExampleQuestion('Summarize the main points of chapter 1')" class="px-4 py-2 text-sm text-gray-600 dark:text-gray-300 bg-gray-50 dark:bg-gray-700 rounded-lg hover:bg-gray-200 dark:hover:bg-gray-600 text-left">
                        Summarize chapter 1
                    </button>
                    <button onclick="setExampleQuestion('What page contains information about copper-nickel alloys?')" class="px-4 py-2 text-sm text-gray-600 dark:text-gray-300 bg-gray-50 dark:bg-gray-700 rounded-lg hover:bg-gray-200 dark:hover:bg-gray-600 text-left">
                        Find page about alloys
                    </button>
                    <button onclick="setExampleQuestion('Explain the concept of cold-working in copper')" class="px-4 py-2 text-sm text-gray-600 dark:text-gray-300 bg-gray-50 dark:bg-gray-700 rounded-lg hover:bg-gray-200 dark:hover:bg-gray-600 text-left">
                        Cold-working copper
                    </button>
                </div>
            </div>

            <!-- Messages -->
            <div id="messages" class="flex-1 overflow-y-auto custom-scrollbar p-4 space-y-4">
                <!-- Messages populated by JS -->
            </div>

            <!-- Typing indicator -->
            <div id="typing-indicator" class="hidden flex-1 overflow-y-auto custom-scrollbar p-4 flex flex-col">
                <div class="message bot message-fade-in">
                    <div class="message-content">
                        <span class="lang-badge lang-en">en</span>
                        <div class="typing-indicator-wrapper" style="max-width: 150px;">
                            <span class="typing-dot"></span>
                            <span class="typing-dot"></span>
                            <span class="typing-dot"></span>
                        </div>
                    </div>
                </div>
            </div>
        </main>

        <!-- Footer / Input -->
        <footer class="border-t border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-800 p-4">
            <div class="flex items-end gap-2">
                <button id="attach-btn" class="p-2.5 text-gray-400 hover:text-gray-600 dark:text-gray-300 dark:hover:text-white rounded-lg hover:bg-gray-100 dark:hover:bg-gray-600" title="Attach file">
                    <i class="fa-solid fa-paperclip"></i>
                </button>
                <input id="message-input" type="text" placeholder="Ask me anything..." class="flex-1 px-4 py-2.5 text-sm text-gray-900 dark:text-white bg-gray-50 dark:bg-gray-700 border border-gray-200 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-blue-500 outline-none" autocomplete="off">
                <button id="send-btn" class="px-6 py-2.5 bg-blue-600 dark:bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:bg-gray-300 disabled:opacity-50 disabled:cursor-not-allowed transition-all">
                    Send
                </button>
            </div>
            <div class="mt-2 flex items-center justify-between px-2 text-xs text-gray-500 dark:text-gray-400">
                <span id="doc-count">No document loaded</span>
                <button onclick="document.getElementById('file-input').click()" class="text-sm hover:text-blue-600 dark:hover:text-blue-400 underline">
                    Upload a document
                </button>
            </div>
        </footer>
    </div>

    <!-- Hidden file input -->
    <input type="file" id="file-input" accept=".pdf" class="hidden">

    <script>
        // --- State ---
        let conversationId = crypto.randomUUID();
        let isThinking = false;
        let currentBotMsg = null;
        let currentBotText = '';
        let language = 'en';
        let config = { model: 'qwen3.5:2b', temperature: 0.3, tts: false, stt: false };

        // --- Elements ---
        const languageSelect = document.getElementById('language');
        const chat = document.getElementById('chat');
        const input = document.getElementById('message-input');
        const sendBtn = document.getElementById('send-btn');
        const emptyState = document.getElementById('empty-state');
        const statusBar = document.getElementById('status');
        const docCount = document.getElementById('doc-count');
        const typingIndicator = document.getElementById('typing-indicator');

        // --- Init ---
        function setStatus(text) { statusBar.textContent = text; }

        function escapeHtml(text) {
            return text.replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":"&#39;"}[m]));
        }

        function setExampleQuestion(text) {
            input.value = text;
            input.focus();
        }

        // --- Message rendering ---
        function addUserMessage(text) {
            if (emptyState) emptyState.style.display = 'none';
            const div = document.createElement('div');
            div.className = 'message-fade-in flex justify-end';
            div.innerHTML = `
                <div class="max-w-[80%] bg-blue-600 dark:bg-blue-600 text-white rounded-2xl rounded-tr-none px-4 py-3 message-content">${marked.parse(text)}</div>
                <div class="text-[10px] text-blue-300 mt-1">You</div>
            `;
            chat.appendChild(div);
            chat.scrollTop = chat.scrollHeight;
            return div;
        }

        function addBotMessage(text, language, sources) {
            if (emptyState) emptyState.style.display = 'none';
            const div = document.createElement('div');
            div.className = 'message-fade-in flex justify-start';
            const langClass = language === 'fa' ? 'rtl' : '';
            let sourcesHtml = '';
            if (sources && sources.length) {
                sourcesHtml = `<div class="sources mt-2"><b style="font-size: 10px; color: #64748b;">Sources:</b> ${sources.map(s => `<span class="source-chip text-xs bg-blue-100 dark:bg-blue-900/50 text-blue-600 dark:text-blue-400 px-2 py-1 rounded ml-1">${s}</span>`).join(' ')}</div>`;
            }
            div.innerHTML = `
                <div class="max-w-[80%] bg-gray-100 dark:bg-gray-700 text-gray-900 dark:text-white rounded-2xl rounded-tl-none px-4 py-3 relative group">
                    <span class="lang-badge ${language === 'fa' ? 'lang-fa' : 'lang-en'}">${language}</span>
                    <div class="message-content">${marked.parse(text)}</div>
                    ${sourcesHtml}
                </div>
                <div class="text-[10px] text-blue-500 mt-1">Book Chat</div>
            `;
            chat.appendChild(div);
            chat.scrollTop = chat.scrollHeight;
            return div;
        }

        function startBotMessage(language) {
            const div = document.createElement('div');
            div.className = 'flex justify-start message-fade-in';
            div.innerHTML = `
                <div class="max-w-[80%] bg-gray-100 dark:bg-gray-700 text-gray-900 dark:text-white rounded-2xl rounded-tl-none px-4 py-3 relative group streaming">
                    <span class="lang-badge ${language === 'fa' ? 'lang-fa' : 'lang-en'}">${language}</span>
                    <div class="message-content"></div>
                    <div class="sources mt-2"></div>
                </div>
                <div class="text-[10px] text-blue-500 mt-1">Book Chat</div>
            `;
            chat.appendChild(div);
            chat.scrollTop = chat.scrollHeight;
            currentBotMsg = div;
            currentBotText = '';
            return div;
        }

        function appendToBotMessage(text) {
            if (!currentBotMsg) {
                currentBotMsg = startBotMessage(language);
            }
            currentBotText += text;
            const contentDiv = currentBotMsg.querySelector('.message-content');
            if (contentDiv) {
                contentDiv.innerHTML = marked.parse(currentBotText);
                hljs.highlightElement(contentDiv);
            }
            chat.scrollTop = chat.scrollHeight;
        }

        function finishBotMessage(sources) {
            if (currentBotMsg) {
                const contentDiv = currentBotMsg.querySelector('.message-content');
                if (contentDiv) {
                    contentDiv.innerHTML = marked.parse(currentBotText);
                    hljs.highlightElement(contentDiv);
                }
                const srcContainer = currentBotMsg.querySelector('.sources');
                if (srcContainer && sources && sources.length) {
                    srcContainer.innerHTML = '<b class="text-[10px] text-gray-500 dark:text-gray-400">Sources:</b> ' +
                        sources.map(s => `<span class="source-chip text-xs bg-blue-100 dark:bg-blue-900/50 text-blue-600 dark:text-blue-400 px-2 py-1 rounded ml-1">${s}</span>`).join(' ');
                }
                currentBotMsg.classList.remove('streaming');
                currentBotMsg = null;
                currentBotText = '';
            }
        }

        // --- Chat logic ---
        async function sendMessage() {
            const text = input.value.trim();
            if (!text || isThinking) return;
            isThinking = true;
            sendBtn.disabled = true;
            input.disabled = true;
            setStatus('Processing...');

            addUserMessage(text);
            input.value = '';
            startBotMessage(language);

            try {
                const response = await fetch('/api/chat/stream', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        message: text,
                        language: language,
                        conversation_id: conversationId
                    })
                });

                if (!response.ok) throw new Error('Server error: ' + response.status);

                const reader = response.body.getReader();
                const decoder = new TextDecoder();

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    const chunk = decoder.decode(value, { stream: true });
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
                        hljs.highlightElement(contentDiv);
                    }
                    currentBotMsg.classList.remove('streaming');
                    currentBotMsg = null;
                    currentBotText = '';
                }

                conversationId = await (await fetch('/api/chat/stream', { method: 'POST' })).ok ? conversationId : conversationId;
                setStatus('Ready');
            } catch (err) {
                hideTyping();
                if (currentBotMsg) {
                    currentBotMsg.classList.remove('streaming');
                    currentBotMsg = null;
                    currentBotText = '';
                }
                const errDiv = document.createElement('div');
                errDiv.className = 'flex justify-start';
                errDiv.innerHTML = `
                    <div class="max-w-[80%] bg-red-50 dark:bg-red-900/20 rounded-2xl rounded-tl-none px-4 py-3 text-red-600 dark:text-red-400 text-sm">
                        Error: ${err.message}
                    </div>
                `;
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

        // --- Voice input ---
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
            voiceRecognition.lang = language === 'fa' ? 'fa-IR' : 'en-US';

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
                setStatus('Voice input error');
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
            language = languageSelect.value;
            if (voiceRecognition) {
                voiceRecognition.lang = language === 'fa' ? 'fa-IR' : 'en-US';
            }
        });

        input.focus();

        // Initialize
        initVoice();
        setStatus('Ready');

        sendBtn.addEventListener('click', sendMessage);
        input.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') sendMessage();
        });

        document.getElementById('new-chat-btn').addEventListener('click', resetChat);

        document.getElementById('file-input').addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                uploadFile(e.target.files[0]);
                e.target.value = '';
            }
        });

        document.getElementById('attach-btn').addEventListener('click', () => {
            document.getElementById('file-input').click();
        });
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

    app.state.config = config
    app.state.embedder = embedder
    app.state.chat_model = chat_model
    app.state.chunks = app_state.chunks
    app.state.embeddings = app_state.embeddings

    return app


async def _chat_stream(question: str, language: str, cid: str):
    """Async generator that yields SSE events for streaming chat."""
    _ensure_index_loaded(app_state)

    if not app_state.chunks or app_state.embeddings is None:
        yield f"data: {json.dumps({'error': 'No document index available. Build the index first.'})}\n\n"
        return

    hits = rag_mod.retrieve_all(
        question, app_state.chunks, app_state.embeddings,
        app_state.embedder, app_state.config.rag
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

        app_state.conversations.add(cid, "user", question)
        app_state.conversations.add(cid, "assistant", full_answer)

        yield f"data: {json.dumps({'sources': sources})}\n\n"
        yield f"data: [DONE]\n\n"

    except Exception as exc:
        yield f"data: {json.dumps({'error': str(exc)})}\n\n"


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
