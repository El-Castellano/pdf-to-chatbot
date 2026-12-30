# PDF Chatbot Web UI — QA Report

**Date:** December 30, 2026
**Result:** ✅ **12/12 tests passed** — all green against live Ollama (qwen3.5:2b)

Run the suite anytime with:

```powershell
.venv\Scripts\python.exe test_webui.py 48092
```

## Test Results

| # | Test | Result | Detail |
|---|------|--------|--------|
| 1 | `GET /` (UI served) | ✅ PASS | 37 KB HTML |
| 2 | `GET /api/health` | ✅ PASS | 148 chunks, Persian music-theory doc |
| 3 | `GET /api/config` | ✅ PASS | model=qwen3.5:2b |
| 4 | `GET /api/languages` | ✅ PASS | en, fa |
| 5 | `GET /api/models` | ✅ PASS | 6 Ollama models |
| 6 | `GET /api/documents` | ✅ PASS | upload list endpoint |
| 7 | 404 handling | ✅ PASS | clean JSON 404 |
| 8 | `POST /api/chat` (English RAG) | ✅ PASS | 806-char answer, cites pages 3 & 79 |
| 9 | `POST /api/chat` (memory recall) | ✅ PASS | recalled the previous question |
| 10 | `POST /api/chat/reset` | ✅ PASS | conversation cleared |
| 11 | `POST /api/chat/stream` (SSE) | ✅ PASS | **170 tokens over 11s, first token in 0.42s** — true incremental streaming |
| 12 | `POST /api/chat/stream` (Persian) | ✅ PASS | 769 chars of fluent Persian, first-person "book" voice |

## Issues Found & Fixed During QA

### 1. Runaway generation blocked the whole Ollama server
**Symptom:** every chat request hung for minutes, even 50-character prompts.
**Root cause (from `server.log`):** a Qwen3 thinking-loop generated 25,000+ tokens
indefinitely, occupying Ollama's single inference slot. `ollama stop` could not
kill it; only restarting the server worked.
**Fix:** `OllamaChatModel` now always sends `num_predict` (default 2048,
configurable via `LLM_MAX_TOKENS`), so a runaway generation is capped instead
of blocking the server forever.

### 2. Empty answers from reasoning models
**Symptom:** chat returned 200 OK but with empty content.
**Root cause:** `qwen3.5:2b` is a reasoning model — it spent its entire token
budget on hidden "thinking" and never reached the answer (19s and 302 tokens
for a one-word reply; with big RAG contexts the answer was fully starved).
**Fix:** send Ollama's `think` flag (default `false`, configurable via
`LLM_THINK`). One-word reply went from **19.0s / 302 tokens → 0.8s / 3 tokens**.

### 3. Old UI was broken (rewritten from scratch)
The previous embedded UI referenced DOM elements that didn't exist
(`#language`, `#chat`, `#status`, `#voiceBtn`), had an SSE parser that broke
on chunk boundaries, missing highlight.js CSS, and malformed HTML. The entire
web UI was rewritten (see below).

## What the Rewrite Includes

**Backend — `src/pdf_chatbot/web/app.py`**
- Typed SSE events: `token` / `sources` / `error` / `done` + `[DONE]`
- All blocking work (retrieval, inference) runs in a thread pool — the event
  loop never blocks, streaming stays smooth
- Real conversation memory (bounded 40-message window) passed as chat history
- Per-request `model` override + `temperature` (cached Ollama model instances)
- `GET /api/models` — live list of Ollama models for the settings modal
- PDF upload (`POST /api/documents`) with background
  transcribe → index → activate pipeline and per-document status
- Clean error responses (502 with model error detail, 400 when no index)

**Frontend — `src/pdf_chatbot/web/static/index.html`**
- Dark mode (persisted), responsive sidebar with mobile overlay
- Conversations sidebar: create, switch, delete (client-side titles)
- Streaming answers with blinking caret, **Stop button** (AbortController)
- Markdown rendering (marked + DOMPurify) with syntax-highlighted code blocks
- Copy buttons on assistant messages, page-citation chips
- Full RTL support for Persian (Vazirmatn font, logical properties)
- Language selector (EN/FA) with translated UI strings
- Voice input (Web Speech API) + spoken answers (speechSynthesis), both toggleable
- Settings modal: model dropdown (live from `/api/models`), temperature slider,
  TTS/STT toggles — persisted to localStorage
- Health indicator in sidebar (auto-refreshes every 30s)
- Document upload with live status (queued/transcribing/indexing/ready/error)

**Model layer — `src/pdf_chatbot/models/ollama.py`, `config.py`, `factory.py`**
- `num_predict` cap (`LLM_MAX_TOKENS`, default 2048)
- `think` flag (`LLM_THINK`, default false) for reasoning models
- Both wired through `ChatModelConfig` → factory → web model-override cache

## Known Limitations

- Voice input/output uses the **browser's** Web Speech APIs (the server-side
  whisper/pyttsx3 stack is used by the TUI, not the browser UI).
- Conversation history is in-memory only — restarting the server clears it.
- With `RAG_MAX_CONTEXT_CHUNKS=40` the prompt can reach ~36K chars; on
  CPU/GPU-split setups this slows prompt processing. Consider lowering it
  (e.g. 15–20) if answers feel slow.
