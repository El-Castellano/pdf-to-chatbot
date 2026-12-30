# Changelog

All notable changes to this project are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/), versioning follows
[SemVer](https://semver.org/).

## [0.2.0] — 2026-12-30

### Added
- **Web UI (full rewrite)** — FastAPI backend + standalone Tailwind frontend:
  - Live token streaming via SSE with typed events (`token` / `sources` /
    `error` / `done`) and a Stop button (AbortController)
  - Dark mode, responsive layout, mobile sidebar overlay
  - Full RTL Persian support (Vazirmatn font, logical CSS properties) with a
    complete EN/FA UI translation
  - Conversation sidebar (create / switch / delete), bounded 40-message memory
  - Markdown rendering (marked + DOMPurify), syntax-highlighted code blocks,
    one-click copy, page-citation chips
  - Settings modal: live Ollama model list (`GET /api/models`), temperature,
    TTS/STT toggles — persisted to localStorage
  - PDF upload (`POST /api/documents`) with background
    transcribe → index → activate pipeline and per-document status
  - Blocking work (retrieval, inference) runs in a thread pool so the event
    loop never stalls during streaming
- `LLM_MAX_TOKENS` (default 2048): hard cap on generated tokens — prevents a
  runaway reasoning loop from blocking Ollama's single inference slot forever
- `LLM_THINK` (default false): Ollama `think` flag for reasoning models —
  Qwen3.5-family models were spending their entire budget on hidden thinking
  and returning empty answers (one-word reply: 19.0s/302 tokens → 0.8s/3)
- `test_webui.py`: 12-check end-to-end QA suite (UI, health, config,
  languages, models, documents, 404s, English RAG, memory recall, reset,
  incremental SSE streaming, Persian streaming) — all passing
- `QA_REPORT.md`: QA findings, root-cause analyses, and fixes

### Fixed
- Missing `python-multipart` dependency (required by the upload endpoint —
  FastAPI raises on a fresh install without it)
- Web UI frontend was not included in built wheels (`package-data` for
  `web/static/*.html`)
- Old web UI referenced non-existent DOM elements and had an SSE parser that
  broke on chunk boundaries (superseded by the rewrite)
- `AbortController` was referenced but never created (every send threw
  `cannot access property 'signal' of null`)
- Duplicate `LLM_MODEL` key in `.env.example`

### Changed
- Package version 0.1.0 → 0.2.0; `requires-python` ≥ 3.10
- `pyproject.toml` dependencies now mirror `requirements.txt` exactly
  (python-dotenv, requests, numpy, pymupdf, rich, fastapi, uvicorn, pydantic,
  python-multipart, faster-whisper, pyttsx3)
- `voice` extra: `sounddevice` + `scipy` (what the code actually imports) —
  replaces unused `speechrecognition` / `pyaudio`
- `dev` extra: pytest + ruff (replaces black)
- Web chat requests accept per-request `model` override and `temperature`

## [0.1.0] — earlier

- Modular PDF → Markdown → RAG → chatbot pipeline (Ollama defaults)
- PDF transcription: vision LLM (English) / khatkhan OCR (Persian)
- RAG index with all-excerpts-above-threshold retrieval
- Rich TUI chatbot with streaming, voice input (faster-whisper / TinyASR)
  and voice output (pyttsx3)
- English + Farsi/Persian support end to end
- First web UI (FastAPI), .env configuration via python-dotenv
