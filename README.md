# pdf-chatbot

A modular **PDF → Markdown → RAG → chatbot** pipeline running entirely on local
models via Ollama. The default/recommended stack is **LFM3-Omni** (chat) +
**nomic-embed-text** (embeddings), but both models are fully pluggable — you can
swap in any API (OpenAI, Anthropic, Azure, a private endpoint, etc.) by
subclassing the base classes or using the generic HTTP clients.

## Features

* **PDF → Markdown**: render each page as an image, transcribe with a vision-capable
  chat model (LFM3-Omni by default), output Markdown with per-page markers.
* **RAG with "all excerpts" retrieval**: instead of returning just the top-k
  chunks, the retriever returns **every chunk above a similarity threshold** so
  the chatbot can combine evidence across multiple pages.
* **Chatbot with voice**: speak your question (or type it), get a cited answer,
  and hear it spoken back via offline TTS (pyttsx3).
* **Modular models**: `Embedder` and `ChatModel` are abstract base classes.
  Bring your own API by subclassing them or using `HTTPEmbedder` /
  `HTTPChatModel`.
* **Config-driven**: everything is configurable via environment variables or a
  `.env` file.

## Project layout

```
pdf-chatbot-product/
├── .env.example          # copy to .env and edit
├── .gitignore
├── pyproject.toml
├── README.md
├── src/pdf_chatbot/      # package source
│   ├── config.py         # env-driven configuration (dataclasses)
│   ├── models/
│   │   ├── base.py       # abstract Embedder / ChatModel
│   │   ├── ollama.py     # OllamaEmbedder, OllamaChatModel (default)
│   │   └── custom.py     # HTTPEmbedder, HTTPChatModel (bring your own API)
│   ├── rag/              # index build/load + all-excerpts retrieval
│   ├── pipeline/
│   │   ├── transcribe.py # PDF -> Markdown
│   │   └── chatbot.py    # interactive voice/typed chatbot
│   ├── cli.py            # CLI entry point
│   └── __main__.py       # python -m pdf_chatbot
├── data/                 # put your PDF here (gitignored)
└── tests/
```

## Quick start

### 1. Create & activate the virtual environment

```bash
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

### 2. Install the package (editable)

```bash
pip install -e .
```

Optional: install voice-input dependencies (speech-to-text via microphone):

```bash
pip install -e ".[voice]"
```

### 3. Configure

Copy `.env.example` to `.env` and adjust if needed. The defaults already point
at a local Ollama server running `nomic-embed-text:latest` and `lfm3-omni:latest`.

```bash
cp .env.example .env
# edit .env if your Ollama URL/models differ
```

### 4. Make sure Ollama is running with the models

```bash
ollama pull nomic-embed-text:latest
ollama pull lfm3-omni:latest
ollama serve   # if not already running
```

### 5. Transcribe your PDF

Place your PDF in `data/` (or point `PDF_PATH` in `.env` at it), then:

```bash
# via CLI
pdf-chatbot transcribe data/Book - Chapter 8.pdf --md data/Book - Chapter 8.md

# or
python -m pdf_chatbot transcribe ...
```

This produces a Markdown file with `<!-- PAGE N -->` markers around each page.

### 6. Build the RAG index

```bash
pdf-chatbot build-index
```

### 7. Chat

```bash
pdf-chatbot chat
```

Speak your question into the microphone, or type it at the prompt. The chatbot
retrieves **all** relevant excerpts, answers with page citations, and speaks the
answer back.

Say `exit`, `quit`, or `stop` to end.

## Using your own API (modular models)

The embedder and chat model are abstract base classes. To plug in a different
provider, create `pdf_chatbot/models/custom.py`-style clients (already provided)
or subclass `Embedder` / `ChatModel`:

```python
from pdf_chatbot.models.base import Embedder, ChatModel

class MyEmbedder(Embedder):
    def embed(self, texts):
        # call your API; return list of vectors
        ...

class MyChat(ChatModel):
    def chat(self, messages, temperature=0.3):
        # call your API; return text
        ...

# Wire them in directly (bypassing config):
from pdf_chatbot.pipeline.chatbot import run_chatbot
run_chatbot(embedder=MyEmbedder(...), chat_model=MyChat(...))
```

Or set `EMBEDDER_PROVIDER=custom` / `LLM_PROVIDER=custom` in `.env` and provide
the corresponding `*_API_ENDPOINT` and `*_API_KEY` — the generic
`HTTPEmbedder` / `HTTPChatModel` handle OpenAI-compatible endpoints out of the
box.

## CLI reference

```
pdf-chatbot config              # print resolved configuration
pdf-chatbot transcribe [PDF]    # transcribe PDF to Markdown
pdf-chatbot build-index         # build the RAG index
pdf-chatbot chat                # start the interactive chatbot
```

## License

MIT — build something great with it.
