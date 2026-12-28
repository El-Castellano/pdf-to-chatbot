"""PDF -> Chatbot pipeline.

Hear your question (voice or typed), retrieve ALL relevant excerpts from the
RAG index (not just top-k), answer with the chat model citing pages, and speak
the answer back via TTS.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import pyttsx3

from ..config import AppConfig, PathConfig, RAGConfig, VoiceConfig
from ..models.base import Embedder, ChatModel
from ..models.factory import create_embedder, create_chat_model
from .. import rag as rag_mod


# --------------------------------------------------------------------------- #
# Voice output (TTS) — always on via pyttsx3
# --------------------------------------------------------------------------- #

_tts = None


def _get_tts() -> pyttsx3.Engine:
    global _tts
    if _tts is None:
        _tts = pyttsx3.init()
        _tts.setProperty("rate", 170)
    return _tts


def speak(text: str, rate: int = 170) -> None:
    """Speak text aloud (offline TTS) and print it."""
    print(f"\nCHATBOT: {text}")
    try:
        engine = _get_tts()
        engine.setProperty("rate", rate)
        engine.say(text)
        engine.runAndWait()
    except Exception as exc:  # noqa: BLE001
        print(f"[TTS error: {exc}]")


# --------------------------------------------------------------------------- #
# Voice input (STT) — optional; falls back to typing
# --------------------------------------------------------------------------- #

def _listen_voice() -> Optional[str]:
    try:
        import speech_recognition as sr  # type: ignore
    except ImportError:
        return None

    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            print("\n[Listening... speak your question]")
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=20)
        print("[Transcribing...]")
        text = recognizer.recognize_google(audio)
        print(f"You said: {text}")
        return text
    except Exception as exc:  # noqa: BLE001
        print(f"[Voice input unavailable: {exc}]")
        return None


def _get_question() -> Optional[str]:
    q = _listen_voice()
    if q:
        return q
    try:
        q = input("\nType your question (or 'exit'): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    return q or None


# --------------------------------------------------------------------------- #
# Answer using ALL retrieved context
# --------------------------------------------------------------------------- #

def answer_question(
    question: str,
    chunks: list,
    embeddings,
    embedder: Embedder,
    chat_model: ChatModel,
    rag: RAGConfig,
) -> str:
    hits = rag_mod.retrieve_all(question, chunks, embeddings, embedder, rag)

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

Question: {question}

Answer using the context above, with page citations."""

    print(f"\nRetrieved {len(hits)} excerpt(s) from: {', '.join(sources)}\n")
    return chat_model.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
    )


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #

def run_chatbot(
    config: Optional[AppConfig] = None,
    embedder: Optional[Embedder] = None,
    chat_model: Optional[ChatModel] = None,
) -> None:
    """Run the interactive chatbot loop.

    Args:
        config: AppConfig. Built from env if omitted.
        embedder: Pre-built embedder. Created from config if omitted.
        chat_model: Pre-built chat model. Created from config if omitted.
    """
    if config is None:
        config = AppConfig.from_env()

    if embedder is None:
        embedder = create_embedder(config=config.embedder)
    if chat_model is None:
        chat_model = create_chat_model(config=config.chat)

    md_path = Path(config.paths.md_path)
    index_dir = Path(config.paths.index_dir)

    # Build/load index
    chunks, embeddings = None, None
    if (index_dir / "chunks.json").exists() and (
        index_dir / "embeddings.npy"
    ).exists():
        chunks, embeddings = rag_mod.load_index(index_dir, embedder)
    else:
        print("No RAG index found. Building it now (one-time)...\n")
        if not md_path.exists():
            print(
                f"ERROR: {md_path} not found. Transcribe the PDF first "
                f"(see `pdf-chatbot transcribe`).",
                file=sys.stderr,
            )
            sys.exit(1)
        rag_mod.build_index(md_path, index_dir, embedder, config.rag)
        chunks, embeddings = rag_mod.load_index(index_dir, embedder)

    print("=" * 60)
    print("  PDF -> Chatbot  (LFM3-Omni + RAG, local Ollama)")
    print("=" * 60)
    print("Ask your question aloud, or type it.")
    print("Say 'exit', 'quit', or 'stop' to end.\n")

    speak("Ready. Ask me anything about the document.", rate=config.voice.rate)

    while True:
        q = _get_question()
        if q is None:
            print("\n[No input — exiting.]")
            break
        if q.strip().lower() in {"exit", "quit", "stop", "bye", "goodbye"}:
            speak("Goodbye!", rate=config.voice.rate)
            break

        try:
            ans = answer_question(q, chunks, embeddings, embedder, chat_model, config.rag)
        except Exception as exc:  # noqa: BLE001
            print(f"\n[Error answering: {exc}]")
            speak("Sorry, I ran into an error answering that.", rate=config.voice.rate)
            continue

        speak(ans, rate=config.voice.rate)


__all__ = ["run_chatbot", "answer_question", "speak"]
