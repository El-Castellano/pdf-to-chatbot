"""PDF -> Chatbot pipeline.

Hear your question (voice via local STT, or typed), retrieve ALL relevant
excerpts from the RAG index (not just top-k), answer with the chat model
citing pages, and speak the answer back via local TTS.

Features conversational memory and general conversation capability —
the chatbot can answer from the document context or from general knowledge,
and remembers what was discussed earlier.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Iterator, Optional

from ..config import AppConfig, RAGConfig
from ..models.base import Embedder, ChatModel
from ..models.factory import create_embedder, create_chat_model
from .. import rag as rag_mod
from ..stt import STT, create_stt
from ..tts import TTS, create_tts


# --------------------------------------------------------------------------- #
# Conversational system prompts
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
# Answer using ALL retrieved context + conversation memory
# --------------------------------------------------------------------------- #

def answer_question(
    question: str,
    chunks: list,
    embeddings,
    embedder: Embedder,
    chat_model: ChatModel,
    rag: RAGConfig,
    language: str = "en",
    history: list[dict] | None = None,
) -> str:
    hits = rag_mod.retrieve_all(question, chunks, embeddings, embedder, rag)

    context_parts = []
    sources = []
    for idx, score in hits:
        ch = chunks[idx]
        context_parts.append(f"[Page {ch['page']}] {ch['text']}")
        sources.append(f"page {ch['page']}")

    context = "\n\n".join(context_parts)

    # Format conversation history for the prompt
    history_text = ""
    if history:
        history_lines = []
        for h in history:
            role = h.get("role", "user")
            content = h.get("content", "")
            history_lines.append(f"{role.capitalize()}: {content}")
        history_text = "\n".join(history_lines[-6:])  # last 6 exchanges

    system_prompt = SYSTEM_PROMPTS.get(language, SYSTEM_PROMPTS["en"])
    user_prompt = USER_PROMPTS.get(language, USER_PROMPTS["en"]).format(
        context=context or "(none)",
        history=history_text or "(none yet)",
        question=question,
    )

    print(f"\nRetrieved {len(hits)} excerpt(s) from: {', '.join(sources)}\n")

    messages = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_prompt})

    return chat_model.chat(messages, temperature=0.3)


def stream_answer(
    question: str,
    chunks: list,
    embeddings,
    embedder: Embedder,
    chat_model: ChatModel,
    rag: RAGConfig,
    language: str = "en",
    history: list[dict] | None = None,
) -> Iterator[str]:
    """Stream answer tokens as they arrive from the chat model.

    Yields text chunks as the model generates them.
    """
    hits = rag_mod.retrieve_all(question, chunks, embeddings, embedder, rag)

    context_parts = []
    sources = []
    for idx, score in hits:
        ch = chunks[idx]
        context_parts.append(f"[Page {ch['page']}] {ch['text']}")
        sources.append(f"page {ch['page']}")

    context = "\n\n".join(context_parts)

    history_text = ""
    if history:
        history_lines = []
        for h in history:
            role = h.get("role", "user")
            content = h.get("content", "")
            history_lines.append(f"{role.capitalize()}: {content}")
        history_text = "\n".join(history_lines[-6:])

    system_prompt = SYSTEM_PROMPTS.get(language, SYSTEM_PROMPTS["en"])
    user_prompt = USER_PROMPTS.get(language, USER_PROMPTS["en"]).format(
        context=context or "(none)",
        history=history_text or "(none yet)",
        question=question,
    )

    print(f"\nRetrieved {len(hits)} excerpt(s) from: {', '.join(sources)}\n")

    messages = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_prompt})

    yield from chat_model.chat_stream(messages, temperature=0.3)


# --------------------------------------------------------------------------- #
# Voice input via local STT
# --------------------------------------------------------------------------- #

def _listen_voice(stt: STT) -> Optional[str]:
    """Record audio from the microphone and transcribe with the local STT."""
    try:
        import sounddevice as sd  # type: ignore
        import scipy.io.wavfile as wav  # type: ignore
    except ImportError as exc:  # noqa: BLE001
        print(f"[Voice input requires sounddevice and scipy: {exc}]")
        return None

    sample_rate = 16000
    duration = 20  # seconds max

    print("\n[Listening... speak your question]")
    try:
        recording = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
        )
        sd.wait()
    except Exception as exc:  # noqa: BLE001
        print(f"[Microphone error: {exc}]")
        return None

    # Save to a temporary WAV file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        wav.write(str(tmp_path), sample_rate, recording)
        print("[Transcribing...]")
        text = stt.transcribe(tmp_path)
        print(f"You said: {text}")
        return text
    finally:
        tmp_path.unlink(missing_ok=True)


def _get_question(stt: Optional[STT]) -> Optional[str]:
    """Get a question from voice (local STT) or typed input."""
    if stt is not None and STT.is_available:
        # STT class available — try voice first
        q = _listen_voice(stt)
        if q:
            return q
    # Fallback: type it.
    try:
        q = input("\nType your question (or 'exit'): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    return q or None


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #

def run_chatbot(
    config: Optional[AppConfig] = None,
    embedder: Optional[Embedder] = None,
    chat_model: Optional[ChatModel] = None,
    stt: Optional[STT] = None,
    tts: Optional[TTS] = None,
) -> None:
    """Run the interactive chatbot loop with conversational memory.

    Args:
        config: AppConfig. Built from env if omitted.
        embedder: Pre-built embedder. Created from config if omitted.
        chat_model: Pre-built chat model. Created from config if omitted.
        stt: Pre-built STT instance. Created from config if omitted.
        tts: Pre-built TTS instance. Created from config if omitted.
    """
    if config is None:
        config = AppConfig.from_env()

    if embedder is None:
        embedder = create_embedder(config=config.embedder)
    if chat_model is None:
        chat_model = create_chat_model(config=config.chat)
    if stt is None:
        stt = create_stt(
            provider=config.voice.stt_provider,
            model_size=config.voice.stt_model,
            language=config.voice.stt_language,
        )
    if tts is None:
        tts = create_tts(
            provider=config.voice.tts_provider,
            rate=config.voice.rate,
        )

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

    language = config.language.code

    print("=" * 60)
    print("  PDF -> Chatbot  (local models via Ollama + Whisper/TinyASR)")
    print("=" * 60)
    stt_name = stt.__class__.__name__
    tts_name = tts.__class__.__name__
    print(f"STT: {stt_name}   TTS: {tts_name}")
    print("Mode: Conversational with memory — ask anything, about the book or not.")
    print("Say 'exit', 'quit', or 'stop' to end.\n")

    tts.speak("Ready. Ask me anything about the document or anything else.")

    # Conversation history: list of {role, content} dicts
    conversation_history: list[dict] = []

    while True:
        # --- Get question -------------------------------------------------
        if stt is not None and STT.is_available:
            print(
                "[bold cyan][V][/bold cyan] Voice   "
                "[bold cyan][T][/bold cyan] Type   "
                "[bold cyan][Q][/bold cyan] Quit"
            )
            choice = input("\nChoose (V/T/Q) [V]: ").strip().lower() or "v"
        else:
            choice = "t"

        if choice in {"q", "quit", "exit"}:
            if tts is not None:
                tts.speak("Goodbye!")
            print("[dim]Goodbye![/dim]")
            break

        if choice == "v" and stt is not None:
            question = _listen_voice(stt)
            if not question:
                continue
        else:
            try:
                question = input("\n[You] ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[dim]Goodbye![/dim]")
                break
            if not question:
                continue

        if question.lower() in {"exit", "quit", "stop", "bye", "goodbye"}:
            if tts is not None:
                tts.speak("Goodbye!")
            print("[dim]Goodbye![/dim]")
            break

        # --- Show question ------------------------------------------------
        print(f"\n[You] {question}")

        # --- Generate answer (streaming) -----------------------------------
        try:
            full_answer = ""
            print(f"\n[Chatbot] ", end="", flush=True)
            for chunk in stream_answer(
                question,
                chunks,
                embeddings,
                embedder,
                chat_model,
                config.rag,
                language=language,
                history=conversation_history,
            ):
                full_answer += chunk
                print(chunk, end="", flush=True)
            print()  # newline after streaming

        except Exception as exc:  # noqa: BLE001
            print(f"\n[Error answering: {exc}]")
            if tts is not None:
                tts.speak("Sorry, I ran into an error answering that.")
            continue

        # --- Store in history ---------------------------------------------
        conversation_history.append({"role": "user", "content": question})
        conversation_history.append({"role": "assistant", "content": full_answer})

        # Keep history bounded to last 20 exchanges
        if len(conversation_history) > 40:
            conversation_history = conversation_history[-40:]

        # --- Speak answer -------------------------------------------------
        if tts is not None:
            tts.speak(full_answer)


__all__ = ["run_chatbot", "answer_question", "stream_answer"]
