"""PDF -> Chatbot pipeline.

Hear your question (voice via local STT, or typed), retrieve ALL relevant
excerpts from the RAG index (not just top-k), answer with the chat model
citing pages, and speak the answer back via local TTS.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Optional

from ..config import AppConfig, RAGConfig
from ..models.base import Embedder, ChatModel
from ..models.factory import create_embedder, create_chat_model
from .. import rag as rag_mod
from ..stt import STT, create_stt
from ..tts import TTS, create_tts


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
    """Run the interactive chatbot loop.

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

    print("=" * 60)
    print("  PDF -> Chatbot  (local models via Ollama + Whisper/TinyASR)")
    print("=" * 60)
    stt_name = stt.__class__.__name__
    tts_name = tts.__class__.__name__
    print(f"STT: {stt_name}   TTS: {tts_name}")
    print("Ask your question aloud, or type it.")
    print("Say 'exit', 'quit', or 'stop' to end.\n")

    tts.speak("Ready. Ask me anything about the document.")

    while True:
        q = _get_question(stt)
        if q is None:
            print("\n[No input — exiting.]")
            break
        if q.strip().lower() in {"exit", "quit", "stop", "bye", "goodbye"}:
            tts.speak("Goodbye!")
            break

        try:
            ans = answer_question(q, chunks, embeddings, embedder, chat_model, config.rag)
        except Exception as exc:  # noqa: BLE001
            print(f"\n[Error answering: {exc}]")
            tts.speak("Sorry, I ran into an error answering that.")
            continue

        tts.speak(ans)


__all__ = ["run_chatbot", "answer_question"]
