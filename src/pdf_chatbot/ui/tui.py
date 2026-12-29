"""Text User Interface (TUI) for pdf-chatbot.

A Rich-based terminal interface that shows:

* Your question being transcribed (typed or voice) in real time
* The chatbot's answer with page citations
* Optional voice input (STT) and output (TTS) — toggleable

Usage::

    from pdf_chatbot.ui.tui import ChatTUI
    tui = ChatTUI(stt=..., tts=..., chat_model=..., embedder=..., chunks=..., embeddings=...)
    tui.run()
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Optional

from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from ..config import AppConfig
from ..models.base import ChatModel, Embedder
from ..stt import STT
from ..tts import TTS
from .. import rag as rag_mod


class ChatTUI:
    """Interactive terminal chat with Rich panels.

    Args:
        stt: Speech-to-text instance (None = typing only).
        tts: Text-to-speech instance (None = text only).
        chat_model: Chat model for generating answers.
        embedder: Embedder for RAG retrieval.
        chunks: Indexed document chunks.
        embeddings: Chunk embedding vectors.
        rag: RAG configuration.
        voice_enabled: Whether to use voice input/output.
    """

    def __init__(
        self,
        stt: Optional[STT],
        tts: Optional[TTS],
        chat_model: ChatModel,
        embedder: Embedder,
        chunks: list,
        embeddings,
        rag,
        voice_enabled: bool = False,
    ):
        self.stt = stt
        self.tts = tts
        self.chat_model = chat_model
        self.embedder = embedder
        self.chunks = chunks
        self.embeddings = embeddings
        self.rag = rag
        self.voice_enabled = voice_enabled and stt is not None

        self.console = Console()
        self._history: list[tuple[str, str]] = []  # (role, text)

    # ------------------------------------------------------------------ #
    # Display helpers
    # ------------------------------------------------------------------ #

    def _header(self) -> Panel:
        mode = "VOICE + TYPING" if self.voice_enabled else "TYPING ONLY"
        tts_status = "ON" if self.tts is not None else "OFF"
        title = Text("PDF Chatbot", style="bold magenta")
        subtitle = Text(
            f"Mode: {mode}  |  TTS: {tts_status}  |  Type 'exit' to quit",
            style="dim",
        )
        return Panel(
            Text.assemble(title, "\n", subtitle),
            border_style="magenta",
            padding=(0, 1),
        )

    def _user_panel(self, text: str) -> Panel:
        return Panel(
            Markdown(text),
            title="You",
            title_align="left",
            border_style="blue",
            padding=(1, 2),
        )

    def _answer_panel(self, text: str, sources: str) -> Panel:
        content = Group(
            Markdown(text),
            Text(f"\nSources: {sources}", style="dim cyan"),
        )
        return Panel(
            content,
            title="Chatbot",
            title_align="left",
            border_style="green",
            padding=(1, 2),
        )

    def _status_panel(self, message: str) -> Panel:
        content = Text(f"> {message}")
        return Panel(
            content,
            border_style="yellow",
            padding=(0, 1),
        )

    # ------------------------------------------------------------------ #
    # Voice input
    # ------------------------------------------------------------------ #

    def _listen(self) -> Optional[str]:
        if not self.voice_enabled or self.stt is None:
            return None

        try:
            import sounddevice as sd  # type: ignore
            import scipy.io.wavfile as wav  # type: ignore
        except ImportError:
            self.console.print(
                "[yellow]Voice input requires sounddevice and scipy.[/yellow] "
                "[dim]pip install -r requirements-voice.txt[/dim]"
            )
            return None

        sample_rate = 16000
        duration = 20

        self.console.print(self._status_panel("Listening... speak your question"))
        try:
            recording = sd.rec(
                int(duration * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype="int16",
            )
            sd.wait()
        except Exception as exc:  # noqa: BLE001
            self.console.print(f"[red]Microphone error: {exc}[/red]")
            return None

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            wav.write(str(tmp_path), sample_rate, recording)
            self.console.print(self._status_panel("Transcribing..."))
            text = self.stt.transcribe(tmp_path)
            self.console.print(f"[dim]You said:[/dim] {text}")
            return text
        finally:
            tmp_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------ #
    # Answer generation
    # ------------------------------------------------------------------ #

    def _answer(self, question: str) -> str:
        self.console.print(self._status_panel("Thinking..."))
        hits = rag_mod.retrieve_all(question, self.chunks, self.embeddings, self.embedder, self.rag)

        context_parts = []
        sources = []
        for idx, score in hits:
            ch = self.chunks[idx]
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

        self.console.print(
            Panel(
                Text(f"Retrieved {len(hits)} excerpt(s) from: {', '.join(sources)}", style="dim"),
                border_style="dim",
                padding=(0, 1),
            )
        )
        return self.chat_model.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
        )

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #

    def run(self) -> None:
        self.console.print(self._header())
        self.console.print()

        if self.tts is not None:
            self.tts.speak("Ready. Ask me anything about the document.")

        while True:
            # --- Get question -------------------------------------------------
            if self.voice_enabled and self.stt is not None:
                self.console.print(
                    "[bold cyan][V][/bold cyan] Voice   "
                    "[bold cyan][T][/bold cyan] Type   "
                    "[bold cyan][Q][/bold cyan] Quit"
                )
                choice = (
                    input("\nChoose (V/T/Q) [V]: ").strip().lower() or "v"
                )
            else:
                choice = "t"

            if choice in {"q", "quit", "exit"}:
                if self.tts is not None:
                    self.tts.speak("Goodbye!")
                self.console.print("[dim]Goodbye![/dim]")
                break

            if choice == "v" and self.voice_enabled:
                question = self._listen()
                if not question:
                    continue
            else:
                try:
                    question = input("\n[You] ").strip()
                except (EOFError, KeyboardInterrupt):
                    self.console.print("\n[dim]Goodbye![/dim]")
                    break
                if not question:
                    continue

            if question.lower() in {"exit", "quit", "stop", "bye", "goodbye"}:
                if self.tts is not None:
                    self.tts.speak("Goodbye!")
                self.console.print("[dim]Goodbye![/dim]")
                break

            # --- Show question ------------------------------------------------
            self.console.print(self._user_panel(question))

            # --- Generate answer ----------------------------------------------
            try:
                answer = self._answer(question)
            except Exception as exc:  # noqa: BLE001
                self.console.print(f"[red]Error answering: {exc}[/red]")
                if self.tts is not None:
                    self.tts.speak("Sorry, I ran into an error answering that.")
                continue

            # --- Show answer --------------------------------------------------
            hits = rag_mod.retrieve_all(question, self.chunks, self.embeddings, self.embedder, self.rag)
            sources = ", ".join(f"page {self.chunks[i]['page']}" for i, _ in hits)
            self.console.print(self._answer_panel(answer, sources))

            # --- Speak answer -------------------------------------------------
            if self.tts is not None:
                self.tts.speak(answer)

            self.console.print()

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        stt: Optional[STT] = None,
        tts: Optional[TTS] = None,
        embedder: Optional[Embedder] = None,
        chat_model: Optional[ChatModel] = None,
        voice_enabled: bool = False,
        tts_enabled: bool = True,
    ) -> "ChatTUI":
        """Build a ChatTUI from AppConfig, loading/building the RAG index."""
        from ..models.factory import create_embedder, create_chat_model
        from ..stt import create_stt
        from ..tts import create_tts

        if embedder is None:
            embedder = create_embedder(config=config.embedder)
        if chat_model is None:
            chat_model = create_chat_model(config=config.chat)
        if stt is None and voice_enabled:
            stt = create_stt(
                provider=config.voice.stt_provider,
                model_size=config.voice.stt_model,
                language=config.voice.stt_language,
            )
        if tts is None and tts_enabled and config.voice.tts_provider != "none":
            tts = create_tts(
                provider=config.voice.tts_provider,
                rate=config.voice.rate,
            )

        md_path = Path(config.paths.md_path)
        index_dir = Path(config.paths.index_dir)

        if (index_dir / "chunks.json").exists() and (
            index_dir / "embeddings.npy"
        ).exists():
            chunks, embeddings = rag_mod.load_index(index_dir, embedder)
        else:
            console = Console()
            console.print("[yellow]No RAG index found. Building it now...[/yellow]")
            if not md_path.exists():
                console.print(
                    f"[red]ERROR: {md_path} not found. Transcribe the PDF first.[/red]"
                )
                sys.exit(1)
            rag_mod.build_index(md_path, index_dir, embedder, config.rag)
            chunks, embeddings = rag_mod.load_index(index_dir, embedder)

        return cls(
            stt=stt,
            tts=tts,
            chat_model=chat_model,
            embedder=embedder,
            chunks=chunks,
            embeddings=embeddings,
            rag=config.rag,
            voice_enabled=voice_enabled,
        )


__all__ = ["ChatTUI"]
