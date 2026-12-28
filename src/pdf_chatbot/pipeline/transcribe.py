"""PDF -> Markdown transcription via a vision-capable chat model.

Renders each PDF page to an image, sends it to the chat model with a
transcription prompt, and writes the Markdown output with page markers.
Resumable: already-transcribed pages are skipped on re-run.
"""

from __future__ import annotations

import base64
import sys
import time
from pathlib import Path
from typing import Optional

import pymupdf  # PyMuPDF

from ..config import PathConfig
from ..models.base import ChatModel

SYSTEM_PROMPT = """You are an expert document transcription assistant.

Your job is to convert an image of a single PDF page into clean, faithful
Markdown. Follow these rules strictly:

- Transcribe ALL visible text on the page. Do not skip paragraphs, headings,
  footnotes, captions, page numbers, or small print.
- Preserve the document structure using Markdown:
  * Use # / ## / ### for headings (largest heading on the page = #).
  * Use - or * for bulleted lists and 1. 2. 3. for numbered lists.
  * Use > for blockquotes / callout boxes.
  * Represent tables as Markdown tables (| col | col |). If a table is too
    complex to render faithfully, transcribe it row-by-row as plain text
    and note that it was a table.
  * Use **bold** and *italic* where the source clearly uses them.
- Preserve the reading order (top to bottom, left to right, columns if present).
- Do NOT add commentary, summaries, introductions, or explanations.
- Do NOT invent content that is not visible on the page.
- Output ONLY the Markdown transcription for this page, nothing else.
- If the page is blank or illegible, output exactly: [BLANK OR ILLEGIBLE PAGE]
"""

USER_PROMPT = (
    "Transcribe this PDF page into Markdown. Output only the Markdown, "
    "no preamble, no explanation."
)


def render_page_to_png(doc: pymupdf.Document, page_index: int, dpi: int) -> bytes:
    """Render a single PDF page to PNG bytes at the given DPI."""
    page = doc[page_index]
    zoom = dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    return pix.tobytes("png")


def call_vision_chat(chat_model: ChatModel, image_bytes: bytes) -> str:
    """Send one page image to the chat model and return the Markdown text."""
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    # Most chat models accept images via the user message `images` field as
    # base64. Subclass ChatModel if your API needs a different format.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT, "images": [b64]},
    ]
    return chat_model.chat(messages, temperature=0.2).strip()


def transcribe_page(
    doc: pymupdf.Document,
    page_index: int,
    chat_model: ChatModel,
    dpi: int,
    max_retries: int = 3,
) -> str:
    """Render + transcribe a single page, with retries."""
    image_bytes = render_page_to_png(doc, page_index, dpi)
    last_error: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            return call_vision_chat(chat_model, image_bytes)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            wait = 4 * (2 ** (attempt - 1))
            print(
                f"    [page {page_index + 1}] attempt {attempt} failed: {exc} "
                f"(retrying in {wait}s)",
                flush=True,
            )
            time.sleep(wait)
    raise RuntimeError(
        f"page {page_index + 1} failed after {max_retries} attempts: {last_error}"
    ) from last_error


def already_done(md_path: Path) -> int:
    """Count how many page markers already exist in the output file."""
    if not md_path.exists():
        return 0
    return md_path.read_text(encoding="utf-8").count("<!-- PAGE ")


def run(
    pdf_path: Path,
    md_path: Path,
    chat_model: ChatModel,
    dpi: int = 150,
) -> None:
    """Transcribe every page of ``pdf_path`` into ``md_path``."""
    if not pdf_path.exists():
        print(f"ERROR: PDF not found: {pdf_path}", file=sys.stderr)
        sys.exit(1)

    doc = pymupdf.open(pdf_path)
    total = doc.page_count
    print(f"PDF: {pdf_path}  ({total} pages)")
    print(f"Model: {chat_model.__class__.__name__}  DPI: {dpi}")
    print(f"Output: {md_path}")
    print()

    done = already_done(md_path)
    if done:
        print(f"Resume: {done} page(s) already transcribed, skipping.")
    if done >= total:
        print("All pages already transcribed. Exiting.")
        return

    mode = "a" if done else "w"
    with open(md_path, mode, encoding="utf-8") as out:
        if not done:
            out.write(f"# {pdf_path.stem}\n\n")
            out.write(
                f"_Transcribed from `{pdf_path.name}` using "
                f"{chat_model.__class__.__name__}._\n\n"
            )
            out.write("---\n\n")

        for i in range(done, total):
            page_num = i + 1
            print(f"[page {page_num}/{total}] rendering + transcribing...", flush=True)
            t0 = time.time()
            try:
                markdown = transcribe_page(doc, i, chat_model, dpi)
            except Exception as exc:  # noqa: BLE001
                print(f"  !! GIVING UP on page {page_num}: {exc}", flush=True)
                out.write(
                    f"\n<!-- PAGE {page_num} -->\n"
                    f"\n[ERROR: transcription failed — {exc}]\n"
                    f"\n<!-- END PAGE {page_num} -->\n\n"
                )
                out.flush()
                continue

            elapsed = time.time() - t0
            out.write(f"\n<!-- PAGE {page_num} -->\n\n")
            out.write(markdown)
            out.write(f"\n\n<!-- END PAGE {page_num} -->\n\n")
            out.flush()
            print(f"  done in {elapsed:.1f}s", flush=True)

    print()
    print(f"Complete: {md_path} ({total} pages)")


__all__ = ["run", "transcribe_page"]
