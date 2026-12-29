"""PDF -> Markdown transcription.

Supports two modes:

* **Vision** (default, any language): render each page to an image and send it
  to a vision-capable chat model (e.g. LFM3-Omni, Qwen-VL) with a transcription
  prompt.
* **Khatkhan OCR** (Farsi/Persian): render each page to an image and run it
  through khatkhan (https://github.com/RezaRoustaei/khatkhan), a small offline
  OCR engine for printed Persian. Optionally refine the OCR output with an LLM
  to fix spacing, ZWNJ (half-space), and recognition errors.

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
from ..ocr.khatkhan import KhatkhanOCR

# --------------------------------------------------------------------------- #
# English prompts (default)
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT_EN = """You are an expert document transcription assistant.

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

USER_PROMPT_EN = (
    "Transcribe this PDF page into Markdown. Output only the Markdown, "
    "no preamble, no explanation."
)

# --------------------------------------------------------------------------- #
# Farsi/Persian prompts
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT_FA = """شما یک Helpful transcriber هستید. وظیفه شما تبدیل تصویر یک صفحه PDF به Markdown با دقت و وفی به متن اصلی است.

قوانین به صورتStrict:

- همه متن قابلِ مشاهده در صفحه را Transcribe کنید. هیچ پاراگراف، سربرگ، حاشیه‌نوشت، 캡شن، شماره صفحه یا متن کوچک را نپذیرید.
- ساختار سند را با Markdown حفظ کنید:
  * از # / ## / ### برای سربرگ‌ها استفاده کنید (بزرگ‌ترین سربرگ صفحه = #).
  * از - یا * برای لیست‌های marc-ordered و 1. 2. 3. برای لیست‌های numbered استفاده کنید.
  * از > برای blockquote / باکس‌های استنادی استفاده کنید.
  * جداول را به عنوان جدول Markdown بنویسید (| ستون | ستون |). اگر جدول معقد است، سطر به سطر به صورت متن ساده بنویسید و مشخص کنید که جدول بود.
  * از **bold** و *italic* برای متن‌های برجسته در منبع استفاده کنید.
- ترتیب خواندن را از بالا به پایین، از راست به چپ (ستون‌ها اگر وجود داشته باشد) حفظ کنید.
- هیچ توضیحية، خلاصه، مقدمه یا متن اضافه‌ای ننویسید.
- محتوایی که در صفحه قابل مشاهده نیست را ایجاد نکنید.
- فقط Transcribed Markdown صفحه را خارج کنید، هیچ متنی دیگر.
- اگر صفحه خالی یا ناقابل‌خوان است، دقیقاً این متن را خارج کنید: [صفحه خالی یا ناقابل‌خوان]
"""

USER_PROMPT_FA = (
    "این صفحه PDF را به Markdown Transcribe کنید. فقط Markdown را خارج کنید،"
    "without مقدمه یا توضیح."
)

# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def render_page_to_png(doc: pymupdf.Document, page_index: int, dpi: int) -> bytes:
    """Render a single PDF page to PNG bytes at the given DPI."""
    page = doc[page_index]
    zoom = dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    return pix.tobytes("png")


def call_vision_chat(
    chat_model: ChatModel,
    image_bytes: bytes,
    language: str = "en",
) -> str:
    """Send one page image to the chat model and return the Markdown text."""
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    system_prompt = SYSTEM_PROMPT_FA if language == "fa" else SYSTEM_PROMPT_EN
    user_prompt = USER_PROMPT_FA if language == "fa" else USER_PROMPT_EN
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt, "images": [b64]},
    ]
    return chat_model.chat(messages, temperature=0.2).strip()


def transcribe_page_vision(
    doc: pymupdf.Document,
    page_index: int,
    chat_model: ChatModel,
    dpi: int,
    language: str = "en",
    max_retries: int = 3,
) -> str:
    """Render + transcribe a single page via vision LLM, with retries."""
    image_bytes = render_page_to_png(doc, page_index, dpi)
    last_error: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            return call_vision_chat(chat_model, image_bytes, language)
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


def transcribe_page_khatkhan(
    doc: pymupdf.Document,
    page_index: int,
    ocr: KhatkhanOCR,
    dpi: int = 150,
) -> str:
    """Render + OCR a single PDF page with khatkhan (Farsi OCR)."""
    return ocr.transcribe_page(doc, page_index, dpi)


# --------------------------------------------------------------------------- #
# Resume helpers
# --------------------------------------------------------------------------- #

def already_done(md_path: Path) -> int:
    """Count how many page markers already exist in the output file."""
    if not md_path.exists():
        return 0
    return md_path.read_text(encoding="utf-8").count("<!-- PAGE ")


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #

def run(
    pdf_path: Path,
    md_path: Path,
    *,
    language: str = "en",
    chat_model: Optional[ChatModel] = None,
    ocr: Optional[KhatkhanOCR] = None,
    dpi: int = 150,
) -> None:
    """Transcribe every page of ``pdf_path`` into ``md_path``.

    Args:
        pdf_path: Source PDF file.
        md_path: Output Markdown file.
        language: ``"en"`` (vision LLM) or ``"fa"`` (khatkhan OCR for Persian).
        chat_model: Required when ``language="en"``.
        ocr: Required when ``language="fa"``.
        dpi: Render DPI for page images.
    """
    if not pdf_path.exists():
        print(f"ERROR: PDF not found: {pdf_path}", file=sys.stderr)
        sys.exit(1)

    if language == "fa" and ocr is None:
        print(
            "ERROR: khatkhan OCR instance required for Farsi transcription.",
            file=sys.stderr,
        )
        sys.exit(1)
    if language == "en" and chat_model is None:
        print(
            "ERROR: chat model required for English transcription.",
            file=sys.stderr,
        )
        sys.exit(1)

    doc = pymupdf.open(pdf_path)
    total = doc.page_count
    engine = "khatkhan OCR" if language == "fa" else "vision LLM"
    print(f"PDF: {pdf_path}  ({total} pages)")
    print(f"Language: {language}  Engine: {engine}  DPI: {dpi}")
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
            engine_name = (
                "khatkhan OCR (Persian)" if language == "fa" else chat_model.__class__.__name__  # type: ignore[union-attr]
            )
            out.write(
                f"_Transcribed from `{pdf_path.name}` using {engine_name}._\n\n"
            )
            out.write("---\n\n")

        for i in range(done, total):
            page_num = i + 1
            print(f"[page {page_num}/{total}] processing...", flush=True)
            t0 = time.time()
            try:
                if language == "fa":
                    assert ocr is not None
                    markdown = transcribe_page_khatkhan(doc, i, ocr, dpi)
                else:
                    assert chat_model is not None
                    markdown = transcribe_page_vision(
                        doc, i, chat_model, dpi, language
                    )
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


__all__ = ["run", "transcribe_page_vision", "transcribe_page_khatkhan"]
