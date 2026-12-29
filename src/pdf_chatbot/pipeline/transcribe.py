"""PDF -> Markdown transcription.

Two modes:

* **Vision** (default): render each page to an image and send it to a
  vision-capable chat model (e.g. LFM3-Omni, Qwen-VL).
* **Khatkhan OCR** (Farsi/Persian): render each page to an image and run it
  through khatkhan (https://github.com/RezaRoustaei/khatkhan), an offline OCR
  engine for printed Persian. Credit: Reza Roustaei, Apache-2.0.

Resumable: already-transcribed pages are skipped on re-run.
"""

from __future__ import annotations

import base64
import sys
import time
from pathlib import Path
from typing import Optional

import pymupdf  # PyMuPDF

from ..models.base import ChatModel
from ..ocr.khatkhan import KhatkhanOCR

# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = """You are an expert document transcription assistant.

Convert an image of a single PDF page into clean, faithful Markdown.

- Transcribe ALL visible text: headings, paragraphs, footnotes, captions,
  page numbers, small print. Skip nothing.
- Preserve document structure:
  * # / ## / ### for headings (largest = #)
  * - or * for bulleted lists; 1. 2. 3. for numbered lists
  * > for blockquotes / callout boxes
  * | col | col | for tables (or row-by-row plain text if too complex)
  * **bold** and *italic* where the source uses them
- Preserve reading order (top to bottom, left to right, columns if present).
- No commentary, summaries, introductions, or explanations.
- Do not invent content not visible on the page.
- Output ONLY the Markdown transcription.
- If the page is blank or illegible, output exactly: [BLANK OR ILLEGIBLE PAGE]
"""

USER_PROMPT = (
    "Transcribe this PDF page into Markdown. Output only the Markdown, "
    "no preamble, no explanation."
)

SYSTEM_PROMPT_FA = """شما یک Helpful transcriber هستید. وظیفه شما تبدیل تصویر یک صفحه PDF به Markdown با دقت و وفی به متن اصلی است.

قوانین:

- همه متن قابلِ مشاهده در صفحه را بنویسید: سربرگ‌ها، پاراگراف‌ها، حاشیه‌نوشت‌ها، 캡شن‌ها، شماره صفحات و متن کوچک. هیچ شيء را حذف نکنید.
- ساختار سند را با Markdown حفظ کنید:
  * # / ## / ### برای سربرگ‌ها (بزرگ‌ترین = #)
  * - یا * برای لیست‌های marc-ordered و 1. 2. 3. برای لیست‌های numbered
  * > برای blockquote / باکس‌های استنادی
  * | ستون | ستون | برای جداول (یا سطر به سطر متن ساده اگر جدول معقد است)
  * **bold** و *italic* برای متن‌های برجسته در منبع
- ترتیب خواندن را از بالا به پایین، از راست به چپ (ستون‌ها اگر وجود داشته باشد) حفظ کنید.
- هیچ توضیح، خلاصه، مقدمه یا متن اضافه‌ای ننویسید.
- محتوایی که در صفحه قابل مشاهده نیست را ایجاد نکنید.
- فقط Markdown ترanke-end شده صفحه را خارج کنید، هیچ متنی دیگر.
- اگر صفحه خالی یا ناقابل‌خوان است، دقیقاً این متن را خارج کنید: [صفحه خالی یا ناقابل‌خوان]
"""

USER_PROMPT_FA = (
    "این صفحه PDF را به Markdown تبدیل کنید. فقط Markdown را خارج کنید،"
    "بدون مقدمه یا توضیح."
)


def _prompts(language: str) -> tuple[str, str]:
    if language == "fa":
        return SYSTEM_PROMPT_FA, USER_PROMPT_FA
    return SYSTEM_PROMPT, USER_PROMPT


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def _safe_str(s: str) -> str:
    """Make a string safe for console output on Windows (cp1252)."""
    return s.encode("ascii", "replace").decode("ascii")


def render_page_to_png(doc: pymupdf.Document, page_index: int, dpi: int) -> bytes:
    """Render a single PDF page to PNG bytes at the given DPI."""
    page = doc[page_index]
    zoom = dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    return pix.tobytes("png")


# --------------------------------------------------------------------------- #
# Per-page transcription
# --------------------------------------------------------------------------- #

def transcribe_page(
    doc: pymupdf.Document,
    page_index: int,
    *,
    language: str = "en",
    chat_model: Optional[ChatModel] = None,
    ocr: Optional[KhatkhanOCR] = None,
    dpi: int = 150,
    max_retries: int = 3,
) -> str:
    """Transcribe one PDF page using the configured engine.

    Uses the vision chat model for English, or khatkhan OCR for Farsi.
    Retries with exponential backoff on transient failures.
    """
    if language == "fa":
        if ocr is None:
            raise ValueError("khatkhan OCR instance required for Farsi")
        return ocr.transcribe_page(doc, page_index, dpi)

    if chat_model is None:
        raise ValueError("chat model required for English")

    system_prompt, user_prompt = _prompts(language)
    image_bytes = render_page_to_png(doc, page_index, dpi)
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt, "images": [b64]},
    ]

    last_error: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            return chat_model.chat(messages, temperature=0.2).strip()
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
    """Transcribe every page of ``pdf_path`` into ``md_path``."""
    if not pdf_path.exists():
        print(f"ERROR: PDF not found: {_safe_str(str(pdf_path))}", file=sys.stderr)
        sys.exit(1)

    doc = pymupdf.open(pdf_path)
    total = doc.page_count
    engine = "khatkhan OCR (Persian)" if language == "fa" else "vision LLM"
    print(f"PDF: {_safe_str(str(pdf_path))}  ({total} pages)")
    print(f"Language: {language}  Engine: {engine}  DPI: {dpi}")
    print(f"Output: {_safe_str(str(md_path))}")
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
                f"_Transcribed from `{pdf_path.name}` using {engine}._\n\n"
            )
            out.write("---\n\n")

        for i in range(done, total):
            page_num = i + 1
            print(f"[page {page_num}/{total}] processing...", flush=True)
            t0 = time.time()
            try:
                markdown = transcribe_page(
                    doc,
                    i,
                    language=language,
                    chat_model=chat_model,
                    ocr=ocr,
                    dpi=dpi,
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
    print(f"Complete: {_safe_str(str(md_path))} ({total} pages)")


__all__ = ["run", "transcribe_page"]
