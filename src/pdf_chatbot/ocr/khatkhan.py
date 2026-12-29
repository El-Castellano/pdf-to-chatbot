"""Khatkhan (خط‌خوان) OCR integration for Farsi/Persian PDFs.

Khatkhan is a free, small, private OCR engine for printed Persian that runs
offline on CPU via ONNX Runtime. It handles ZWNJ (half-space), Persian k/y,
Arabic-Indic digits, footnote numbers, and Nastaliq script.

Install:
    pip install "khatkhan[convert]"
    khatkhan fetch          # downloads model files (~26 MB)

Usage (CLI):
    khatkhan read page.jpg           # OCR a single image
    khatkhan convert scan.pdf typed.pdf   # OCR a PDF to text/PDF
    khatkhan convert scan.pdf typed.docx  # OCR to Word
    khatkhan convert scan.pdf typed.epub  # OCR to EPUB
    khatkhan read --nastaliq page.jpg     # read Nastaliq script

This module wraps khatkhan so the pdf-chatbot pipeline can:
  1. Render PDF pages to images
  2. OCR each page with khatkhan (Farsi text extraction)
  3. Optionally refine the OCR output with an LLM (fix spacing, ZWNJ, etc.)
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import pymupdf  # PyMuPDF

# khatkhan's --help and output contain Persian characters; on Windows the
# default console encoding (cp1252) cannot encode them, causing the CLI to
# crash. Force UTF-8 for all khatkhan subprocesses.
_KHATKHAN_ENV = dict(os.environ, PYTHONIOENCODING="utf-8")


class KhatkhanOCR:
    """Wrapper around the khatkhan OCR command-line tool."""

    def __init__(
        self,
        command: str = "khatkhan",
        nastaliq: bool = False,
        temp_dir: Optional[Path] = None,
    ):
        self.command = command
        self.nastaliq = nastaliq
        self.temp_dir = Path(temp_dir) if temp_dir else None

    def is_available(self) -> bool:
        """Check if the khatkhan CLI is installed and runnable."""
        try:
            result = subprocess.run(
                [self.command, "--help"],
                capture_output=True,
                text=True,
                timeout=10,
                env=_KHATKHAN_ENV,
            )
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False

    def render_page_to_png(
        self, doc: pymupdf.Document, page_index: int, dpi: int = 150
    ) -> bytes:
        """Render a single PDF page to PNG bytes at the given DPI."""
        page = doc[page_index]
        zoom = dpi / 72.0
        mat = pymupdf.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        return pix.tobytes("png")

    def ocr_image(self, image_bytes: bytes) -> str:
        """OCR a single PNG image and return the extracted Persian text."""
        with tempfile.TemporaryDirectory(dir=self.temp_dir) as td:
            img_path = Path(td) / "page.png"
            img_path.write_bytes(image_bytes)

            cmd = [self.command, "read", str(img_path)]
            if self.nastaliq:
                cmd.append("--nastaliq")

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                env=_KHATKHAN_ENV,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"khatkhan failed (exit {result.returncode}): {result.stderr}"
                )
            return result.stdout.strip()

    def ocr_pdf_to_text(self, pdf_path: Path) -> str:
        """OCR an entire PDF and return concatenated text."""
        result = subprocess.run(
            [self.command, "convert", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            env=_KHATKHAN_ENV,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"khatkhan convert failed (exit {result.returncode}): {result.stderr}"
            )
        return result.stdout.strip()

    def transcribe_page(
        self,
        doc: pymupdf.Document,
        page_index: int,
        dpi: int = 150,
    ) -> str:
        """Render + OCR a single PDF page with khatkhan."""
        image_bytes = self.render_page_to_png(doc, page_index, dpi)
        return self.ocr_image(image_bytes)


__all__ = ["KhatkhanOCR"]
