#!/usr/bin/env python3
"""Export an OCR/text-layer PDF as one page-faithful Markdown file.

The output has a stable anchor and an explicit PDF-page locator for every
physical PDF page.  When the running page number is in the page header, it is
also recorded as ``book_page``.  This keeps full-text search useful without
discarding the original pagination needed for scholarly citation.
"""

from __future__ import annotations

import argparse
import re
from datetime import date
from pathlib import Path

import pdfplumber
from pypdf import PdfReader


ROMAN_OR_ARABIC = re.compile(r"^(?:\d+|[ivxlcdm]+)$", re.IGNORECASE)


def normalise_text(text: str) -> str:
    """Repair extraction spacing while preserving page-local line structure."""
    text = text.replace("\u00ad", "")  # soft hyphen
    text = text.replace("\u00a0", " ")
    # A visual line-break hyphen is an artifact of typesetting, not a search
    # token.  Join it; retain genuine compound-word hyphens below.
    text = re.sub(r"([\w])\s*-\s*\n\s*([\w])", r"\1\2", text)
    # PDF extraction often separates the halves of a genuine hyphenated word.
    text = re.sub(r"([\w])-\s+([\w])", r"\1-\2", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def printed_page_number(page) -> str | None:
    """Read an arabic/roman running page number from the outer top margin."""
    candidates: list[tuple[float, str]] = []
    width = float(page.mediabox.width)
    height = float(page.mediabox.height)

    def visitor(text, cm, tm, font_dict, font_size):
        token = text.strip().replace(" ", "")
        x, y = float(tm[4]), float(tm[5])
        in_outer_margin = x < width * 0.25 or x > width * 0.75
        if y > height * 0.84 and in_outer_margin and ROMAN_OR_ARABIC.fullmatch(token):
            candidates.append((x, token))

    page.extract_text(visitor_text=visitor)
    if not candidates:
        return None
    # There should be one candidate.  Prefer the one closest to the outer edge.
    return min(candidates, key=lambda item: item[0] if item[0] < width / 2 else width - item[0])[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_pdf", type=Path)
    parser.add_argument("output_markdown", type=Path)
    args = parser.parse_args()

    reader = PdfReader(str(args.input_pdf))
    title = (reader.metadata.title if reader.metadata else None) or args.input_pdf.stem
    author = (reader.metadata.author if reader.metadata else None) or ""
    page_count = len(reader.pages)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "---",
        f'title: "{title.replace(chr(34), chr(39))}"',
        f'source_pdf: "{args.input_pdf.name.replace(chr(34), chr(39))}"',
        f'pdf_pages: {page_count}',
        "extraction: embedded OCR/text layer; page-faithful export",
        f"exported: {date.today().isoformat()}",
        "---",
        "",
        f"# {title}",
        "",
        "This file is organized by **physical PDF page**. Each page has a stable anchor "
        "(`pdf-page-NNN`); where detected, `book page` is the printed running page number.",
        "",
    ]
    if author:
        lines.extend([f"Author: {author}", ""])

    # pdfplumber's layout-aware reading order is substantially cleaner than the
    # raw content-stream order for this publisher PDF.  pypdf is retained for
    # metadata and coordinate-based printed-page detection.
    with pdfplumber.open(str(args.input_pdf)) as pdf:
        for pdf_page, (page, layout_page) in enumerate(zip(reader.pages, pdf.pages), start=1):
            book_page = printed_page_number(page)
            raw_text = layout_page.extract_text() or ""
            text = normalise_text(raw_text)
            locator = f"PDF p. {pdf_page}"
            if book_page:
                locator += f" | book p. {book_page}"

            lines.extend(
                [
                    "---",
                    f'<a id="pdf-page-{pdf_page:03d}"></a>',
                    "",
                    f"## {locator}",
                    "",
                    f"<!-- pdf_page: {pdf_page}; book_page: {book_page or 'not detected'} -->",
                    "",
                    text or "*No embedded text on this PDF page (blank or graphic page).*",
                    "",
                ]
            )

    args.output_markdown.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
