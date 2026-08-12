#!/usr/bin/env python3
"""Build the local Heidegger GA SQLite index from paged Markdown files.

The paged Markdown corpus is the canonical searchable source.  The FTS5
``pages`` table intentionally keeps the same columns as the older PDF-based
index, while ``page_metadata`` adds stable Markdown/page provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sqlite3
import unicodedata
from pathlib import Path


FRONT_MATTER_RE = re.compile(r"\A---\n(?P<body>.*?)\n---\n", re.S)
FIELD_RE = re.compile(r'^([a-z_]+):\s*"?(.*?)"?\s*$')
PAGE_RE = re.compile(
    r'^<a id="(?P<anchor>pdf-page-(?P<anchor_page>\d+))"></a>\s*\n'
    r'\s*## PDF p\. (?P<header_page>\d+)(?:\s*\|\s*book p\.\s*.*?)?\s*\n'
    r'\s*<!-- pdf_page: (?P<meta_page>\d+); book_page: (?P<book_page>.*?) -->\s*\n'
    r'(?P<text>.*?)(?=^<a id="pdf-page-|\Z)',
    re.M | re.S,
)
GA_RE = re.compile(r"^GA(?P<volume>[0-9]+(?:[-:][0-9]+)?(?:,\s*[0-9]+)?)\s*(?P<title>.*)\.pdf$", re.I)
MARKDOWN_GA_RE = re.compile(r"^ga(?P<volume>\d+)(?:_|_paged$)", re.I)


def normalize_name(value: str) -> str:
    return unicodedata.normalize("NFC", value).casefold()


def classify_language(filename: str) -> str:
    if re.search(r"无英译本", filename):
        return "de"
    if re.search(r"无中(?:译|文)本", filename):
        return "en"
    if re.search(r"[\u3400-\u9fff]", filename):
        return "zh"
    return "en"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_front_matter(text: str, markdown: Path) -> dict[str, str]:
    match = FRONT_MATTER_RE.search(text)
    if not match:
        raise ValueError(f"Missing front matter: {markdown}")
    fields: dict[str, str] = {}
    for line in match.group("body").splitlines():
        field = FIELD_RE.match(line)
        if field:
            fields[field.group(1)] = field.group(2)
    return fields


def clean_page_text(text: str) -> str:
    text = re.sub(r"\n---\s*$", "", text)
    return text.strip()


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL UNIQUE,
            filename TEXT NOT NULL,
            ga_volume TEXT,
            title TEXT,
            language TEXT NOT NULL,
            language_priority INTEGER NOT NULL,
            page_count INTEGER NOT NULL,
            extracted_pages INTEGER NOT NULL,
            nonempty_pages INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            error TEXT
        );
        CREATE VIRTUAL TABLE pages USING fts5(
            doc_id UNINDEXED,
            pdf_page UNINDEXED,
            ga_volume UNINDEXED,
            language UNINDEXED,
            filename UNINDEXED,
            text,
            tokenize='unicode61 remove_diacritics 2'
        );
        CREATE TABLE page_metadata (
            page_rowid INTEGER PRIMARY KEY,
            doc_id INTEGER NOT NULL,
            markdown_path TEXT NOT NULL,
            anchor TEXT NOT NULL,
            pdf_page INTEGER NOT NULL,
            book_page TEXT,
            FOREIGN KEY (doc_id) REFERENCES documents(id)
        );
        CREATE INDEX documents_ga_volume ON documents(ga_volume);
        CREATE INDEX page_metadata_doc_page ON page_metadata(doc_id, pdf_page);
        """
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("markdown_corpus", type=Path)
    parser.add_argument("pdf_corpus", type=Path)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()

    markdown_corpus = args.markdown_corpus.resolve()
    pdf_corpus = args.pdf_corpus.resolve()
    database = args.database.resolve()
    markdown_files = sorted(markdown_corpus.glob("ga*_paged.md"), key=lambda p: p.name.casefold())
    if not markdown_files:
        raise SystemExit(f"No paged Markdown files found in {markdown_corpus}")

    pdf_files = sorted(pdf_corpus.glob("*.pdf"), key=lambda path: path.name.casefold())
    pdf_by_name = {normalize_name(path.name): path for path in pdf_files}
    if database.exists():
        raise SystemExit(f"Refusing to overwrite existing database: {database}")
    database.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(database)
    create_schema(conn)
    priorities = {"zh": 1, "en": 2, "de": 3}
    totals = {"pages": 0, "nonempty": 0, "errors": 0}

    try:
        for number, markdown in enumerate(markdown_files, 1):
            raw = markdown.read_text(encoding="utf-8")
            fields = parse_front_matter(raw, markdown)
            declared_pages = int(fields.get("pdf_pages", "0"))
            source_pdf = fields.get("source_pdf", "")
            title = fields.get("title", markdown.stem)
            pdf = pdf_by_name.get(normalize_name(source_pdf))
            error = None
            if pdf is None:
                markdown_ga = MARKDOWN_GA_RE.match(markdown.stem)
                fallback = []
                if markdown_ga:
                    expected_prefix = f"ga{markdown_ga.group('volume')} "
                    fallback = [path for path in pdf_files if normalize_name(path.name).startswith(expected_prefix)]
                if len(fallback) == 1:
                    pdf = fallback[0]
                    print(
                        f"WARNING {markdown.name}: source_pdf={source_pdf!r} corrected to {pdf.name!r}",
                        flush=True,
                    )
                    source_pdf = pdf.name
                else:
                    error = f"Source PDF not found: {source_pdf}"
                    totals["errors"] += 1

            matches = list(PAGE_RE.finditer(raw))
            page_records: list[tuple[int, str, str, str]] = []
            for match in matches:
                anchor_page = int(match.group("anchor_page"))
                header_page = int(match.group("header_page"))
                meta_page = int(match.group("meta_page"))
                if not (anchor_page == header_page == meta_page):
                    raise ValueError(f"Page-number mismatch in {markdown}: {match.group(0)[:160]!r}")
                book_page = match.group("book_page").strip()
                if book_page == "not detected":
                    book_page = ""
                page_records.append((meta_page, match.group("anchor"), book_page, clean_page_text(match.group("text"))))

            if declared_pages != len(page_records):
                raise ValueError(
                    f"Page-count mismatch in {markdown}: declared={declared_pages}, parsed={len(page_records)}"
                )
            nonempty = sum(bool(record[3]) for record in page_records)
            match = GA_RE.match(source_pdf)
            ga_volume = match.group("volume") if match else re.sub(r"^ga|_paged$", "", markdown.stem, flags=re.I)
            language = classify_language(source_pdf)
            stored_path = pdf.name if pdf else source_pdf
            source_hash = sha256(pdf) if pdf else sha256(markdown)

            cursor = conn.execute(
                """
                INSERT INTO documents
                (path, filename, ga_volume, title, language, language_priority,
                 page_count, extracted_pages, nonempty_pages, sha256, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stored_path,
                    source_pdf,
                    ga_volume,
                    title,
                    language,
                    priorities[language],
                    declared_pages,
                    len(page_records),
                    nonempty,
                    source_hash,
                    error,
                ),
            )
            doc_id = int(cursor.lastrowid)
            relative_markdown = str(markdown.relative_to(markdown_corpus))
            for pdf_page, anchor, book_page, page_text in page_records:
                if not page_text:
                    continue
                page_cursor = conn.execute(
                    "INSERT INTO pages(doc_id, pdf_page, ga_volume, language, filename, text) VALUES (?, ?, ?, ?, ?, ?)",
                    (doc_id, pdf_page, ga_volume, language, source_pdf, page_text),
                )
                conn.execute(
                    """
                    INSERT INTO page_metadata
                    (page_rowid, doc_id, markdown_path, anchor, pdf_page, book_page)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (page_cursor.lastrowid, doc_id, relative_markdown, anchor, pdf_page, book_page or None),
                )
            conn.commit()
            totals["pages"] += declared_pages
            totals["nonempty"] += nonempty
            print(
                f"[{number:02d}/{len(markdown_files)}] GA {ga_volume} {language}: "
                f"{nonempty}/{declared_pages} searchable pages"
                f"{f' ERROR: {error}' if error else ''}",
                flush=True,
            )

        conn.execute("INSERT INTO pages(pages) VALUES('optimize')")
        conn.commit()
    finally:
        conn.close()

    print(
        f"DONE documents={len(markdown_files)} pages={totals['pages']} "
        f"searchable_pages={totals['nonempty']} errors={totals['errors']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
