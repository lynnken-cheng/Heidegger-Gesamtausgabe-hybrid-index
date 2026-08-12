#!/usr/bin/env python3
"""Build an experimental FTS5 + dense-vector index for paged Heidegger text.

Chunks never cross a physical PDF page.  Every FTS and vector row retains the
GA volume, PDF page, detected printed page, Markdown file, stable anchor, and
the exact locally searchable text used to create the embedding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[。！？!?；;])")


def split_long_unit(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = [item.strip() for item in SENTENCE_BOUNDARY_RE.split(text) if item.strip()]
    if len(sentences) == 1:
        return [text[start : start + max_chars].strip() for start in range(0, len(text), max_chars)]
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) > max_chars:
            pieces.append(current.strip())
            current = ""
        if len(sentence) > max_chars:
            if current:
                pieces.append(current.strip())
                current = ""
            pieces.extend(
                sentence[start : start + max_chars].strip()
                for start in range(0, len(sentence), max_chars)
            )
        else:
            current += sentence
    if current.strip():
        pieces.append(current.strip())
    return pieces


def page_chunks(text: str, target_chars: int, max_chars: int, overlap_chars: int) -> list[str]:
    """Create page-bounded chunks, preferring paragraph and sentence boundaries."""
    paragraphs = [re.sub(r"[ \t]+", " ", part.strip()) for part in re.split(r"\n\s*\n+", text)]
    units: list[str] = []
    for paragraph in paragraphs:
        if not paragraph:
            continue
        paragraph = re.sub(r"\n+", "\n", paragraph)
        units.extend(split_long_unit(paragraph, max_chars))

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for unit in units:
        separator_len = 2 if current else 0
        if current and current_len + separator_len + len(unit) > target_chars:
            chunk = "\n\n".join(current).strip()
            chunks.append(chunk)
            overlap = chunk[-overlap_chars:].lstrip() if overlap_chars else ""
            current = [overlap, unit] if overlap else [unit]
            current_len = sum(map(len, current)) + 2 * (len(current) - 1)
            if current_len > max_chars:
                current = [unit]
                current_len = len(unit)
        else:
            current.append(unit)
            current_len += separator_len + len(unit)
    if current:
        chunks.append("\n\n".join(current).strip())
    return [chunk for chunk in chunks if chunk]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE corpus (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY,
            source_page_rowid INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            ga_volume TEXT NOT NULL,
            language TEXT NOT NULL,
            filename TEXT NOT NULL,
            markdown_path TEXT NOT NULL,
            anchor TEXT NOT NULL,
            pdf_page INTEGER NOT NULL,
            book_page TEXT,
            text TEXT NOT NULL,
            char_count INTEGER NOT NULL,
            UNIQUE(source_page_rowid, chunk_index)
        );
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            chunk_id UNINDEXED,
            ga_volume UNINDEXED,
            language UNINDEXED,
            text,
            tokenize='unicode61 remove_diacritics 2'
        );
        CREATE VIRTUAL TABLE chunks_fts_trigram USING fts5(
            chunk_id UNINDEXED,
            ga_volume UNINDEXED,
            language UNINDEXED,
            text,
            tokenize='trigram'
        );
        CREATE INDEX chunks_volume_page ON chunks(ga_volume, pdf_page);
        """
    )


def load_model(model_name: str, device: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            f"sentence-transformers import failed: {exc!r}. Install the pilot environment dependencies first."
        ) from exc
    kwargs = {"trust_remote_code": True}
    if device != "auto":
        kwargs["device"] = device
    return SentenceTransformer(model_name, **kwargs)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_database", type=Path)
    parser.add_argument("output_database", type=Path)
    parser.add_argument("vectors", type=Path)
    parser.add_argument("--volumes", nargs="+", required=True)
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--target-chars", type=int, default=800)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--overlap-chars", type=int, default=120)
    args = parser.parse_args()

    source_database = args.source_database.resolve()
    output_database = args.output_database.resolve()
    vectors_path = args.vectors.resolve()
    model_path = Path(args.model)
    model_reference = str(model_path.resolve()) if model_path.exists() else args.model
    for path in (output_database, vectors_path):
        if path.exists():
            raise SystemExit(f"Refusing to overwrite existing output: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)

    source = sqlite3.connect(f"file:{source_database}?mode=ro", uri=True)
    source.row_factory = sqlite3.Row
    placeholders = ",".join("?" for _ in args.volumes)
    pages = source.execute(
        f"""
        SELECT p.rowid AS page_rowid, p.ga_volume, p.language, p.filename, p.text,
               m.markdown_path, m.anchor, m.pdf_page, m.book_page
        FROM pages p
        JOIN page_metadata m ON m.page_rowid = p.rowid
        WHERE p.ga_volume IN ({placeholders})
        ORDER BY CAST(p.ga_volume AS INTEGER), m.pdf_page
        """,
        args.volumes,
    ).fetchall()
    if not pages:
        raise SystemExit(f"No pages found for volumes: {', '.join(args.volumes)}")

    output = sqlite3.connect(output_database)
    create_schema(output)
    chunk_texts: list[str] = []
    chunk_rows: list[tuple[object, ...]] = []
    for page in pages:
        chunks = page_chunks(page["text"], args.target_chars, args.max_chars, args.overlap_chars)
        for chunk_index, text in enumerate(chunks, 1):
            chunk_rows.append(
                (
                    page["page_rowid"],
                    chunk_index,
                    page["ga_volume"],
                    page["language"],
                    page["filename"],
                    page["markdown_path"],
                    page["anchor"],
                    page["pdf_page"],
                    page["book_page"],
                    text,
                    len(text),
                )
            )
            chunk_texts.append(text)

    output.executemany(
        """
        INSERT INTO chunks
        (source_page_rowid, chunk_index, ga_volume, language, filename,
         markdown_path, anchor, pdf_page, book_page, text, char_count)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        chunk_rows,
    )
    output.execute(
        "INSERT INTO chunks_fts(chunk_id, ga_volume, language, text) SELECT id, ga_volume, language, text FROM chunks"
    )
    output.execute(
        "INSERT INTO chunks_fts_trigram(chunk_id, ga_volume, language, text) SELECT id, ga_volume, language, text FROM chunks"
    )
    output.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')")
    output.execute("INSERT INTO chunks_fts_trigram(chunks_fts_trigram) VALUES('optimize')")
    output.commit()

    print(
        f"Prepared {len(chunk_texts)} page-bounded chunks from {len(pages)} pages; "
        f"chars={sum(map(len, chunk_texts))}",
        flush=True,
    )
    model = load_model(model_reference, args.device)
    print(f"Encoding with {model_reference} ...", flush=True)
    embeddings = model.encode(
        chunk_texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32, copy=False)
    if embeddings.shape[0] != len(chunk_texts):
        raise RuntimeError("Embedding row count does not match chunk count")
    np.save(vectors_path, embeddings, allow_pickle=False)

    settings = {
        "source_database": str(source_database),
        "source_sha256": sha256(source_database),
        "volumes": args.volumes,
        "model": model_reference,
        "vector_dimensions": int(embeddings.shape[1]),
        "vector_dtype": str(embeddings.dtype),
        "vector_file": vectors_path.name,
        "pages": len(pages),
        "chunks": len(chunk_texts),
        "target_chars": args.target_chars,
        "max_chars": args.max_chars,
        "overlap_chars": args.overlap_chars,
        "sparse_index": "unicode61 + Han trigram",
        "fusion": "weighted RRF (sparse=1.0, dense=1.5, k=60)",
    }
    output.executemany(
        "INSERT INTO corpus(key, value) VALUES (?, ?)",
        ((key, json.dumps(value, ensure_ascii=False)) for key, value in settings.items()),
    )
    output.commit()
    integrity = output.execute("PRAGMA integrity_check").fetchone()[0]
    output.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    output.execute("PRAGMA journal_mode=DELETE")
    output.close()
    source.close()
    if integrity != "ok":
        raise RuntimeError(f"SQLite integrity check failed: {integrity}")
    print(
        f"DONE chunks={len(chunk_texts)} dimensions={embeddings.shape[1]} "
        f"database={output_database} vectors={vectors_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
