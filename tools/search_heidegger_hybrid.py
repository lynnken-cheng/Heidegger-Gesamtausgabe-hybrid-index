#!/usr/bin/env python3
"""Search a Heidegger pilot index with FTS5, dense vectors, or RRF hybrid."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np


def fts_query(text: str) -> str:
    terms = re.findall(r"[\w\u3400-\u9fff]+", text, flags=re.UNICODE)
    return " OR ".join(f'"{term}"' for term in terms if term)


def han_trigram_query(text: str) -> str:
    runs = re.findall(r"[\u3400-\u9fff]+", text)
    trigrams: list[str] = []
    for run in runs:
        trigrams.extend(run[index : index + 3] for index in range(max(0, len(run) - 2)))
    return " OR ".join(f'"{term}"' for term in dict.fromkeys(trigrams))


def sparse_results(conn: sqlite3.Connection, text: str, limit: int) -> list[tuple[int, float]]:
    """Fuse word-token and Han-trigram FTS rankings into one sparse ranking."""
    rankings: list[list[tuple[int, float]]] = []
    han_chars = re.findall(r"[\u3400-\u9fff]", text)
    # For a predominantly Latin-script query, do not let isolated German or
    # English glosses inside Chinese translations dominate sparse retrieval.
    # Dense multilingual retrieval still searches every language.
    language_clause = "" if len(han_chars) >= 3 else " AND language != 'zh'"
    word_query = fts_query(text)
    if word_query:
        rankings.append(
            [
                (int(row["chunk_id"]), float(row["score"]))
                for row in conn.execute(
                    """
                    SELECT chunk_id, bm25(chunks_fts) AS score
                    FROM chunks_fts WHERE chunks_fts MATCH ?{language_clause}
                    ORDER BY score LIMIT ?
                    """.format(language_clause=language_clause),
                    (word_query, limit),
                )
            ]
        )
    trigram_query = han_trigram_query(text) if len(han_chars) >= 3 else ""
    if trigram_query:
        rankings.append(
            [
                (int(row["chunk_id"]), float(row["score"]))
                for row in conn.execute(
                    """
                    SELECT chunk_id, bm25(chunks_fts_trigram) AS score
                    FROM chunks_fts_trigram WHERE chunks_fts_trigram MATCH ?
                    ORDER BY score LIMIT ?
                    """,
                    (trigram_query, limit),
                )
            ]
        )
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (chunk_id, _score) in enumerate(ranking, 1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (60 + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)[:limit]


def load_settings(conn: sqlite3.Connection) -> dict[str, object]:
    return {row[0]: json.loads(row[1]) for row in conn.execute("SELECT key, value FROM corpus")}


def load_model(model_name: str, device: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit("Run this command from the pilot embedding environment.") from exc
    kwargs = {"trust_remote_code": True}
    if device != "auto":
        kwargs["device"] = device
    return SentenceTransformer(model_name, **kwargs)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("vectors", type=Path)
    parser.add_argument("query")
    parser.add_argument("--mode", choices=("fts", "dense", "hybrid"), default="hybrid")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--candidate-limit", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--sparse-weight", type=float, default=1.0)
    parser.add_argument("--dense-weight", type=float, default=1.5)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps"))
    parser.add_argument("--model", default=None, help="Model path or Hugging Face ID (default: index metadata)")
    args = parser.parse_args()

    conn = sqlite3.connect(f"file:{args.database.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    settings = load_settings(conn)
    chunks = conn.execute("SELECT * FROM chunks ORDER BY id").fetchall()
    by_id = {int(row["id"]): row for row in chunks}

    fts_ranked = sparse_results(conn, args.query, args.candidate_limit)

    dense_ranked: list[tuple[int, float]] = []
    if args.mode != "fts":
        vectors = np.load(args.vectors.resolve(), mmap_mode="r", allow_pickle=False)
        if vectors.shape[0] != len(chunks):
            raise SystemExit("Vector row count does not match SQLite chunk count")
        model = load_model(str(args.model or settings["model"]), args.device)
        query_vector = model.encode(
            [args.query], convert_to_numpy=True, normalize_embeddings=True
        )[0].astype(np.float32, copy=False)
        scores = np.asarray(vectors @ query_vector)
        candidate_count = min(args.candidate_limit, len(scores))
        candidate_indices = np.argpartition(scores, -candidate_count)[-candidate_count:]
        candidate_indices = candidate_indices[np.argsort(scores[candidate_indices])[::-1]]
        dense_ranked = [(int(index) + 1, float(scores[index])) for index in candidate_indices]

    if args.mode == "fts":
        results = [(chunk_id, score, "fts") for chunk_id, score in fts_ranked[: args.limit]]
    elif args.mode == "dense":
        results = [(chunk_id, score, "dense") for chunk_id, score in dense_ranked[: args.limit]]
    else:
        fused: dict[int, float] = {}
        sources: dict[int, list[str]] = {}
        for name, weight, ranked in (
            ("fts", args.sparse_weight, fts_ranked),
            ("dense", args.dense_weight, dense_ranked),
        ):
            for rank, (chunk_id, _score) in enumerate(ranked, 1):
                fused[chunk_id] = fused.get(chunk_id, 0.0) + weight / (args.rrf_k + rank)
                sources.setdefault(chunk_id, []).append(name)
        results = [
            (chunk_id, score, "+".join(sources[chunk_id]))
            for chunk_id, score in sorted(fused.items(), key=lambda item: item[1], reverse=True)[: args.limit]
        ]

    print(json.dumps({"query": args.query, "mode": args.mode, "settings": settings}, ensure_ascii=False))
    for rank, (chunk_id, score, source) in enumerate(results, 1):
        row = by_id[chunk_id]
        preview = row["text"].replace("\n", " ")
        print(
            json.dumps(
                {
                    "rank": rank,
                    "score": round(score, 8),
                    "source": source,
                    "chunk_id": chunk_id,
                    "ga_volume": row["ga_volume"],
                    "pdf_page": row["pdf_page"],
                    "book_page": row["book_page"],
                    "markdown": row["markdown_path"],
                    "anchor": row["anchor"],
                    "text": preview,
                },
                ensure_ascii=False,
            )
        )
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
