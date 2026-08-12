#!/usr/bin/env python3
"""Search all GA1–100 hybrid index shards and return one global ranking.

The full-corpus index is intentionally stored as one SQLite/NPY pair per
volume or combined volume.  This script treats those pairs as shards: it runs
the sparse and dense retrieval channels on every selected shard, merges the
candidate rankings globally, and only then applies the final weighted RRF.
The returned text remains the exact text stored in the local shard.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

from search_heidegger_hybrid import fts_query, han_trigram_query, load_model


def load_settings(conn: sqlite3.Connection) -> dict[str, object]:
    return {row[0]: json.loads(row[1]) for row in conn.execute("SELECT key, value FROM corpus")}


def sparse_results(
    conn: sqlite3.Connection,
    text: str,
    limit: int,
    rrf_k: int,
) -> list[tuple[int, float, float]]:
    """Fuse word-token and Han-trigram rankings inside one shard."""
    rankings: list[list[tuple[int, float]]] = []
    han_chars = re.findall(r"[\u3400-\u9fff]", text)
    language_clause = "" if len(han_chars) >= 3 else " AND language != 'zh'"

    word_query = fts_query(text)
    if word_query:
        rankings.append(
            [
                (int(row["chunk_id"]), float(row["score"]))
                for row in conn.execute(
                    f"""
                    SELECT chunk_id, bm25(chunks_fts) AS score
                    FROM chunks_fts WHERE chunks_fts MATCH ?{language_clause}
                    ORDER BY score LIMIT ?
                    """,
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
    relevance: dict[int, float] = {}
    for ranking in rankings:
        for rank, (chunk_id, raw_score) in enumerate(ranking, 1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            # FTS5 ranks by increasingly negative BM25 values.  Keep the raw
            # relevance as a tie-breaker when top local ranks from different
            # shards would otherwise receive identical RRF scores.
            relevance[chunk_id] = max(relevance.get(chunk_id, float("-inf")), -raw_score)
    return sorted(
        ((chunk_id, score, relevance[chunk_id]) for chunk_id, score in fused.items()),
        key=lambda item: (-item[1], -item[2], item[0]),
    )[:limit]


def dense_results(vectors: np.ndarray, query_vector: np.ndarray, limit: int) -> list[tuple[int, float]]:
    scores = np.asarray(vectors @ query_vector)
    candidate_count = min(limit, len(scores))
    if candidate_count == 0:
        return []
    indices = np.argpartition(scores, -candidate_count)[-candidate_count:]
    indices = indices[np.argsort(scores[indices])[::-1]]
    return [(int(index) + 1, float(scores[index])) for index in indices]


def manifest_entries(manifest_path: Path) -> list[dict[str, str]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = data.get("files")
    if not isinstance(entries, list) or not entries:
        raise SystemExit(f"Manifest has no files: {manifest_path}")
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("sqlite") or not entry.get("vectors"):
            raise SystemExit(f"Invalid manifest entry in {manifest_path}: {entry!r}")
    return entries


def open_readonly(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def volume_sort_key(volume: str) -> tuple[int, str]:
    match = re.match(r"\d+", volume)
    return (int(match.group()) if match else sys.maxsize, volume)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Search the full GA1–100 hybrid index and return one global ranking."
    )
    parser.add_argument("query")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("library/index/hybrid_full/MANIFEST.json"),
        help="Full-index manifest (default: library/index/hybrid_full/MANIFEST.json)",
    )
    parser.add_argument("--volumes", nargs="+", help="Restrict search to selected GA volumes")
    parser.add_argument("--mode", choices=("fts", "dense", "hybrid"), default="hybrid")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--candidate-limit",
        type=int,
        default=50,
        help="Candidates retained from each shard and retrieval channel",
    )
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--sparse-weight", type=float, default=1.0)
    parser.add_argument("--dense-weight", type=float, default=1.5)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps"))
    parser.add_argument("--model", default="BAAI/bge-m3", help="Model path or Hugging Face ID")
    args = parser.parse_args()

    if args.limit <= 0 or args.candidate_limit <= 0 or args.rrf_k < 0:
        raise SystemExit("limit and candidate-limit must be positive; rrf-k cannot be negative")

    manifest_path = args.manifest.resolve()
    index_dir = manifest_path.parent
    entries = manifest_entries(manifest_path)
    requested_volumes = {str(volume) for volume in args.volumes} if args.volumes else None

    sparse_pool: list[tuple[tuple[str, int], float, float]] = []
    dense_pool: list[tuple[tuple[str, int], float]] = []
    shard_paths: dict[str, Path] = {}
    selected_volumes: set[str] = set()
    total_chunks = 0
    scanned_shards = 0
    model_name: str | None = args.model
    vector_dimensions: int | None = None

    for entry in entries:
        database = index_dir / entry["sqlite"]
        vectors_path = index_dir / entry["vectors"]
        if not database.is_file() or not vectors_path.is_file():
            raise SystemExit(f"Manifest entry is missing: {database} or {vectors_path}")

        conn = open_readonly(database)
        try:
            settings = load_settings(conn)
            shard_volumes = {str(volume) for volume in settings.get("volumes", [])}
            if requested_volumes and not requested_volumes.intersection(shard_volumes):
                continue

            shard_key = database.name
            shard_paths[shard_key] = database
            selected_volumes.update(shard_volumes)
            chunk_count = int(conn.execute("SELECT count(*) FROM chunks").fetchone()[0])
            vectors = np.load(vectors_path, mmap_mode="r", allow_pickle=False)
            if vectors.ndim != 2 or vectors.shape[0] != chunk_count:
                raise SystemExit(
                    f"Vector/chunk mismatch in {database}: vectors={vectors.shape}, chunks={chunk_count}"
                )
            if vector_dimensions is None:
                vector_dimensions = int(vectors.shape[1])
            elif int(vectors.shape[1]) != vector_dimensions:
                raise SystemExit(f"Vector dimension mismatch in {database}")
            total_chunks += chunk_count
            scanned_shards += 1

            if args.mode in ("fts", "hybrid"):
                for chunk_id, score, relevance in sparse_results(
                    conn, args.query, args.candidate_limit, args.rrf_k
                ):
                    sparse_pool.append(((shard_key, chunk_id), score, relevance))

            if args.mode in ("dense", "hybrid"):
                # The model is loaded once below; this first pass only records the
                # shard and vector path.  Dense scoring happens in the second pass.
                pass
        finally:
            conn.close()

    if scanned_shards == 0:
        scope = "the requested volumes" if requested_volumes else "the manifest"
        raise SystemExit(f"No index shards matched {scope}")

    query_vector: np.ndarray | None = None
    if args.mode in ("dense", "hybrid"):
        if model_name is None or vector_dimensions is None:
            raise SystemExit("Could not determine model or vector dimensions")
        model = load_model(model_name, args.device)
        query_vector = model.encode(
            [args.query], convert_to_numpy=True, normalize_embeddings=True
        )[0].astype(np.float32, copy=False)
        if query_vector.shape[0] != vector_dimensions:
            raise SystemExit(
                f"Query vector dimension {query_vector.shape[0]} does not match shards {vector_dimensions}"
            )

        for entry in entries:
            database = index_dir / entry["sqlite"]
            if database.name not in shard_paths:
                continue
            vectors_path = index_dir / entry["vectors"]
            vectors = np.load(vectors_path, mmap_mode="r", allow_pickle=False)
            for chunk_id, score in dense_results(vectors, query_vector, args.candidate_limit):
                dense_pool.append(((database.name, chunk_id), score))

    # Local sparse ranks are comparable as candidate quality within each shard;
    # the global sort below creates one sparse ranking before final RRF fusion.
    sparse_pool.sort(key=lambda item: (-item[1], -item[2], item[0][0], item[0][1]))
    dense_pool.sort(key=lambda item: (-item[1], item[0][0], item[0][1]))
    sparse_ranked = [(key, score) for key, score, _relevance in sparse_pool]
    dense_ranked = [(key, score) for key, score in dense_pool]

    if args.mode == "fts":
        results = [(key, score, "fts") for key, score in sparse_ranked[: args.limit]]
    elif args.mode == "dense":
        results = [(key, score, "dense") for key, score in dense_ranked[: args.limit]]
    else:
        fused: dict[tuple[str, int], float] = {}
        sources: dict[tuple[str, int], list[str]] = {}
        for name, weight, ranked in (
            ("fts", args.sparse_weight, sparse_ranked),
            ("dense", args.dense_weight, dense_ranked),
        ):
            for rank, (key, _score) in enumerate(ranked, 1):
                fused[key] = fused.get(key, 0.0) + weight / (args.rrf_k + rank)
                sources.setdefault(key, []).append(name)
        results = [
            (key, score, "+".join(sources[key]))
            for key, score in sorted(fused.items(), key=lambda item: (-item[1], item[0]))[: args.limit]
        ]

    row_cache: dict[tuple[str, int], sqlite3.Row] = {}
    connections: dict[str, sqlite3.Connection] = {}
    try:
        for key, _score, _source in results:
            shard_key, chunk_id = key
            if shard_key not in connections:
                connections[shard_key] = open_readonly(shard_paths[shard_key])
            row_cache[key] = connections[shard_key].execute(
                "SELECT * FROM chunks WHERE id = ?", (chunk_id,)
            ).fetchone()
    finally:
        for conn in connections.values():
            conn.close()

    output_settings = {
        "manifest": str(manifest_path),
        "mode": args.mode,
        "shards_scanned": scanned_shards,
        "chunks_scanned": total_chunks,
        "volumes": sorted(selected_volumes, key=volume_sort_key),
        "model": model_name,
        "vector_dimensions": vector_dimensions,
        "candidate_limit_per_shard": args.candidate_limit,
        "fusion": f"weighted RRF (sparse={args.sparse_weight}, dense={args.dense_weight}, k={args.rrf_k})",
    }
    print(json.dumps({"query": args.query, "mode": args.mode, "settings": output_settings}, ensure_ascii=False))
    for rank, (key, score, source) in enumerate(results, 1):
        row = row_cache[key]
        preview = row["text"].replace("\n", " ")
        print(
            json.dumps(
                {
                    "rank": rank,
                    "score": round(score, 8),
                    "source": source,
                    "chunk_id": int(row["id"]),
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
