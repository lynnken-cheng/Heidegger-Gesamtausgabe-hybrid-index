#!/usr/bin/env python3
"""Build the complete GA hybrid index as portable per-volume shards."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path


def volume_sort_key(volume: str) -> tuple[int, str]:
    match = re.match(r"\d+", volume)
    return (int(match.group()) if match else sys.maxsize, volume)


def discover_volumes(database: Path) -> list[str]:
    conn = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    try:
        volumes = [str(row[0]) for row in conn.execute("SELECT DISTINCT ga_volume FROM pages")]
    finally:
        conn.close()
    return sorted(volumes, key=volume_sort_key)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build all GA hybrid index shards from a base SQLite index.")
    parser.add_argument("source_database", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--model", default="BAAI/bge-m3", help="Model path or Hugging Face ID")
    parser.add_argument("--device", choices=("cpu", "mps", "auto"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--volumes", nargs="+", help="Build selected volumes only")
    args = parser.parse_args()

    source = args.source_database.resolve()
    output_dir = args.output_dir.resolve()
    if not source.is_file():
        raise SystemExit(f"Source database not found: {source}")
    output_dir.mkdir(parents=True, exist_ok=True)
    volumes = args.volumes or discover_volumes(source)
    builder = Path(__file__).with_name("build_heidegger_hybrid_index.py").resolve()
    manifest_entries: list[dict[str, object]] = []

    for volume in volumes:
        database = output_dir / f"heidegger_hybrid_ga{volume}_ed1.sqlite"
        vectors = output_dir / f"heidegger_hybrid_ga{volume}_ed1.npy"
        if database.exists() or vectors.exists():
            if database.exists() and vectors.exists():
                print(f"SKIP GA{volume}: outputs already exist", flush=True)
            else:
                raise SystemExit(f"Incomplete existing output for GA{volume}: {database} / {vectors}")
        else:
            command = [
                sys.executable,
                str(builder),
                str(source),
                str(database),
                str(vectors),
                "--volumes",
                volume,
                "--model",
                args.model,
                "--device",
                args.device,
                "--batch-size",
                str(args.batch_size),
            ]
            print(f"START GA{volume}", flush=True)
            completed = subprocess.run(command)
            if completed.returncode != 0:
                raise SystemExit(f"Failed while building GA{volume}")
            print(f"DONE GA{volume}", flush=True)
        manifest_entries.append(
            {
                "sqlite": database.name,
                "vectors": vectors.name,
                "sqlite_bytes": database.stat().st_size,
                "vector_bytes": vectors.stat().st_size,
            }
        )

    manifest = {"count": len(manifest_entries), "files": manifest_entries}
    manifest_path = output_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"MANIFEST {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
