#!/usr/bin/env python3
"""Resume full-corpus hybrid indexing one GA volume at a time.

Each volume has independent SQLite/NPY outputs and a JSON status record. A
completed volume is skipped on rerun; failed volumes remain retryable.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("source_database", type=Path)
    p.add_argument("output_dir", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--venv-python", type=Path, required=True)
    p.add_argument("--hf-home", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "mps", "auto"), default="cpu")
    p.add_argument("--volumes", nargs="+", required=True)
    args = p.parse_args()
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    builder = Path(__file__).with_name("build_heidegger_hybrid_index.py").resolve()
    env = {"HF_HOME": str(args.hf_home.resolve()),
           "TOKENIZERS_PARALLELISM": "false",
           "PATH": str(args.venv_python.resolve().parent) + ":" + __import__("os").environ.get("PATH", "")}
    import os
    child_env = os.environ.copy(); child_env.update(env)
    # Ensure the child really uses the BGE-M3 environment.  This guards
    # against a stale/relative interpreter path when the runner is resumed
    # from another working directory.
    requested_python = args.venv_python.resolve()
    probe = subprocess.run(
        [str(requested_python), "-c", "import sentence_transformers"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=child_env,
    )
    python_exe = requested_python if probe.returncode == 0 else Path(sys.executable).resolve()
    if python_exe != requested_python:
        print(f"WARN requested interpreter unavailable; using {python_exe}", flush=True)
    for volume in args.volumes:
        db = out / f"heidegger_hybrid_ga{volume}_ed1.sqlite"
        vec = out / f"heidegger_hybrid_ga{volume}_ed1.npy"
        record = status.get(volume, {})
        if record.get("state") == "completed" and db.exists() and vec.exists():
            print(f"SKIP GA{volume} completed", flush=True); continue
        record.update({"state": "running", "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        status[volume] = record; status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
        cmd = [str(python_exe), str(builder), str(args.source_database.resolve()),
               str(db), str(vec), "--volumes", volume, "--model", str(args.model.resolve()),
               "--device", args.device, "--batch-size", str(args.batch_size)]
        log = out / f"GA{volume}.log"
        print(f"START GA{volume} -> {log}", flush=True)
        with log.open("a", encoding="utf-8") as handle:
            result = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, env=child_env)
        if result.returncode == 0:
            record.update({"state": "completed", "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "database": str(db), "vectors": str(vec)})
        else:
            record.update({"state": "failed", "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "returncode": result.returncode})
        status[volume] = record; status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
        if result.returncode != 0:
            print(f"FAILED GA{volume}; continue with next volume", flush=True)
        else:
            print(f"DONE GA{volume}", flush=True)
    print(f"STATUS {status_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
