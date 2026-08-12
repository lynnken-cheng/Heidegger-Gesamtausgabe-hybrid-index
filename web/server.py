#!/usr/bin/env python3
"""Small local web server for the GA1–100 hybrid search index."""

from __future__ import annotations

import html
import json
import mimetypes
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs, quote, urlencode, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = ROOT / "web"
MARKDOWN_ROOT = Path(os.environ.get("HEIDEGGER_MARKDOWN_ROOT", ROOT / "data/markdown"))
MANIFEST = Path(os.environ.get("HEIDEGGER_MANIFEST", ROOT / "data/index/hybrid_full/MANIFEST.json"))
PYTHON = Path(os.environ.get("HEIDEGGER_PYTHON", sys.executable))
SEARCH_SCRIPT = ROOT / "tools/search_heidegger_hybrid_full.py"
MODEL = os.environ.get("HEIDEGGER_MODEL", "BAAI/bge-m3")
DEVICE = os.environ.get("HEIDEGGER_DEVICE", "cpu")


def json_response(handler: BaseHTTPRequestHandler, payload: object, status: int = 200) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def safe_markdown_path(name: str) -> Path | None:
    candidate_name = Path(name).name
    if candidate_name != name or not candidate_name.endswith("_paged.md"):
        return None
    candidate = (MARKDOWN_ROOT / candidate_name).resolve()
    if MARKDOWN_ROOT.resolve() not in candidate.parents or not candidate.is_file():
        return None
    return candidate


def source_page(markdown: str, anchor: str, ga_volume: str, pdf_page: str, book_page: str) -> str | None:
    path = safe_markdown_path(markdown)
    if path is None or not re.fullmatch(r"pdf-page-\d{3}", anchor):
        return None
    text = path.read_text(encoding="utf-8")
    escaped_anchor = re.escape(anchor)
    match = re.search(
        rf'<a id="{escaped_anchor}"></a>(.*?)(?=\n<a id="pdf-page-\d{{3}}"></a>|\Z)',
        text,
        flags=re.DOTALL,
    )
    if match is None:
        return None
    page_text = match.group(1).strip()
    title = f"GA{ga_volume} · PDF p. {pdf_page}"
    if book_page and book_page != "None":
        title += f" · 书内 p. {book_page}"
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <link rel="stylesheet" href="/style.css">
</head>
<body class="source-page">
  <main class="source-wrap">
    <a class="back-link" href="/">← 返回检索</a>
    <p class="eyebrow">本地可检索原文</p>
    <h1>{html.escape(title)}</h1>
    <p class="source-file">{html.escape(markdown)} · {html.escape(anchor)}</p>
    <article class="source-text">{html.escape(page_text)}</article>
  </main>
</body>
</html>"""


def run_search(payload: dict[str, object]) -> dict[str, object]:
    query = str(payload.get("query", "")).strip()
    if not query:
        raise ValueError("请输入要检索的句子或概念。")
    if len(query) > 2000:
        raise ValueError("检索句子过长，请控制在 2000 字以内。")

    mode = str(payload.get("mode", "hybrid"))
    if mode not in {"hybrid", "fts", "dense"}:
        raise ValueError("检索模式无效。")
    limit = max(1, min(int(payload.get("limit", 10)), 30))
    candidate_limit = max(10, min(int(payload.get("candidate_limit", 50)), 100))
    volumes = payload.get("volumes", [])
    if not isinstance(volumes, list):
        volumes = []
    volumes = [str(item).strip() for item in volumes if str(item).strip()]

    command = [
        str(PYTHON),
        str(SEARCH_SCRIPT),
        query,
        "--manifest",
        str(MANIFEST),
        "--mode",
        mode,
        "--limit",
        str(limit),
        "--candidate-limit",
        str(candidate_limit),
        "--device",
        DEVICE,
        "--model",
        MODEL,
    ]
    if volumes:
        command.extend(["--volumes", *volumes])
    environment = os.environ.copy()
    environment.update({"HF_HOME": str(ROOT / "models/huggingface"), "TOKENIZERS_PARALLELISM": "false"})

    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()[-1000:]
        raise RuntimeError(detail or "检索进程失败。")

    records = []
    for line in completed.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not records:
        raise RuntimeError("没有读取到检索结果。")

    settings = records[0].get("settings", {})
    results = records[1:]
    for result in results:
        params = {
            "markdown": result.get("markdown", ""),
            "anchor": result.get("anchor", ""),
            "ga": result.get("ga_volume", ""),
            "pdf_page": result.get("pdf_page", ""),
            "book_page": result.get("book_page", ""),
        }
        result["source_url"] = "/source?" + urlencode(params, quote_via=quote)
    return {"query": query, "settings": settings, "results": results}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        sys.stderr.write(f"{self.address_string()} - {format % args}\n")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            json_response(self, {"ok": True})
            return
        if parsed.path == "/source":
            query = parse_qs(parsed.query)
            rendered = source_page(
                query.get("markdown", [""])[0],
                query.get("anchor", [""])[0],
                query.get("ga", [""])[0],
                query.get("pdf_page", [""])[0],
                query.get("book_page", [""])[0],
            )
            if rendered is None:
                self.send_error(404, "找不到对应的本地页面")
                return
            body = rendered.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        relative = "index.html" if parsed.path in {"", "/"} else parsed.path.lstrip("/")
        candidate = (WEB_ROOT / relative).resolve()
        if WEB_ROOT.resolve() not in candidate.parents or not candidate.is_file():
            self.send_error(404)
            return
        body = candidate.read_bytes()
        content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/search":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            result = run_search(payload)
            json_response(self, result)
        except (ValueError, json.JSONDecodeError) as exc:
            json_response(self, {"error": str(exc)}, 400)
        except subprocess.TimeoutExpired:
            json_response(self, {"error": "检索超过 180 秒，请缩短查询或减少范围。"}, 504)
        except Exception as exc:  # Keep the browser response readable for local use.
            json_response(self, {"error": str(exc)}, 500)


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"海德格尔全集检索网页已启动: http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止。", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
