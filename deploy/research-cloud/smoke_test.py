#!/usr/bin/env python3
"""Check a running infini-gram-mini API and time a few queries.

    python3 smoke_test.py [URL]        # default http://127.0.0.1:5000

The token comes from $API_TOKEN, else from API_TOKEN in the .env file next to
this script. Standard library only, so it runs anywhere (VM, Snellius, laptop).

Checks: /health answers; a request without the token is refused (401) when a
token is set; count and search work in every language. Each count runs twice: the first time
reads the index from disk, the second comes from RAM.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# One phrase per language/source in baby-mix9.
QUERIES = [
    "in de afgelopen jaren",  # Dutch (HPLT 3.0)
    "the United States",  # English (DCLM, Nemotron-CC)
    "def __init__(self",  # code (StarCoder)
    "της Ελλάδας",  # Greek (HPLT 3.0)
    "в Україні",  # Ukrainian (HPLT 3.0)
    "en el año",  # Spanish (FinePDFs)
]


def token() -> str:
    if os.environ.get("API_TOKEN"):
        return os.environ["API_TOKEN"]
    env = Path(__file__).with_name(".env")
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("API_TOKEN="):
                return line.split("=", 1)[1].strip().strip("\"'")
    return ""


def call(url: str, path: str, body: dict | None, tok: str) -> tuple[int, dict, float]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url + path, data=data, method="POST" if data else "GET")
    req.add_header("Content-Type", "application/json")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    dt = time.perf_counter() - t
    try:
        return status, json.loads(raw), dt
    except ValueError:
        return status, {"raw": raw[:200].decode(errors="replace")}, dt


def main() -> int:
    url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5000").rstrip("/")
    tok = token()
    ok = True

    s, body, _ = call(url, "/health", None, "")
    print(f"health: {s} {body}")
    ok &= s == 200

    if tok:
        s, _, _ = call(url, "/indexes", None, "")
        print(f"without token: {s} (want 401)")
        ok &= s == 401
    else:
        print("no API_TOKEN found: skipping the 401 check")

    s, body, _ = call(url, "/indexes", None, tok)
    names = body.get("indexes", [])
    print(f"indexes: {s} {names}")
    if s != 200 or not names:
        print("FAIL: no index")
        return 1
    index = names[0]

    print(f"\n{'query':<24} {'count':>12} {'first s':>8} {'again s':>8}")
    for q in QUERIES:
        s1, b1, t1 = call(url, "/query", {"index": index, "query_type": "count", "query": q}, tok)
        s2, _, t2 = call(url, "/query", {"index": index, "query_type": "count", "query": q}, tok)
        n = b1.get("count", b1.get("error", b1))
        print(f"{q:<24} {n!s:>12} {t1:8.2f} {t2:8.3f}")
        ok &= s1 == 200 and s2 == 200

    # Many results per language: context is cut by bytes, which must not break
    # characters of more than one byte (Greek, Ukrainian).
    print(f"\n{'search':<24} {'results':>12} {'errors':>8} {'s':>8}")
    for q in QUERIES:
        s, b, t = call(
            url, "/query",
            {"index": index, "query_type": "search", "query": q, "max_results": 20, "max_ctx_len": 101},
            tok,
        )
        docs = b.get("results", [])
        bad = sum(q not in d.get("text", "") for d in docs)
        print(f"{q:<24} {len(docs):>12} {bad:>8} {t:8.2f}")
        ok &= s == 200 and len(docs) > 0 and bad == 0

    print("\nOK" if ok else "\nFAIL (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
