"""
infini-gram-mini Gradio UI.

Connects to the API server and provides a simple web interface for:
  - Counting n-gram occurrences across indexed corpora
  - Searching for and browsing matching documents

Usage
-----
    # Start the API server first:
    python api_server.py --config api_config.json --port 5000

    # Then launch the UI:
    python ui.py --api_url http://localhost:5000 --port 7860

    # Or create a public share link (useful for demos):
    python ui.py --api_url http://localhost:5000 --share

As a Hugging Face Space (this file becomes app.py, see space/README.md), the
settings come from environment variables (Space secrets and variables):
    API_URL         backend base URL, e.g. https://igm.example.org
    API_TOKEN       sent as "Authorization: Bearer ..." (secret)
    RATE_PER_MIN    queries per minute per user IP (default 20)
    CONCURRENCY     queries sent to the backend at once (default 4)
    QUEUE_SIZE      waiting queries before new ones are refused (default 32)
    MAX_RESULTS     search results slider maximum (default 20)
    MAX_CTX_LEN     context slider maximum, bytes (default 1000)
    UI_NOTE         markdown shown under the title
"""

from __future__ import annotations

import argparse
import collections
import html as _html
import inspect
import json
import os
import threading
import time

import gradio as gr
import requests

API_TOKEN = os.environ.get("API_TOKEN", "")
RATE_PER_MIN = int(os.environ.get("RATE_PER_MIN", 20))
CONCURRENCY = int(os.environ.get("CONCURRENCY", 4))
QUEUE_SIZE = int(os.environ.get("QUEUE_SIZE", 32))
MAX_RESULTS = int(os.environ.get("MAX_RESULTS", 20))
MAX_CTX_LEN = int(os.environ.get("MAX_CTX_LEN", 1000))
UI_NOTE = os.environ.get(
    "UI_NOTE",
    "Prototype. Exact-match search: finds where a piece of text occurs "
    "verbatim in the indexed training data. Queries pass through this page "
    "and our server; the server does not store query text.",
)

# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------


def _headers() -> dict:
    return {"Authorization": f"Bearer {API_TOKEN}"} if API_TOKEN else {}


# Per-IP rate limit: timestamps of each IP's queries in the last minute.
_recent: dict[str, collections.deque] = {}
_recent_lock = threading.Lock()


def _client_ip(request) -> str:
    if request is None:
        return "local"
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return getattr(request.client, "host", None) or "unknown"


def _rate_limited(request) -> bool:
    """True if this user sent RATE_PER_MIN queries in the last 60 s."""
    if RATE_PER_MIN <= 0:
        return False
    now = time.monotonic()
    ip = _client_ip(request)
    with _recent_lock:
        q = _recent.setdefault(ip, collections.deque())
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_PER_MIN:
            return True
        q.append(now)
        if len(_recent) > 10000:  # drop idle IPs now and then
            for k in [k for k, v in _recent.items() if not v or now - v[-1] > 60]:
                del _recent[k]
    return False


_SLOW_DOWN = "Too many queries from your address; please wait a minute."


def _post(api_url: str, payload: dict, timeout: int = 60) -> tuple[dict, int]:
    """POST *payload* to the API and return (response_dict, http_status)."""
    try:
        r = requests.post(
            f"{api_url}/query", json=payload, headers=_headers(), timeout=timeout
        )
        return r.json(), r.status_code
    except requests.exceptions.Timeout:
        return {"error": "Request timed out. The server may be busy."}, 504
    except requests.exceptions.ConnectionError:
        return {"error": f"Could not connect to API server at {api_url}."}, 503
    except Exception as exc:
        return {"error": f"Unexpected error: {exc}"}, 500


def _get_indexes(api_url: str) -> list[str]:
    """Fetch the list of available index names from the API."""
    try:
        r = requests.get(f"{api_url}/indexes", headers=_headers(), timeout=10)
        return r.json().get("indexes", [])
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Result rendering
# ---------------------------------------------------------------------------

_CARD_STYLE = (
    "border:1px solid #ddd; border-radius:8px; padding:14px; margin:10px 0; "
    "font-family:monospace; font-size:13px; line-height:1.6; background:#fafafa;"
)
_META_STYLE = "color:#666; font-size:11px; margin-bottom:6px; word-break:break-all;"
_MARK_STYLE = "background:#ffe066; padding:0 2px; border-radius:3px;"


def _render_doc(doc: dict, query: str) -> str:
    """Render a single DocResponse as an HTML card with highlighted matches."""
    if "error" in doc:
        msg = _html.escape(doc["error"])
        return f'<div style="{_CARD_STYLE} border-color:#f88;"><em>{msg}</em></div>'

    # Metadata line (source path + any other fields)
    meta_raw = doc.get("metadata", "")
    try:
        meta_obj = json.loads(meta_raw) if isinstance(meta_raw, str) else meta_raw
        meta_str = _html.escape(
            meta_obj.get("source", str(meta_raw))
            if isinstance(meta_obj, dict)
            else str(meta_raw)
        )
    except Exception:
        meta_str = _html.escape(str(meta_raw))

    # Build highlighted text from pre-computed spans (if present), else plain text.
    spans = doc.get("spans") or [(doc.get("text", ""), None)]
    parts: list[str] = []
    for fragment, label in spans:
        escaped = _html.escape(fragment).replace("\n", "<br>")
        if label is not None:
            parts.append(f'<mark style="{_MARK_STYLE}">{escaped}</mark>')
        else:
            parts.append(escaped)

    text_html = "".join(parts)
    return (
        f'<div style="{_CARD_STYLE}">'
        f'<div style="{_META_STYLE}">{meta_str}</div>'
        f"<div>{text_html}</div>"
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Tab implementations
# ---------------------------------------------------------------------------


def run_count(api_url: str, index: str, query: str) -> str:
    """Count tab: return markdown-formatted count result."""
    if not query.strip():
        return "_Please enter a query._"
    if not index:
        return "_Please select an index._"

    data, status = _post(
        api_url, {"index": index, "query_type": "count", "query": query}
    )
    if "error" in data:
        return f"**Error:** {data['error']}"

    count = data.get("count", 0)
    latency = data.get("latency", 0)
    return f"**{count:,}** occurrence(s)  \n_Latency: {latency:.1f} ms_"


def run_search(
    api_url: str,
    index: str,
    query: str,
    max_results: int,
    max_ctx_len: int,
) -> str:
    """Search tab: return HTML-formatted document cards."""
    if not query.strip():
        return "<p><em>Please enter a query.</em></p>"
    if not index:
        return "<p><em>Please select an index.</em></p>"

    data, status = _post(
        api_url,
        {
            "index": index,
            "query_type": "search",
            "query": query,
            "max_results": int(max_results),
            "max_ctx_len": int(max_ctx_len),
        },
    )

    if "error" in data:
        return f"<p><strong>Error:</strong> {_html.escape(data['error'])}</p>"

    docs = data.get("results", [])
    if not docs:
        return "<p><em>No results found.</em></p>"

    latency = data.get("latency", 0)
    header = f"<p style='color:#666; font-size:12px;'>Showing {len(docs)} result(s) — {latency:.1f} ms</p>"
    cards = "".join(_render_doc(doc, query) for doc in docs)
    return header + cards


def run_find(api_url: str, index: str, query: str) -> str:
    """Find tab: return raw suffix-array interval JSON (advanced / debugging view)."""
    if not query.strip():
        return "_Please enter a query._"
    if not index:
        return "_Please select an index._"

    data, _ = _post(api_url, {"index": index, "query_type": "find", "query": query})
    if "error" in data:
        return f"**Error:** {data['error']}"

    cnt = data.get("cnt", 0)
    segments = data.get("segment_by_shard", [])
    latency = data.get("latency", 0)

    lines = [f"**Total occurrences:** {cnt:,}  \n_Latency: {latency:.1f} ms_\n"]
    for i, (lo, hi) in enumerate(segments):
        lines.append(f"- Shard {i}: [{lo:,}, {hi:,})  (count: {hi - lo:,})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# UI layout
# ---------------------------------------------------------------------------


def build_ui(api_url: str, index_names: list[str]) -> gr.Blocks:
    """Construct the Gradio interface."""
    default_index = index_names[0] if index_names else None

    # Handlers get the request (for the per-IP limit) from Gradio.
    def count_fn(idx: str, q: str, request: gr.Request) -> str:
        if _rate_limited(request):
            return _SLOW_DOWN
        return run_count(api_url, idx, q)

    def search_fn(idx: str, q: str, mr: int, mc: int, request: gr.Request) -> str:
        if _rate_limited(request):
            return f"<p>{_SLOW_DOWN}</p>"
        return run_search(api_url, idx, q, mr, mc)

    def find_fn(idx: str, q: str, request: gr.Request) -> str:
        if _rate_limited(request):
            return _SLOW_DOWN
        return run_find(api_url, idx, q)

    def refresh_indexes():
        # The backend may have been down when the page started.
        names = _get_indexes(api_url) or index_names
        return gr.Dropdown(choices=names, value=names[0] if names else None)

    with gr.Blocks(title="infini-gram-mini") as demo:
        gr.Markdown(
            "# infini-gram-mini\n"
            "Exact n-gram search over large text corpora via FM-index."
        )
        if UI_NOTE:
            gr.Markdown(UI_NOTE)

        # Shared index selector at the top
        index_dd = gr.Dropdown(
            choices=index_names,
            value=default_index,
            label="Index",
            info="Select the corpus to search.",
        )

        # ---- Count tab ----
        with gr.Tab("Count"):
            gr.Markdown("Count how many times a query string appears in the corpus.")
            q_count = gr.Textbox(
                label="Query", placeholder="natural language processing"
            )
            btn_count = gr.Button("Count", variant="primary")
            out_count = gr.Markdown()
            for trigger in (btn_count.click, q_count.submit):
                trigger(fn=count_fn, inputs=[index_dd, q_count], outputs=out_count)

        # ---- Search tab ----
        with gr.Tab("Search"):
            gr.Markdown(
                "Search for a query string and browse matching document contexts."
            )
            q_search = gr.Textbox(label="Query", placeholder="transformer model")
            with gr.Row():
                max_results = gr.Slider(
                    1, MAX_RESULTS, value=min(10, MAX_RESULTS), step=1,
                    label="Max results",
                )
                max_ctx_len = gr.Slider(
                    50, MAX_CTX_LEN, value=min(200, MAX_CTX_LEN), step=50,
                    label="Context (bytes)",
                )
            btn_search = gr.Button("Search", variant="primary")
            out_search = gr.HTML()
            for trigger in (btn_search.click, q_search.submit):
                trigger(
                    fn=search_fn,
                    inputs=[index_dd, q_search, max_results, max_ctx_len],
                    outputs=out_search,
                )

        # ---- Find (advanced) tab ----
        with gr.Tab("Find (advanced)"):
            gr.Markdown(
                "Return the raw suffix-array intervals per shard.  \n"
                "Useful for debugging or building custom result retrieval."
            )
            q_find = gr.Textbox(label="Query", placeholder="large language models")
            btn_find = gr.Button("Find", variant="primary")
            out_find = gr.Markdown()
            for trigger in (btn_find.click, q_find.submit):
                trigger(fn=find_fn, inputs=[index_dd, q_find], outputs=out_find)

        demo.load(fn=refresh_indexes, outputs=index_dd)

    return demo


def _supported(fn, **kwargs) -> dict:
    """The keyword arguments *fn* accepts (Gradio versions differ)."""
    params = inspect.signature(fn).parameters
    return {k: v for k, v in kwargs.items() if k in params}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch the infini-gram-mini Gradio UI.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--api_url",
        default=os.environ.get("API_URL", "http://localhost:5000"),
        help="Base URL of the running API server (env API_URL).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", 7860)),
        help="Local port to serve the Gradio app on.",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link (useful for demos).",
    )
    args = parser.parse_args()
    api_url = args.api_url.rstrip("/")

    print(f"Fetching index list from {api_url} …")
    index_names = _get_indexes(api_url)
    if not index_names:
        print("Warning: no indexes found. The API server may not be running yet.")

    demo = build_ui(api_url, index_names)
    # Queue: at most CONCURRENCY queries reach the backend at once, at most
    # QUEUE_SIZE wait. api_open=False closes Gradio's own programmatic API.
    demo.queue(
        **_supported(
            demo.queue,
            default_concurrency_limit=CONCURRENCY,
            max_size=QUEUE_SIZE,
            api_open=False,
        )
    )
    share = args.share or os.environ.get("GRADIO_SHARE", "0") == "1"
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=share,
        **_supported(demo.launch, theme=gr.themes.Soft(), show_api=False),
    )


if __name__ == "__main__":
    main()
