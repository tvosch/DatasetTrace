"""
infini-gram-mini Gradio UI.

Connects to the API server and provides one search box: how often a text
occurs (in total and per dataset), and random examples of where.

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
    MAX_CTX_LEN     longest context asked from the API, bytes; the slider goes
                    to half of it, in characters (default 1000)
    UI_NOTE         markdown shown under the title
"""

from __future__ import annotations

import argparse
import collections
import html as _html
import inspect
import ipaddress
import json
import os
import re
import threading
import time

try:
    import spaces  # only on Hugging Face ZeroGPU Spaces
except ImportError:
    spaces = None

import gradio as gr
import requests

if spaces is not None:

    @spaces.GPU
    def _unused_gpu():
        """Never called: ZeroGPU Spaces do not start without a GPU function."""


API_TOKEN = os.environ.get("API_TOKEN", "")
RATE_PER_MIN = int(os.environ.get("RATE_PER_MIN", 20))
CONCURRENCY = int(os.environ.get("CONCURRENCY", 4))
QUEUE_SIZE = int(os.environ.get("QUEUE_SIZE", 32))
MAX_RESULTS = int(os.environ.get("MAX_RESULTS", 20))
MAX_CTX_LEN = int(os.environ.get("MAX_CTX_LEN", 1000))
UI_NOTE = os.environ.get(
    "UI_NOTE",
    "_Prototype: covers a sample of the collection (about 181 million "
    "documents), so no match here does not mean the text is absent from the "
    "full pretraining data. Our server does not store query text._",
)

TITLE = "OpenEuroLLM pretraining data search"
INTRO = """
Check whether a piece of text occurs word for word in the data used to pretrain
[Prelude 9B](https://huggingface.co/openeurollm/prelude-base), the open
European language model by [OpenEuroLLM](https://openeurollm.eu/).
[About the pretraining data](https://github.com/OpenEuroLLM/training-data-collection/blob/main/baby/README.md)

**What can I search for?** A name, a phrase, a sentence or a line of code, in
any language. Matching is exact, including spaces and punctuation, and parts of
words match too.
"""
FOOTER = (
    "Built on [infini-gram mini](https://infini-gram-mini.io/). Personal data "
    "was masked in the pretraining data before indexing."
)
# Plain system fonts: nothing to download, and every script looks the same.
FONT = ["system-ui", "-apple-system", "Segoe UI", "Roboto", "Arial", "sans-serif"]
CSS = "#datasets .wrap { flex-direction: column; align-items: stretch; }"
EXAMPLES = [
    "in de afgelopen jaren",
    "the United States",
    "της Ελλάδας",
    "в Україні",
    "en el año",
    "def __init__(self",
]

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
    # Rightmost public address: entries further left can be made up by the
    # visitor, private ones are Hugging Face's own proxies.
    for ip in reversed(request.headers.get("x-forwarded-for", "").split(",")):
        try:
            if ipaddress.ip_address(ip.strip()).is_global:
                return ip.strip()
        except ValueError:
            pass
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
        return {"error": "The search server is not reachable right now."}, 503
    except Exception as exc:
        # Log only: the message can contain the backend address.
        print(f"Query failed: {exc}")
        return {"error": "The search server gave an unexpected answer."}, 500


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
    "font-family:monospace; font-size:13px; line-height:1.6; background:#fafafa; overflow-wrap:anywhere;"
)
_META_STYLE = "color:#666; font-size:11px; margin-bottom:6px; word-break:break-all;"
# Set on the text itself: Gradio's dark mode overrides an inherited colour.
_TEXT_STYLE = "color:#222;"
_MARK_STYLE = "background:#ffe066; color:#222; padding:0 2px; border-radius:3px;"


def _source(meta) -> str:
    """Where a document came from: its URL, or repository and file for code.

    Shown as plain text, not a link: the pages are unchecked web crawl data.
    """
    if not isinstance(meta, dict):
        return ""
    inner = meta.get("metadata")
    m = {**meta, **inner} if isinstance(inner, dict) else meta
    if m.get("max_stars_repo_name"):
        return f"{m['max_stars_repo_name']}: {m.get('max_stars_repo_path', '')}"
    return str(m.get("url") or m.get("u") or m.get("source") or "")


def _render_doc(doc: dict, query: str) -> str:
    """Render a single DocResponse as an HTML card with highlighted matches."""
    if "error" in doc:
        msg = _html.escape(doc["error"])
        return f'<div style="{_CARD_STYLE} border-color:#f88;"><em>{msg}</em></div>'

    # Metadata line (source path + any other fields)
    meta_raw = doc.get("metadata", "")
    try:
        meta_obj = json.loads(meta_raw) if isinstance(meta_raw, str) else meta_raw
        meta_str = _html.escape(_source(meta_obj) or str(meta_raw))
        if doc.get("dataset"):
            meta_str = f"<strong style='color:#222;'>{_html.escape(doc['dataset'])}</strong> · {meta_str}"
    except Exception:
        meta_str = _html.escape(str(meta_raw))

    # Build highlighted text from pre-computed spans (if present), else plain text.
    spans = doc.get("spans") or [(doc.get("text", ""), None)]
    parts: list[str] = []
    for fragment, label in spans:
        if label is None:  # at most one blank line in a row
            fragment = re.sub(r"\n\s*\n", "\n\n", fragment)
        escaped = _html.escape(fragment).replace("\n", "<br>")
        if label is not None:
            parts.append(f'<mark style="{_MARK_STYLE}">{escaped}</mark>')
        else:
            parts.append(escaped)

    text_html = "".join(parts)
    return (
        f'<div style="{_CARD_STYLE}">'
        f'<div style="{_META_STYLE}">{meta_str}</div>'
        f'<div style="{_TEXT_STYLE}">{text_html}</div>'
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Tab implementations
# ---------------------------------------------------------------------------


def _summary(data: dict, shown: int) -> str:
    """Total count, and the count per dataset if more than one was searched."""
    count = data["count"]
    if not count:
        return (
            "<p><strong>Not found.</strong> Only exact matches count: check capitals, "
            "accents, spaces and punctuation, or try a shorter piece of text.</p>"
        )
    times = "time" if count == 1 else "times"
    out = f"<p><strong style='font-size:1.3em;'>Found {count:,} {times}</strong></p>"
    by_dataset = sorted(data["by_dataset"].items(), key=lambda x: -x[1])
    if len(by_dataset) > 1:
        rows = "".join(
            f"<tr><td style='padding:3px 12px;'>{_html.escape(name)}</td>"
            f"<td style='padding:3px 12px; text-align:right;'>{n:,}</td></tr>"
            for name, n in by_dataset
        )
        out += f"<table style='width:auto; margin:8px 0;'>{rows}</table>"
    if shown < count:
        out += f"<p>{shown} random example{'s' if shown > 1 else ''}:</p>"
    return out


def run_search(
    api_url: str,
    index: str,
    query: str,
    max_results: int,
    context: int,
) -> str:
    """Count and search in one go: totals and document cards as HTML."""
    if not query.strip():
        return "<p><em>Please enter a text.</em></p>"
    if not index:
        return "<p><em>Please select a dataset.</em></p>"

    # The API counts context in bytes; Greek and Cyrillic letters take two.
    # The query tells which script to expect.
    per_char = len(query.encode()) / len(query)
    data, status = _post(
        api_url,
        {
            "index": index,
            "query_type": "search",
            "query": query,
            "max_results": int(max_results),
            "max_ctx_len": min(round(context * per_char), MAX_CTX_LEN),
        },
    )
    if "error" in data:
        return f"<p><strong>Error:</strong> {_html.escape(data['error'])}</p>"

    docs = data["results"]
    return _summary(data, len(docs)) + "".join(_render_doc(doc, query) for doc in docs)


# ---------------------------------------------------------------------------
# UI layout
# ---------------------------------------------------------------------------


def build_ui(api_url: str, index_names: list[str]) -> gr.Blocks:
    """Construct the Gradio interface."""
    default_index = index_names[0] if index_names else None

    # Handlers get the request (for the per-IP limit) from Gradio.
    def search_fn(idx: str, q: str, mr: int, mc: int, request: gr.Request) -> str:
        if _rate_limited(request):
            return f"<p>{_SLOW_DOWN}</p>"
        return run_search(api_url, idx, q, mr, mc)

    def refresh_indexes():
        # The backend may have been down when the page started.
        names = _get_indexes(api_url) or index_names
        return gr.Radio(choices=names, value=names[0] if names else None)

    with gr.Blocks(title=TITLE) as demo:
        gr.Markdown(f"# {TITLE}\n{INTRO}")
        if UI_NOTE:
            gr.Markdown(UI_NOTE)

        with gr.Row():
            with gr.Column(scale=1, min_width=240):
                # Shared index selector; the backend lists "All" first
                index_dd = gr.Radio(
                    choices=index_names,
                    value=default_index,
                    label="Search in",
                    elem_id="datasets",
                )

            with gr.Column(scale=3, min_width=320):
                query = gr.Textbox(
                    label="Text to find",
                    info="Capital letters matter: “United States” and “united states” "
                    "give different results.",
                    placeholder="Type or paste text",
                )
                gr.Examples(EXAMPLES, inputs=query)
                with gr.Accordion("Options", open=False):
                    max_results = gr.Slider(
                        1, MAX_RESULTS, value=min(10, MAX_RESULTS), step=1,
                        label="Examples to show",
                    )
                    context = gr.Slider(
                        50, MAX_CTX_LEN // 2, value=min(200, MAX_CTX_LEN // 2), step=50,
                        label="Text shown before and after (characters, approximate)",
                    )
                button = gr.Button("Search", variant="primary")
                out = gr.HTML()
                for trigger in (button.click, query.submit):
                    trigger(
                        fn=search_fn,
                        inputs=[index_dd, query, max_results, context],
                        outputs=out,
                    )

        gr.Markdown(FOOTER)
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
        **_supported(
            demo.launch, theme=gr.themes.Soft(font=FONT), css=CSS, show_api=False
        ),
    )


if __name__ == "__main__":
    main()
