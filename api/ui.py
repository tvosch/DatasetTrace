"""
infini-gram-mini Gradio UI.

Connects to the API server and provides a simple web interface for:
  - Searching a text: how often it occurs, and passages that contain it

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
    PASSAGES        passages shown per search (default 10)
    MAX_RESULTS     passages shown after "Show more" (default 20)
    CONTEXT_BYTES   text shown on each side of a match (default 300)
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
import unicodedata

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
PASSAGES = min(int(os.environ.get("PASSAGES", 10)), MAX_RESULTS)
CONTEXT_BYTES = int(os.environ.get("CONTEXT_BYTES", 300))
UI_NOTE = os.environ.get(
    "UI_NOTE",
    "_Prototype: you can now search the English, Dutch, Czech and Swedish web "
    "data from HPLT 4.0, complete per language (about 736 million documents). "
    "Many Dutch, Czech and Swedish documents are in this data up to four "
    "times, and the counts include those copies. "
    "The greyed-out datasets are coming later. Until then, no "
    "match here does not mean the text is absent from the full pretraining "
    "data. Our server does not store query text._",
)

TITLE = "OpenEuroLLM pretraining data search"
INTRO = """
Check whether a piece of text occurs word for word in the pretraining data
collected for the first flagship language models of
[OpenEuroLLM](https://openeurollm.eu/).
[About the pretraining data](https://github.com/OpenEuroLLM/training-data-collection/blob/main/flag/README.md)

**What can I search for?** A name, a phrase or a sentence. Matching is exact: capitals, spaces and punctuation count, and
parts of words match too.
"""
FOOTER = (
    "Built on [infini-gram mini](https://infini-gram-mini.io/). Personal data "
    "was masked in the searchable datasets before indexing."
)
# Plain system fonts: nothing to download, and every script looks the same.
FONT = ["system-ui", "-apple-system", "Segoe UI", "Roboto", "Arial", "sans-serif"]
CSS = """
#datasets .wrap { flex-direction: column; align-items: stretch; }
#took { align-self: center; }
#status p { margin: 0; }
/* Gradio cannot disable single choices, so grey them out here. */
#datasets label:has(input[value^="soon:"]) { opacity: 0.5; pointer-events: none;
    padding-top: 3px; padding-bottom: 3px; box-shadow: none; }
@media (max-width: 640px) {
    #datasets .wrap { flex-wrap: nowrap; max-height: 330px; overflow-y: auto; }
    #datasets label { flex-shrink: 0; }
}
"""
# Shown greyed out below the searchable datasets, which come from the backend.
# Remove a line when its index is added to the backend's api_config.json. The
# list follows the index build plan, so it says what a dataset leaves out.
COMING = [
    "HPLT 4.0, 33 more languages",
    "FinePDFs 1.0.0 (without English)",
    "FinePDFs-Edu 1.0.0",
    "FineWiki 0.0.0",
    "Nemotron-CC Opus 1.1",
    "Nemotron-CC Tower+ 0.1",
    "DCLM 1.0",
    "Nemotron-CC 1.0 (without medium quality)",
    "FinePhrase 0.0.0",
    "MixtureVitae 1.0",
    "Nemotron-MIND 0.0",
    "Nemotron Pretraining Specialized 1.0",
    "Nemotron Pretraining Specialized 1.1",
    "Common Pile StackV2 0.1",
    "Common Pile StackV2 Edu 0.1",
    "StarCoder 0.0.0",
    "SwallowCode 2.0",
    "SwallowMath 2.0",
    "FineMath 0.0.0",
    "OpenWebMath 0.0.0",
    "MegaMath 0.0.0",
    "Dolmino Mix 100B 1125",
    "FineOpus Filtered 0.4",
    "DocHPLT 3.1",
    "AgentTrove 0.0",
]
SOON = "soon:"  # marks the value of a greyed-out choice, also used in the CSS
EXAMPLES = [
    "the United States",
    "in de afgelopen jaren",
    "v posledních letech",
    "under de senaste åren",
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


CONNECT_TIMEOUT = 5  # seconds; a server that is switched off does not answer at all
STATUS_SECONDS = 20  # how often an open page checks that search is up
STATUS_MAX_AGE = 10  # seconds; less than STATUS_SECONDS, or a check can be skipped
_OFFLINE = "Search is offline right now. Please try again later."
_SLOW_DOWN = "Too many queries from your address; please wait a minute."


def _post(api_url: str, payload: dict, timeout: int = 60) -> tuple[dict, int]:
    """POST *payload* to the API and return (response_dict, http_status)."""
    try:
        r = requests.post(
            f"{api_url}/query", json=payload, headers=_headers(),
            timeout=(CONNECT_TIMEOUT, timeout),
        )
        if r.status_code in (502, 504):  # the proxy runs, the API behind it does not
            return {"error": _OFFLINE}, 503
        return r.json(), r.status_code
    except requests.exceptions.ConnectionError:  # includes a connect timeout
        return {"error": _OFFLINE}, 503
    except requests.exceptions.Timeout:
        return {"error": "Request timed out. The server may be busy."}, 504
    except Exception as exc:
        # Log only: the message can contain the backend address.
        print(f"Query failed: {exc}")
        return {"error": "The search server gave an unexpected answer."}, 500


def _get_indexes(api_url: str) -> list[str]:
    """Fetch the list of available index names from the API ([] if it is down)."""
    try:
        r = requests.get(
            f"{api_url}/indexes", headers=_headers(), timeout=(CONNECT_TIMEOUT, 10)
        )
        return r.json().get("indexes", []) if r.ok else []
    except Exception:
        return []


# Last answer of the backend, shared by all visitors: however many pages are
# open, it is asked at most once per STATUS_MAX_AGE.
_status: dict = {"at": None, "names": []}
_status_lock = threading.Lock()


def _live_indexes(api_url: str) -> list[str]:
    """Index names, at most STATUS_MAX_AGE old; [] means search is down."""
    with _status_lock:
        now = time.monotonic()
        if _status["at"] is None or now - _status["at"] >= STATUS_MAX_AGE:
            _status["names"] = _get_indexes(api_url)
            _status["at"] = time.monotonic()
        return _status["names"]


def _status_html(up: bool) -> str:
    color, text = (
        ("#16a34a", "Search is online") if up
        else ("#dc2626", "Search is offline. Our server is down or restarting; "
              "this page checks again by itself.")
    )
    return f'<p><span style="color:{color};">●</span> {text}</p>'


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
# Search
# ---------------------------------------------------------------------------


def _took(t0: float) -> str:
    return f"Took {time.perf_counter() - t0:.2f} s"


def _message(text: str) -> str:
    return f"<p>{_html.escape(text)}</p>"


def _clean(query: str) -> str:
    """Undo invisible differences from pasting: line breaks around the text,
    Windows line breaks, and letters stored as letter + separate accent."""
    return unicodedata.normalize("NFC", query.replace("\r\n", "\n").strip("\n"))


def _quote_hint(query: str) -> str:
    """Web text mixes straight and curly quotes; a search finds only the one typed."""
    if not re.search("['\"\u2018\u2019\u201c\u201d]", query):
        return ""
    return _message(
        "Tip: straight quotes (' \") and curly quotes (\u2019 \u201c \u201d) are different "
        "characters. Try the other kind too."
    )


def run_search(
    api_url: str,
    index: str,
    query: str,
    max_results: int,
):
    """Yield (HTML, more): first the total count, then also the passages.

    more is True if "Show more" can show further passages.
    """
    if not query.strip():
        yield _message("Please enter some text to find."), False
        return
    if not index:
        yield _message("Please select a dataset."), False
        return
    if index.startswith(SOON):
        yield _message("This dataset is not searchable yet."), False
        return

    query = _clean(query)
    hint = _quote_hint(query)
    body = {"index": index, "query": query}
    data, _ = _post(api_url, {**body, "query_type": "count"})
    if "error" in data:
        yield _message(f"Error: {data['error']}"), False
        return
    count = data.get("count", 0)
    if not count:
        yield _message("No matches found.") + hint, False
        return
    noun = "match" if count == 1 else "matches"
    total = f"<p style='font-size:18px;'><strong>{count:,}</strong> {noun}</p>" + hint
    yield total + _message("Loading passages…"), False

    data, _ = _post(
        api_url,
        {
            **body,
            "query_type": "search",
            "max_results": max_results,
            "max_ctx_len": CONTEXT_BYTES,
        },
    )
    if "error" in data:
        yield total + _message(f"Could not load passages: {data['error']}"), False
        return
    docs = data.get("results", [])
    yield (
        total
        + _message(f"Showing {len(docs):,} of {count:,}")
        + "".join(_render_doc(doc, query) for doc in docs),
        len(docs) < min(count, MAX_RESULTS),
    )


# ---------------------------------------------------------------------------
# UI layout
# ---------------------------------------------------------------------------


def _choices(index_names: list[str]) -> list[tuple[str, str]]:
    """Radio choices: the searchable datasets, then the greyed-out ones."""
    return [(n, n) for n in index_names] + [(n, SOON + n) for n in COMING]


def build_ui(api_url: str, index_names: list[str]) -> gr.Blocks:
    """Construct the Gradio interface."""
    default_index = index_names[0] if index_names else None

    # The handlers get the request (for the per-IP limit) from Gradio.
    # Outputs: result HTML, "Show more" button, time taken, and for a new
    # search the search that "Show more" belongs to. The time covers count and
    # passages including the network, not waiting in Gradio's queue.
    def search_fn(idx: str, q: str, request: gr.Request):
        if _rate_limited(request):
            yield _message(_SLOW_DOWN), gr.Button(visible=False), "", None
            return
        t0 = time.perf_counter()
        for html, more in run_search(api_url, idx, q, PASSAGES):
            yield html, gr.Button(visible=more), "", (idx, q)
        if q.strip():
            yield gr.skip(), gr.skip(), _took(t0), gr.skip()

    def more_fn(last, request: gr.Request):
        if not last or _rate_limited(request):
            gr.Warning(_SLOW_DOWN if last else "Please search again.")
            return gr.skip(), gr.skip(), gr.skip()
        t0 = time.perf_counter()
        # Only the final state, so the passages on screen stay until then.
        *_, (html, more) = run_search(api_url, *last, MAX_RESULTS)
        return html, gr.Button(visible=more), _took(t0)

    def refresh(shown, selected):
        """Status line, and the dataset list if it changed since *shown*."""
        names = _live_indexes(api_url)
        if not names or names == shown:  # down: keep the list as it is
            return _status_html(bool(names)), gr.skip(), gr.skip()
        value = selected if selected in names else names[0]
        return _status_html(True), gr.Radio(choices=_choices(names), value=value), names

    with gr.Blocks(title=TITLE) as demo:
        gr.Markdown(f"# {TITLE}\n{INTRO}")
        if UI_NOTE:
            gr.Markdown(UI_NOTE)
        status = gr.HTML(elem_id="status")
        shown_indexes = gr.State(index_names)

        with gr.Row():
            with gr.Column(scale=1, min_width=240):
                # The backend lists "All" first
                index_dd = gr.Radio(
                    choices=_choices(index_names),
                    value=default_index,
                    label="Search in",
                    info="Greyed-out datasets are coming later.",
                    elem_id="datasets",
                )

            with gr.Column(scale=3, min_width=320):
                query = gr.Textbox(
                    label="Text to find", placeholder="Type or paste text"
                )
                gr.Examples(EXAMPLES, inputs=query)
                with gr.Row():
                    button = gr.Button("Search", variant="primary", scale=5)
                    with gr.Column(scale=1, min_width=110, elem_id="took"):
                        took = gr.Markdown()
                out = gr.HTML()
                more_button = gr.Button("Show more", visible=False)
                last_search = gr.State()
                for trigger in (button.click, query.submit):
                    trigger(
                        fn=search_fn,
                        inputs=[index_dd, query],
                        outputs=[out, more_button, took, last_search],
                    )
                more_button.click(
                    fn=more_fn, inputs=last_search, outputs=[out, more_button, took]
                )

        gr.Markdown(FOOTER)
        # On opening the page, then every STATUS_SECONDS. Not through the queue,
        # so waiting searches do not hold it up.
        for event in (demo.load, gr.Timer(STATUS_SECONDS).tick):
            event(
                fn=refresh,
                inputs=[shown_indexes, index_dd],
                outputs=[status, index_dd, shown_indexes],
                queue=False,
                show_progress="hidden",
            )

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
