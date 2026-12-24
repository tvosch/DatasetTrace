# Hugging Face Space (public front end)

The Space is only the web page. Every query goes to our backend
(`deploy/research-cloud/`) over HTTPS with a secret token; the index never
leaves the backend. `app.py` in the Space is [api/ui.py](../api/ui.py) as is.

## Create it (once)

1. On huggingface.co: **New Space**, SDK **Gradio**, hardware **ZeroGPU**
   (free personal account; CPU basic needs a paid plan), visibility
   **Private** until tested. The page is public only if the Space is. No GPU
   is used: `api/ui.py` only has an unused GPU function so ZeroGPU starts it.
2. **Settings → Variables and secrets**:
   - secret `API_TOKEN`: the same value as `API_TOKEN` in the backend's `.env`
   - secret `API_URL`: the backend's HTTPS address, e.g.
     `https://<hostname>`. A secret, not a variable, so the address is not shown on the
     Space page.
   - optional variables: `RATE_PER_MIN` (20), `CONCURRENCY` (4),
     `QUEUE_SIZE` (32), `PASSAGES` (10), `MAX_RESULTS` (20, after
     "Show more"), `CONTEXT_BYTES` (300, each side of a match), `UI_NOTE`
3. Fill and push it:

   ```bash
   git clone https://huggingface.co/spaces/ORG/NAME ~/space   # HF token as password
   bash space/build.sh ~/space
   cd ~/space && git add -A && git commit -m "infini-gram-mini UI" && git push
   ```

The Space builds in a minute or two. Free Spaces sleep after a while without
visitors; the first visitor then waits for it to start.

## What protects what

- **Space**: at most `RATE_PER_MIN` queries per minute per visitor IP, at most
  `CONCURRENCY` queries to the backend at once and `QUEUE_SIZE` waiting;
  Gradio's own programmatic API is closed (`api_open=False`) where the Gradio
  version supports it.
  The visitor IP is the rightmost public address in `X-Forwarded-For`.
  Hugging Face does not document that header, so treat this limit as best
  effort and test it once: if two people on different networks share one
  limit, `_client_ip` in `api/ui.py` picks a proxy's address.
- **Backend**: refuses requests without the token (401), caps query length,
  results and context, runs at most `MAX_CONCURRENT` queries at once (503
  when busy), and never returns internal error text. It logs query type,
  length and latency, not the query text.
- Changing the token: new value in the backend `.env` (`docker compose up -d
  api`) and in the Space secret (the Space restarts).
