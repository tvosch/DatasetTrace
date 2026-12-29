# Prototype backend on SURF Research Cloud (v0)

Hand-over for setting up the search backend on a Research Cloud VM, with a
Hugging Face Space as the public page. Temporary: the final service runs on a
cPouta VM with local NVMe, and only the Space's `API_URL` changes then.

```
browser ──▶ HF Space (space/, = api/ui.py) ──HTTPS + token──▶ this VM
            Caddy (HTTPS) ──▶ api (gunicorn + api_server.py)
            ──▶ index hplt-4.0 on /mnt/scratch (read-only, mmapped)
```

**Index:** HPLT 4.0 English, Dutch, Czech and Swedish from `flag-mix-v1`, 28
shards, 1.27 TB, about 736 million documents. Built only from the public,
PII-masked OpenEuroLLM flag release; every HPLT 4.0 release file of these
languages is included.
Never serve the HPLT3 Dutch `v2`/`big4` indexes here: they are built from
unmasked source data. The earlier pilot index `baby-mix9` (297 GB) can still be
fetched with `download_babymix.sh`; it needs its own `api_config.json` (see git
history).

## 0. Before you start

- Ubuntu 24.04 VM, ~8 vCPUs, as much RAM as possible (the index is read from
  disk on demand; what was read once stays in RAM, so repeat queries are
  fast).
- 1.3 TB free on the disk for the index (`/mnt/scratch` has 1.4 TB).
- Docker with the compose plugin (`docker compose version`).

```bash
git clone -b deploy/research-cloud-v0 git@github.com:tvosch/DatasetTrace.git
cd DatasetTrace
```

## 1. Measure the disk (2 min)

```bash
sudo apt-get install -y fio
bash scripts/vm/disk_bench.sh /mnt/scratch
```

Look at depth 1, p50: ~100 us (local NVMe) means first-time queries of
~0.1 s per shard; ~1 ms means ~1 s per shard. Every query reads every shard,
so a slow disk makes every first-time query slow; repeats come from RAM.

If Docker is missing, `sudo bash scripts/vm/setup_vm.sh /dev/vdb /mnt/scratch`
installs it (an existing Docker is kept; the mounted disk is not touched) and
runs the same measurement.

## 2. Copy the index (from LUMI-O)

The durable copy is on LUMI-O (project 465002530). It holds the whole
`flag-mix-v1` build; this VM only has room for part of it.

```bash
bash deploy/research-cloud/download_hplt4.sh     # from the repo root
```

It downloads 1.27 TB to `/mnt/scratch/index/hplt-4.0` (140 files, one folder
per shard) and compares each file's MD5 with LUMI-O. Complete files are skipped,
so it can be run again. It asks for an access key: make one for project
465002530 at https://auth.lumidata.eu. The key can read, overwrite and
**delete** every bucket of the project. The script does not save it; delete
it at the same page when the copy is done.

## 3. Start the API

```bash
cd deploy/research-cloud
cp env.example .env && chmod 600 .env
sed -i "s/^API_TOKEN=.*/API_TOKEN=$(openssl rand -hex 32)/" .env
# check INDEX_DIR in .env (default /mnt/scratch/index/hplt-4.0)
docker compose build api          # ~10-15 min, again after code changes
docker compose up -d api
docker compose logs -f api        # wait for: Loaded index "All four languages" (28 shard(s)) and 4 languages
python3 smoke_test.py             # health, 401 without token, counts, one search
```

`smoke_test.py` prints each query's first and repeated time. Send those
numbers along with the disk measurement.

## 4. Make it reachable over HTTPS

The API listens on 127.0.0.1 only. Caddy goes in front of it and gets a
certificate by itself; it needs ports 80 and 443 free and open:

```bash
sudo ss -tlnp | grep -E ':(80|443) '     # nothing listed = free
# open 80 and 443 to everyone, as you open ports for Flower
sed -i "s/^DOMAIN=.*/DOMAIN=$(hostname -f)/" .env   # or the workspace's public name
docker compose --profile caddy up -d
python3 smoke_test.py https://$(grep ^DOMAIN= .env | cut -d= -f2)   # also from your laptop
```

To check first that an open port is reachable at all (as with Flower): open
e.g. 8080, run `python3 -m http.server 8080`, and from elsewhere
`curl -sI http://VM:8080/` should print `200 OK`. Stop it afterwards. Do not
serve the API itself on an open plain-HTTP port: the token would be readable.

## 5. Connect the Hugging Face Space

See [space/README.md](../../space/README.md): create a Gradio Space, set the
secrets `API_URL` (the HTTPS address from step 4) and `API_TOKEN` (from
`.env`), then `bash space/build.sh <space checkout>` and push.

To see the same page on the VM first:
`docker compose --profile ui up -d`, then on your laptop
`ssh -L 7860:127.0.0.1:7860 VM` and open http://localhost:7860.

## Running it

| | |
|---|---|
| status / logs | `docker compose ps`, `docker compose logs -f api` |
| update code | `git pull && docker compose build api && docker compose up -d` |
| stop | `docker compose --profile caddy --profile ui down` |
| new token | edit `.env`, `docker compose up -d api`, update the Space secret |
| limits | `MAX_*` in `.env` (backend), `RATE_PER_MIN` etc. in the Space |

The API logs query type, length and latency per query, not the text.

**After a reboot, stop or pause of the VM, `/mnt/scratch` is wiped** and the
index is gone. The API container then keeps restarting ("No indexes loaded")
until you download the index again (step 2) and run
`docker compose up -d --force-recreate api`.

## Security

- Only ports 80 and 443 (Caddy) and 22 (SSH) are open. The API listens on 127.0.0.1 and refuses
  every query without the token.
- The containers run without root or Linux capabilities, on a read-only file system, with memory
  and log size limits (`compose.yml`). The API runs as `nobody`: the index files and `api/` must be
  readable by everyone.
- Two rate limits: the Space allows 20 queries a minute per visitor, the API `RATE_PER_MIN` (600) a
  minute in total, so a leaked token cannot be used without limit. Replace a leaked token as in the
  table above.
- Restrict port 22 in the Research Cloud portal to the addresses you log in from, but keep
  Research Cloud's own management access: it logs in as `ubuntu` and `root`.
- Every member of the collaboration has an account with sudo on the VM and can read `.env`.
