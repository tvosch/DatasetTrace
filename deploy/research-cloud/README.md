# Prototype backend on SURF Research Cloud (v0)

Hand-over for setting up the search backend on a Research Cloud VM, with a
Hugging Face Space as the public page. Temporary: the final service runs on a
cPouta VM with local NVMe, and only the Space's `API_URL` changes then.

```
browser ──▶ HF Space (space/, = api/ui.py) ──HTTPS + token──▶ this VM
            Caddy (HTTPS) or Cloudflare tunnel ──▶ api (gunicorn + api_server.py)
            ──▶ index baby-mix9 on /mnt/scratch (read-only, mmapped)
```

**Index:** `baby-mix9`, 9 shards, 297 GB, built only from the public,
PII-masked OpenEuroLLM baby release: HPLT 3.0 nld/ell/ukr, DCLM, StarCoder,
Nemotron-CC medium, FinePDFs spa. Never serve the HPLT3 Dutch `v2`/`big4`
indexes here: they are built from unmasked source data.

## 0. Before you start

- Ubuntu 24.04 VM, ~8 vCPUs, as much RAM as possible (the index is read from
  disk on demand; what was read once stays in RAM, so repeat queries are
  fast).
- 350 GB free on the disk for the index (`/mnt/scratch` has 710 GB free).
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

The durable copy is on LUMI-O (project 465002530). The Snellius copy in
`/scratch-shared` may be purged any day.

1. Make an access key for project 465002530 at https://auth.lumidata.eu. The
   key can read, overwrite and **delete** every bucket of the project: keep it
   off shared machines, delete it when the copy is done (step 5).
2. Configure rclone without leaving the key in the shell history:

   ```bash
   sudo apt-get install -y rclone
   read -rp "LUMI-O access key: " AK; read -rsp "LUMI-O secret key: " SK; echo
   rclone config create lumi-465002530-private s3 provider=Ceph \
       endpoint=https://lumidata.eu acl=private env_auth=false \
       access_key_id="$AK" secret_access_key="$SK" > /dev/null
   unset AK SK
   ```

3. Copy and check (297 GB; a Snellius upload took 6 min, the VM's network
   decides here):

   ```bash
   SRC=lumi-465002530-private:oellm-index-thomas/baby-test-300gb/baby-mix9
   mkdir -p /mnt/scratch/index
   rclone copy "$SRC" /mnt/scratch/index/baby-mix9 --transfers 8 --multi-thread-streams 4 -P
   rclone check "$SRC" /mnt/scratch/index/baby-mix9 --one-way
   ```

4. Expected: `00` ... `08`, each with `data.fm9`, `data_offset`, `meta.fm9`,
   `meta_offset`, `manifest.json` (45 files, 297,232,851,245 bytes:
   `du -sb /mnt/scratch/index/baby-mix9`).
5. Remove the key: `rclone config delete lumi-465002530-private`, then
   delete the key at https://auth.lumidata.eu.

Alternative without a LUMI-O key, while the Snellius copy still exists (run
on Snellius; `-L` because `baby-mix9` there is symlinks):
`rsync -aL --info=progress2 /scratch-shared/thomaso/indexes/baby-mix9/ USER@VM:/mnt/scratch/index/baby-mix9/`

## 3. Start the API

```bash
cd deploy/research-cloud
cp env.example .env && chmod 600 .env
sed -i "s/^API_TOKEN=.*/API_TOKEN=$(openssl rand -hex 32)/" .env
# check INDEX_DIR in .env (default /mnt/scratch/index/baby-mix9)
docker compose build api          # ~10-15 min, again after code changes
docker compose up -d api
docker compose logs -f api        # wait for: Loaded index "baby-mix9" (9 shard(s))
python3 smoke_test.py             # health, 401 without token, counts, one search
```

`smoke_test.py` prints each query's first and repeated time. Send those
numbers along with the disk measurement.

## 4. Make it reachable over HTTPS

The API listens on 127.0.0.1 only. Pick one way in front of it.

**a) Caddy on ports 80/443** (stable address, needs both ports free and open):

```bash
sudo ss -tlnp | grep -E ':(80|443) '     # nothing listed = free
# open 80 and 443 to everyone, as you open ports for Flower
sed -i "s/^DOMAIN=.*/DOMAIN=$(hostname -f)/" .env   # or the workspace's public name
docker compose --profile caddy up -d
python3 smoke_test.py https://$(grep ^DOMAIN= .env | cut -d= -f2)   # also from your laptop
```

**b) Cloudflare quick tunnel** (no open ports; the address changes at every
restart, so for testing only):

```bash
docker compose --profile tunnel up -d
docker compose logs tunnel | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com'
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
| stop | `docker compose --profile caddy --profile tunnel --profile ui down` |
| new token | edit `.env`, `docker compose up -d api`, update the Space secret |
| limits | `MAX_*` in `.env` (backend), `RATE_PER_MIN` etc. in the Space |

The API logs query type, length and latency per query, not the text. With a
reboot the containers come back by themselves (`restart: unless-stopped`);
if `/mnt/scratch` is wiped (e.g. after pausing the workspace), repeat step 2.
