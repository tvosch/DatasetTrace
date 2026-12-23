# Serving VM (proof of concept)

> Superseded for the public prototype by
> [deploy/research-cloud/README.md](../../deploy/research-cloud/README.md)
> (API with token and limits, HTTPS, Hugging Face Space). The steps below
> start the older setup without them: keep its port closed to the public.

Ubuntu 24.04 on SURF HPC Cloud, 16 cores / 64 GB RAM, one 100 GB volume.
The index (~40-45 GB for the Dutch HPLT 3.0 release) lives on the volume and is
served from the page cache once warm, so the volume's speed only matters for
the first queries and for indexes bigger than RAM.

## 1. Set up the VM (once)

Copy the code from Snellius (the working tree, so uncommitted changes come
along; run on a Snellius login node):

```bash
rsync -a --exclude logs --exclude .git --exclude '*.sif' \
    ~/DatasetTrace/ ubuntu@VM_HOST:DatasetTrace/
```

Then on the VM:

```bash
cd ~/DatasetTrace
lsblk                                   # find the volume, e.g. /dev/vdb
sudo bash scripts/vm/setup_vm.sh /dev/vdb /data
```

This installs Docker, formats the volume only if it is empty, mounts it at
`/data`, and prints random-read latency of the volume and the root disk.
Log out and in again for the `docker` group.

## 2. Copy the index from Snellius

From a Snellius login node (VM_HOST = the VM's address, with your ssh key):

```bash
rsync -a --info=progress2 \
    /scratch-shared/$USER/indexes/baby-hplt3-nld-release/00 \
    ubuntu@VM_HOST:/data/index/baby-hplt3-nld-release/
```

Only the shard directory (`00/`) is needed. The engine takes every
subdirectory of the index root as one shard.

## 3. Build and start

```bash
cd ~/DatasetTrace
docker compose build                     # ~10-15 min, once per code change
export INDEX_DIR=/data/index/baby-hplt3-nld-release
docker compose up -d api ui
docker compose logs -f api               # wait for the engine to load
```

`api/api_config.json` points the API at `/index` (the INDEX_DIR mount; every
subdirectory is a shard) with document metadata on, which needs `meta.fm9`
in every shard; set `"get_metadata": false` for an index without it.
The UI listens on port 7860; the API stays on 127.0.0.1:5000.

Warm the page cache once, so the first users do not pay for the volume reads:

```bash
cat /data/index/baby-hplt3-nld-release/00/* > /dev/null
```

## 4. Access

For the proof of concept, open port 7860 in the VM's security group to your
own IP only. Before opening it to everyone: a reverse proxy with TLS and rate
limits (e.g. Caddy) in front of the UI, and port 7860 closed again.
