# Full index build (flag)

Builds the index of a whole collection on Snellius without shared scratch: every job
downloads its files from LUMI-O to the node's own disk, builds the shards there and copies
them back to LUMI-O.

```
LUMI-O flag-collection ──▶ fat_genoa node (5.9 TB NVMe) ──▶ LUMI-O oellm-index-thomas/NAME ──▶ VM
      25 TB zst             1 unit = 1 job = 1-5 shards          ~21 TB index
```

## Size (estimate of 2026-12-28)

| | |
|---|---|
| input | 485 files, 25 TB `.jsonl.zst`, 14 billion documents, ~69 TB of text |
| units | 285; largest download 237 GB |
| cost | ~970 `fat_genoa` node-hours, ~280,000 SBU: 5 days with 8 nodes, 2.5 days with 16 |
| index | ~21 TB (text ~20, source data and offsets ~1), give or take 15% |

Text sizes come from the first 32 MB of 50 files; node-hours from `baby-mix9` and `baby-mix7`
(14.1 per TB of text). `olmo-mix-1124` and `openthoughts-3` are on LUMI-O but struck through in the
collection's README, so they are left out (`--exclude` in `plan_units.py`).

The list comes from the bucket, not from the public `flag/manifest.json`: on 2026-12-28 that one
missed 76 of the 488 files (6 TB; most of `nemotron-cc-1.0` and everything after it).

### Only a training mix

`MIX=FILE` on the first `submit_full.sh` of a run keeps only the files of a Megatron data list
(`WEIGHT DATASET/megatron-lm/..._text_document` per line). Each file is indexed once and completely:
the weights are not used, so counts are counts in the data, not how often the model saw a text.
For the `flag` mix (built 28-30 December 2026): 452 files, 20.4 TB `.jsonl.zst`, 54.1 TB of text,
11.3 billion documents, 253 units, 425 shards, 17.9 TB of index (33% of the text), 835 node-hours,
~240,000 SBU, 34 hours with 32 to 40 nodes.

`ALSO=NAME=FILE` names a second mix. Its files get units, and so shards, of their own, marked
`"also": ["NAME"]` in `units.json`, which is copied next to the shards. For `flag` with the files
that `baby` (Prelude 9B) used in its annealing phase:

```bash
MIX=runs/flag-mix.txt ALSO=baby=runs/flag-baby-intersection.txt DRY=1 \
  bash scripts/full/submit_full.sh flag-mix
```

Small files of one dataset share a shard, so a shard can hold several languages, and a count covers the
whole shard. For exact counts per language, add `"by_folder": true` to those lines of
`runs/NAME/units.json` before the units start: every folder then gets shards of its own.

`DEST=REMOTE:PATH` on the first call goes on with the shards of an earlier run (only for units with
the same name and the same files). `INFINIGRAM_SA_REPAIR=/path` copies a newer `sa_repair` than the
container's into the run.

## Before the first run

1. The container must survive the whole build, and `/scratch-shared` is purged after 14 days. Put it
   in the project space (0.7 GB), and set the same variable for every `submit_full.sh` of a new run:

   ```bash
   export IGM_NATIVE=/projects/0/hpmlprjs/$USER/containers/igm_native
   bash scripts/make_native_rootfs.sh "" "$IGM_NATIVE"
   ```

2. Room for ~21 TB in LUMI-O project 465002530, and an SBU budget that does not end during the build.
3. `rclone lsd lumi-465002530-private:` works.

## Run

```bash
DRY=1 bash scripts/full/submit_full.sh flag-v1                              # plan, no jobs
ONLY='^(finewiki|starcoder)' bash scripts/full/submit_full.sh flag-v1       # small trial
MAX_PARALLEL=16 bash scripts/full/submit_full.sh flag-v1                    # everything left
```

The first call makes `runs/flag-v1/` with the list of units, the settings and a copy of the code;
later calls use those, so changing the repository does not change a build that has started. For
other settings or a new list of files, use a new name.

Submit again after failures: finished units are not submitted, and a unit that stopped halfway
skips the shards that are on LUMI-O.

```bash
squeue -n full-flag-v1
grep -L "^.* unit .* done$" runs/flag-v1/logs/*.out        # not finished (or still running)
rclone lsf lumi-465002530-private:oellm-index-thomas/flag-v1/done | wc -l
```

## Checks

- md5 of every downloaded file against the one stored on LUMI-O.
- Each shard searches 200 passages of its own text before it is copied; the job stops if one is
  wrong or if the check could not run.
- `rclone check` after the copy; `manifest.json` is copied last, so a shard with a manifest is
  complete.

## Smaller copy: fewer samples

`thin_shards.sh` copies a finished index to a new folder with SA/ISA sampling 256/256 instead of
64/128. That needs no rebuild: the extra samples are left out and the rest is copied byte for byte.
`flag-mix-v1` goes from 17.9 TB to about 13.8 TB (estimate from one shard).

```bash
DRY=1 bash scripts/full/thin_shards.sh                 # plan, no jobs
ONLY='^finewiki' bash scripts/full/thin_shards.sh      # small trial
bash scripts/full/thin_shards.sh                       # everything left; again = continue
STATUS=1 bash scripts/full/thin_shards.sh              # how far it is
```

- Reads `flag-mix-v1` and writes `flag-mix-v1-256` on LUMI-O (`SRC`, `DEST`); room for both is needed.
  Deletes nothing there.
- 8 jobs of 1/4 `genoa` node with a local disk (`TASKS`, `CPUS`), 3 shards at once each (`PAR`).
- Every shard is compared with the original (each byte and each kept sample) before the upload, then
  `rclone check`. `manifest.json` is copied last and records `thinned_from`.
- Uses the login node's `g++` (`CXX` for another one), not the container.
- **The engine must match.** Compile `cpp_engine.cpp` with `-DFM_SA_DENS=256 -DFM_ISA_DENS=256` to serve
  the copy. An engine with the other setting refuses to load it, so one server cannot mix both kinds.

## On the VM

```bash
rclone copy lumi-465002530-private:oellm-index-thomas/flag-v1/shards /data/flag-v1 --transfers 8 -P
rclone check lumi-465002530-private:oellm-index-thomas/flag-v1/shards /data/flag-v1 --one-way
```

`/data/flag-v1` is then the `index_dirs` of the API; it can be served before all units
are done, as long as every shard directory in it has its `manifest.json`. Without configured names the API calls each dataset by its
path, e.g. `hplt-4.0/release/clean/nld_Latn`.
