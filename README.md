# LLM training data querying through infini-gram mini

> **Note:** I am not the author of the original infini-gram mini engine or paper.
> This repository is a personal build on top of the original
> [infini-gram mini](https://infini-gram-mini.io/code) project
> ([paper](https://arxiv.org/abs/2506.12229), [project home](https://infini-gram-mini.io/)).
> All credit for the core engine and indexing pipeline goes to
> Hao Xu, Jiacheng Liu, Yejin Choi, Noah A. Smith, and Hannaneh Hajishirzi.

What this repo adds on top of the original:

- An **Apptainer container** definition for reproducible HPC deployment (`scripts/infini_gram_mini.def`)
- **SLURM job scripts** for building the container and running indexing jobs (`scripts/`)
- A **`pyproject.toml`** for installing the package locally with pip
- A **CLI query tool** (`api/query.py`) with count / search / find subcommands and formatted output
- A **REST API server** (`api/api_server.py`) for serving an index over HTTP

---

## Repository layout

```text
infini-gram-mini/
├── infini-gram-mini/              # Upstream source code
│   ├── engine/
│   │   └── src/
│   │       ├── cpp_engine.cpp     # C++ query backend (pybind11)
│   │       ├── cpp_engine.h
│   │       ├── engine.py          # Python wrapper
│   │       └── models.py
│   └── indexing/
│       ├── cpp/
│       │   └── indexing.cpp       # Compiled to cpp_indexing (OpenMP) and cpp_indexing_seq
│       ├── rust_indexing          # Compiled Rust binary (built from third_party/suffix_array)
│       └── indexing.py            # Core prepare / build_sa_bwt logic
├── scripts/
│   ├── build_apptainer.sh         # SLURM script: builds the Apptainer image
│   ├── infini_gram_mini.def       # Apptainer container definition
│   ├── submit_index.sh            # plan job + array job for one dataset (use this)
│   ├── index_array.sh             # SLURM array task: build one shard
│   ├── test_openmp_build.sh       # SLURM: A/B check of the OpenMP FM-index builder
│   ├── index_parquet.sh           # SLURM template: single-job indexing
│   └── index_parquet_array.sh     # SLURM template: array-job indexing
├── third_party/
│   ├── nlohmann/                  # JSON header
│   ├── parallel_sdsl/             # SDSL + divsufsort (used by indexing)
│   ├── sdsl/                      # SDSL + divsufsort (used by query engine)
│   └── suffix_array/              # Rust source for rust_indexing binary
├── api/
│   ├── query.py                   # CLI query tool (count / search / find)
│   ├── api_server.py              # Flask REST API server
│   └── api_config.json            # Index config (edit this to point at your indexes)
├── pyproject.toml                 # Python package definition
```

---

## Installation

Two paths are supported: **plain Python** (compile everything natively on the host) or **Apptainer** (recommended for HPC — bundles all toolchains in one image).

---

### Option A — Python (bare metal)

Requirements: Python ≥ 3.10, GCC ≥ 11, Rust toolchain (`cargo`).

#### 1. Install Python dependencies

```bash
pip install pybind11 pyarrow numpy zstandard
```

Or install the package directly (this also records the dependencies):

```bash
pip install -e .
```

#### 2. Build the Rust suffix-array binary

```bash
cd third_party/suffix_array
cargo build --release
cp target/release/rust_indexing ../../infini-gram-mini/indexing/rust_indexing
```

#### 3. Compile the C++ indexing binary

```bash
cd infini-gram-mini/indexing
g++ -std=c++17 -O3 \
    cpp/indexing.cpp -o cpp/cpp_indexing \
    -I../../third_party/parallel_sdsl/include \
    -L../../third_party/parallel_sdsl/lib \
    -lsdsl -ldivsufsort -ldivsufsort64
```

#### 4. Compile the query engine (Python extension)

```bash
cd infini-gram-mini/engine
c++ -std=c++17 -O3 -shared -fPIC \
    $(python3 -m pybind11 --includes) \
    src/cpp_engine.cpp \
    -o src/cpp_engine$(python3-config --extension-suffix) \
    -I../../third_party/sdsl/include \
    -L../../third_party/sdsl/lib \
    -lsdsl -ldivsufsort -ldivsufsort64 -pthread
```

---

### Option B — Apptainer (recommended for HPC)

The container bundles Python 3.12, GCC, Rust, and all compiled binaries in one reproducible image (x86_64 / amd64 only). Build it once; run it on any compatible node.

#### 1. Build the image (submit as a SLURM job)

From the repo root:

```bash
sbatch scripts/build_apptainer.sh
```

The finished image is written to `$OUTPUT_PATH/infini_gram_mini.sif` (default `/projects/0/hpmlprjs/$USER/containers`).

#### 2. Run indexing

Via Python CLI:

```bash
python -m indexing.indexing \
    --data_dir /path/to/parquet_files \
    --save_dir /path/to/index_output \
    --mem 300
```

Via apptainer:

```bash
apptainer run --bind /gpfs /path/to/infini_gram_mini.sif \
    --data_dir /path/to/parquet_files \
    --save_dir /path/to/index_output \
    --mem 300
# equivalent: apptainer exec <sif> python3 -m indexing.indexing ...
```

Or submit via SLURM (see "On Snellius" below):

```bash
scripts/submit_index.sh NAME /path/to/data NUM_SHARDS   # plan job + array job
```

#### 3. Query inside the container

Bind-mount the repo so the container can read your config and index:

```bash
apptainer exec \
    --bind /path/to/infini-gram-mini:/repo \
    --bind /path/to/index:/index \
    /path/to/infini_gram_mini.sif \
    python3 /repo/api/query.py \
        --config /repo/api/api_config.json \
        count "natural language processing"
```

---

## Querying an existing index

### 1. Edit the index config

`api/api_config.json` is a JSON array where each entry describes one named index.

`index_dirs` accepts two forms:
- **A root directory string** — all immediate subdirectories are loaded as shards (sorted). Convenient when the indexing job produces `save_dir/00/`, `save_dir/01/`, etc.
- **A list of directory strings** — explicit list of shard paths, loaded in the given order.

```json
[
    {
        "name": "my_index",
        "index_dirs": "/path/to/index",
        "load_to_ram": false,
        "get_metadata": true
    }
]
```

Or with an explicit shard list:

```json
[
    {
        "name": "my_index",
        "index_dirs": ["/path/to/index/00", "/path/to/index/01"],
        "load_to_ram": false,
        "get_metadata": true
    }
]
```

### 2. Query via CLI

`api/query.py` loads the engine directly — no server needed:

```bash
cd api

# Count occurrences
python query.py --config api_config.json count "natural language processing"
# Count:   83,470
# Latency: 12.3 ms

# Search and retrieve matching document contexts (query highlighted in output)
python query.py --config api_config.json search "transformer model"

# Target a specific named index
python query.py --config api_config.json --index my_index count "BERT"

# Customise result count and context window
python query.py --config api_config.json search "GPT" --max_results 5 --max_ctx_len 300

# Raw suffix-array intervals per shard
python query.py --config api_config.json find "natural language processing"
```

### 3. Query via Apptainer (no local install needed)

`api/query_apptainer.py` wraps the container invocation so you don't have to write the `apptainer exec` command yourself.
Point it at your `.sif` image and index directory and it handles the bind-mounts automatically.

```bash
# Count occurrences
python api/query_apptainer.py count \
    --sif /projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif \
    --index-dir /path/to/index \
    --query "natural language processing"

# Search and retrieve matching document contexts
python api/query_apptainer.py search \
    --sif /projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif \
    --index-dir /path/to/index \
    --query "natural language processing" \
    --max-results 5 \
    --max-ctx-len 300
```

### 4. (Optional) REST API server

Start the server:

```bash
cd api
python api_server.py --config api_config.json --port 5000
```

Then query it from any client:

```bash
# via query.py
python query.py --api_url http://localhost:5000 count "natural language processing"

# via curl
curl -s http://localhost:5000/query \
     -H "Content-Type: application/json" \
     -d '{"index": "my_index", "query_type": "count", "query": "natural language processing"}'
```

### 4. (Optional) Raw Python API

`index_dirs` accepts a root directory (auto-discovers sorted subdirs) or an explicit list of shard paths:

```python
from engine.src import InfiniGramMiniEngine

# Option A: single root directory — loads all subdirectories as shards
engine = InfiniGramMiniEngine(
    index_dirs="/path/to/index",
    load_to_ram=False,
    get_metadata=True,
)

# Option B: explicit list of shard directories
engine = InfiniGramMiniEngine(
    index_dirs=["/path/to/index/00", "/path/to/index/01"],
    load_to_ram=False,
    get_metadata=True,
)

engine.count("natural language processing")
# {'count': 83470}

engine.find("natural language processing")
# {'cnt': 83470, 'segment_by_shard': [[442381579355, 442381620985], ...]}

engine.get_doc_by_rank(s=0, rank=442381579355, needle_len=27, max_ctx_len=200)
# {'doc_ix': ..., 'text': '...', 'metadata': {...}}
```

---

## Indexing a new dataset

Supported input formats: `.parquet` (with `text` column), `.jsonl`, `.json.gz`, `.jsonl.gz`, `.zst`.
Other files are not indexed; the log names each one.

```bash
python -m indexing.indexing \
    --data_dir /path/to/data \
    --save_dir /path/to/index_output \
    --mem 300
```

The script picks the few-files or many-files prepare path by file count and writes one
index shard per entry in `save_dir/00/`, `save_dir/01/`, etc. Each shard holds
`data.fm9`, `data_offset`, `meta.fm9`, `meta_offset` and a `manifest.json` that records
the input slices, metadata settings, builder binary, step timings and file sizes.

### On Snellius: plan once, then one array task per shard

```bash
sbatch scripts/build_apptainer.sh            # once; image -> /projects/0/hpmlprjs/$USER/containers/

scripts/submit_index.sh hplt3-nld /projects/0/hpmlprjs/$USER/datasets/nld_Latn 26 \
    --drop_meta_keys xml seg_langs           # DRY=1 prints the sbatch commands only
```

`submit_index.sh` runs a dry run for the exact shard count, submits one plan job that counts
lines once and writes `INDEX_ROOT/NAME/shards.json`, then submits `scripts/index_array.sh`
as an array that depends on it. Each task builds on node-local NVMe and copies the finished
shard to `/projects/0/hpmlprjs/$USER/indexes/NAME/NN/` (renamed into place only when complete).
Do not write final indexes to `/scratch-shared`: it is purged after 14 days without changes.

Pass `--source_root` with the root of the collection (e.g. `.../openeurollm/baby`). Results then name
their source as `hplt-3.0/release/nld_Latn/shard_0000.jsonl.zst`; without it only the file name is
stored, which is the same for every language, and it cannot be changed after the build.

A shard is complete when its `manifest.json` exists. Before writing it, the build searches the new
shard for 200 random passages of its own input and stops on any wrong answer (`self_check` in the
manifest; `null` means the query engine was not available and nothing was checked). A build that was
killed continues after its last finished step. A shard directory with index files but no
`manifest.json` stops the build; it is never deleted. `scripts/test_build.py` compares small builds of
difficult data with a plain text scan; run it after changing the indexer or the engine.

### Tuning `--num_shards`

`--num_shards N` sets a **target size per shard** (`total_input_size / N`), not the exact
shard count. Files larger than half the target are cut into equal line-count pieces of at most
`target / 2`; pieces are packed in file order and a shard closes once it reaches the target,
so shards land between 1.0x and 1.5x the target and the count is at most N.

`--dry_run` prints the exact count from file sizes only (it uses the same packing as the plan):

```bash
python -m indexing.indexing --data_dir /path/to/data --num_shards 26 --dry_run
# -> 20
```

`--plan_only` counts lines (in parallel, binary newline counting) for files that get split and
writes the plan; `--plan_file` points every task at the same plan. A plan made for other input
files or another `--num_shards` is refused; delete it to re-plan.

**Memory sizing:** keep corpus text per shard at or below about 50 GB on 336 GiB genoa nodes
(HPLT2 shards of 40-48 GB built fine with `--mem 300`). For HPLT3 `.zst`, text is about 3x the
compressed size once `xml` is dropped, so target 12-16 GB of compressed input per shard
(`--num_shards 26` for the 270 GB Dutch set).

### Metadata fields

Every non-text field is stored as metadata and gets its own FM-index (`meta.fm9`), so large
fields cost build time and disk. Use `--meta_keys k1 k2 ...` to keep only some fields, or
`--drop_meta_keys k1 k2 ...` to remove some. HPLT3's `xml` field is larger than the text itself:
always drop it (`--drop_meta_keys xml seg_langs`).

### FM-index builder threads

The container ships two builders: `cpp/cpp_indexing` (OpenMP, uses `--cpus` threads) and
`cpp/cpp_indexing_seq` (sequential reference). Select one with `INFINIGRAM_CPP_INDEXING=/path`.
`sbatch scripts/test_openmp_build.sh` builds one file with both and checks the outputs match.

### Serving from disk (mmap)

With `load_to_ram=False` the engine memory-maps the index and marks the mappings
`MADV_RANDOM`, so a page fault reads only that page instead of up to `read_ahead_kb`
(4 MB on Snellius) around it. This matters once the index is bigger than the page cache: in
`scripts/bench/serve_bench.sh lowmem` (205 GB index, 24 GB memory) it raised throughput from
under 1 to 90-230 count queries/s. `INFINIGRAM_MADVISE=normal` restores the kernel default.
Serve from local disk: the same query from GPFS took 30 s. Benchmark with
`scripts/bench/serve_bench.sh` (see `CHANGELOG.md`).

### FM-index sampling

`data.fm9` / `meta.fm9` keep one suffix-array sample per 64 rows (locate) and one inverse sample per
128 text positions (extract): `FM_SA_DENS` / `FM_ISA_DENS` in `indexing/cpp/indexing.cpp` and
`engine/src/cpp_engine.h`. Builder and engine must agree; the engine refuses an index built with
other values, and `manifest.json` records them (`fm_sampling`). Indexes from before 2026-12-04 are
32/64 and must be rebuilt. `scripts/test_sampling.sh` measures size and speed for other values.

### Suffix-array repair (step 2.4)

`rust_indexing` sorts suffixes by their first 1,000 bytes only, so suffixes that share more
(repeated boilerplate, duplicated documents; 2-10% of rows in HPLT3) came out in arbitrary
order, and the FM-index returned wrong text for them. Step 2.4 runs `cpp/sa_repair`, which
puts those rows in full suffix order and fixes their BWT bytes in place. It sorts about 1 in 128
text positions (anchors) and looks up the order of all other rows from them, so long repeats cost
little extra time. At the end it checks every row, and stops the build if the order is still wrong. It
is logged as `2.4 sa_repair`; its counts and timings are saved in `manifest.json` under
`sa_repair`. It uses every core the job may use, not just `--cpus`: 14 min for 61 GB of chat logs,
26 min for 121 GB of MegaMath and 24 min for the biggest shard so far (159 GB), on 192 cores. `scripts/bench/test_sa_repair.py`
tests it on small texts. `scripts/bench/profile_sa_repair.sh` profiles it on one shard. Indexes built
before this step (all builds up to 2026-12-04) have the problem; rebuild them.
`INFINIGRAM_SA_REPAIR=/path` selects another binary; `INFINIGRAM_SA_REPAIR=off` skips the step
(tests only). `scripts/bench/check_sa.cpp` proves a suffix array and BWT are exact.

If you hit "too many open files": pass `--ulimit 1048576` (capped at the hard limit).

---

## Citation

If you use infini-gram mini, please cite the original paper:

```bibtex
@misc{xu2025infinigramminiexactngram,
  title={Infini-gram mini: Exact n-gram Search at the Internet Scale with FM-Index},
  author={Hao Xu and Jiacheng Liu and Yejin Choi and Noah A. Smith and Hannaneh Hajishirzi},
  year={2025},
  eprint={2506.12229},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2506.12229},
}
```
