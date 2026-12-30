# Changelog

Changes to this repo's indexing and query tooling. IDs such as I1 or Q1 refer to
the audit of December 2026 ("DatasetTrace audit: indexing, querying & search").

## [Unreleased] — Phase 1: before re-indexing (2026-12-03)

Goal: make the HPLT3 Dutch build (289 GB `.zst`, 646 GB of text) faster
and safer than the March 2026 HPLT2 build, which took about 2 h 20 min per
48 GB shard. The HPLT2 index was later lost when `/scratch-shared` was purged.

### Added
- `scripts/submit_index.sh NAME DATA_DIR NUM_SHARDS [args]`: runs a dry run,
  submits one plan job, then an array job (`afterok` on the plan) with exactly
  one task per shard. `DRY=1` prints the `sbatch` commands without submitting.
- `scripts/index_array.sh`: array task that builds one shard on node-local NVMe
  and copies `data.fm9`, `data_offset`, `meta.fm9`, `meta_offset` and
  `manifest.json` to `/projects/0/hpmlprjs/$USER/indexes/NAME/NN/`. The copy
  goes to `NN.partial` first and is renamed when complete; finished shards are
  skipped on resubmit.
- `scripts/test_openmp_build.sh`: A/B check for I1. Builds one file's FM-index
  with the sequential and the OpenMP builder, byte-compares `data.fm9` and
  `meta.fm9`, compares query results, and smoke-tests plan → 2 shards → manifest.
- `indexing.py --plan_only` / `--plan_file` (I2): line counts and slice ranges
  are computed once and saved as `shards.json`; array tasks load it instead of
  each decompressing the whole corpus (26 min per task on HPLT2). A plan made
  for other inputs or another `--num_shards` is refused.
- `indexing.py --meta_keys` / `--drop_meta_keys` (I4): choose which metadata
  fields go into `meta.fm9`. For HPLT3 use `--drop_meta_keys xml seg_langs`:
  `xml` averages 20.5 KB per document against 19.5 KB of text.
- `manifest.json` per shard: input slices, doc count, metadata settings, builder
  binary, thread count, per-step timings, host, and output file sizes.
- Logged warning when the suffix-array merge compares suffixes past its
  1,000-byte limit (I7); that output was discarded before.
- `CHANGELOG.md` (this file).

### Changed
- FM-index construction is multi-threaded (I1). `parallel_sdsl` and
  `cpp_indexing` are now built with `-DOPENMP -fopenmp`; before, every
  `parallel_for` compiled to a plain loop, so the wavelet tree ran on one core
  (44–53 min per HPLT2 shard). `indexing.py` sets `OMP_NUM_THREADS=--cpus`.
  The sequential builder ships as `cpp/cpp_indexing_seq`; pick a builder with
  `INFINIGRAM_CPP_INDEXING=/path`. Same change in `Dockerfile`.
- Shard packing (I5): `--dry_run` and the real plan share one function, so the
  dry-run count is exact. Big files are cut into pieces of at most target/2, so
  shards land between 1.0× and 1.5× the target (before: up to 2×). For HPLT3,
  `--num_shards 26` gives 20 shards of 11.8–15.7 GB compressed input.
- Reading `.zst` / `.gz` / `.jsonl` (part of I3): binary chunked reads; lines
  before a slice's start are skipped by counting newlines, not decoded; JSON is
  parsed from bytes with `orjson` when available. zstd reads continue across
  frames (HPLT3 files are single-frame, so earlier HPLT2 data was read fully).
- Container image now defaults to `/projects/0/hpmlprjs/$USER/containers/`
  (`OUTPUT_PATH` overrides); `/scratch-shared` is purged after 14 days.
- `orjson` added to the Apptainer and Docker images.
- README: new Snellius workflow, `--num_shards` packing rules, memory sizing,
  metadata flags, builder selection.

### Fixed
- Restored `%runscript` in `scripts/infini_gram_mini.def` (I8), so
  `apptainer run <sif> --data_dir ...` works again. Job scripts now use
  `apptainer exec <sif> python3 -m indexing.indexing`, which works either way.
- `index_nemotron-cc-hq_array.sh` and `index_parquet_array.sh` copied only
  `data.fm9`/`meta.fm9`, from the wrong directory; the engine also needs
  `data_offset`/`meta_offset`. They now copy all five shard files from
  `$LOCAL/index/NN/`. The Nemotron script no longer binds a path containing `*`.
- `index_hplt2_dutch.sh` and the Nemotron script write to `/projects`, not
  `/scratch-shared`.
- `Dockerfile` ENTRYPOINT and README pointed at `jobs/index_parquet.py`, which
  does not exist; now `python3 -m indexing.indexing`.
- `docker-compose.yml` indexer passes the required `--mem`.
- The last record of a file without a trailing newline was dropped from the
  final slice; it is now read and counted.

### Verification status
- Done: unit tests on synthetic `.jsonl` / `.json.gz` / `.zst` data (4 KiB
  read chunks to stress boundaries): slice reads match a naive reference, line
  counts, packing covers every piece exactly once, `count_shards` equals plan
  length, plans cover every line exactly once, metadata filters. Syntax-only
  OpenMP compile of `cpp/indexing.cpp` with GCC 13.3. `ruff` (E9, F) clean.
- Done 2026-12-03: container rebuilt (job 30069241, 3 min) at
  `/projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif`; `cpp_indexing`
  links libgomp, `cpp_indexing_seq` does not.
- Done 2026-12-03: `scripts/test_openmp_build.sh` (job 30069242, 64 CPUs) on
  HPLT3 `7_4.jsonl.zst` (4.0 GB text, 1.5 GB metadata after dropping
  `xml`/`seg_langs`). Result JSON:
  `/projects/0/hpmlprjs/$USER/indexes/_tests/test_openmp_30069242.json`.
  - `data.fm9` and `meta.fm9` byte-identical between OpenMP and sequential.
  - Query results identical (counts and retrieved documents for 9 queries).
  - FM-index step 460.9 s -> 169.6 s (2.7x). Wavelet tree: text 260 -> 53 s
    (4.9x), metadata 91 -> 10 s (9x). Alphabet (55 s) and SA/ISA sampling
    (27 s) unchanged: still single-threaded in `parallel_sdsl`.
  - CLI path: plan reused, 2 shards, 1,630,167 docs = single-pass count,
    `xml` absent from returned metadata.
  - Peak RSS about 22.5 GB for 4 GB of text (`sstat`), about 5.6x text.
  - The job ended FAILED only because the result JSON path (`/projects/...`)
    did not exist inside the container (only `/gpfs` is bound); fixed by
    resolving `RESULTS_DIR` with `realpath`. The JSON was saved from the log.
- Pending: check the `/projects/0/hpmlprjs` quota for 335 GB of index, then copy
  it from `/scratch-shared` (purged after 14 days idle).

### HPLT3 Dutch build (2026-12-03, done)
- Plan job 30070890: 16 files, 12 split, lines counted once in 257 s; 20
  shards. Array job 30071461 builds into
  `/scratch-shared/$USER/indexes/hplt3-nld/` (purged after 14 days idle).
- First array submission (30070892) failed in 11 s: variables exported by
  `submit_index.sh` were not set inside array tasks. Fixed: settings are
  written to `OUT_DIR/job.env` and passed to `index_array.sh` as argument 1.
- Shard 00: 31.3 GB text, 9,859,124 docs, 44 min wall time (HPLT2: 143 min
  for 48 GB, so about 2.1x faster per GB). Steps: prepare 385 s, SA+BWT text
  830 s, metadata 147 s, FM-index 1,281 s (alphabet 435 s, now the largest
  step; wavelet tree 379 s, about 82 MB/s vs 15 MB/s before). Peak RSS 194 GB
  (about 6.2x text). `data.fm9` 13.35 GB (0.43x text), `meta.fm9` 3.06 GB.
  64 + 50 merge comparisons hit the 1,000-byte limit (I7).
- All 20 tasks COMPLETED (11:17 plan start to 13:40 last shard; 33-47 min
  each, 8 at a time; 14.2 node-hours on exclusive genoa nodes, about 2,700 SBU).
  Totals: 200,688,712 docs; 645.9 GB text, 190.2 GB metadata. Index 335.3 GB:
  `data.fm9` 271.0 GB (0.42x text), `meta.fm9` 61.1 GB, offsets 3.2 GB. That is
  1.16x the 289.0 GB `.zst` input. 2,118 merge comparisons hit the 1,000-byte
  limit in total.
- Peak RSS 158-210 GB per shard, except shard 09: 313 GiB (`sacct` MaxRSS) on a
  336 GiB node, with the least text (26.8 GB). Cause not known yet; a shard with
  more text, or the same spike, could run out of memory. Check before reusing
  these settings on bigger shards.
- Query check on shard 00, memory-mapped from `/scratch-shared` on a login
  node, cold cache: counts 5.5-15 s each, one document retrieval 121 s.
  Confirms Q1/Q2: serve from RAM or local NVMe and add the text store.

- The doc count, 200,688,712, matches OpenEuroLLM's
  `baby/hplt-3.0/counts/nld_Latn/source.json` exactly. This index covers the
  full source (PII not masked). Prelude 9B was trained on 33.9M of these docs:
  the PII-masked release file, 52.9 GB `.zst`.

## [Unreleased] — Phase 2 prep: index size vs query speed (2026-12-04)

Context: the public interface should serve the OpenEuroLLM release files
(`baby`: 15.8 TB `.zst`, about 42 TB of text, 8.1B docs; `flag` to follow).
At the current 0.42x the `baby` index would be about 18 TB, which is more than
the storage available. About half of each `data.fm9` is SA/ISA samples, set at
compile time to 32/64 in `engine/src/cpp_engine.h`, `indexing/cpp/indexing.cpp`
and `indexing/cpp/construct.cpp`.

### Added
- `scripts/bench/fm_sampling_bench.cpp`: builds `data.fm9` at a given SA/ISA
  sampling (`-DSA_DENS`, `-DISA_DENS`) and benchmarks it memory-mapped like the
  engine: count, locate, 400-byte snippet (1 thread and engine-style parallel),
  and a document (first 10 KB). Each operation runs cold (pages dropped from the
  mapping and the page cache first) and warm, with major/minor page faults per
  operation, a per-component size breakdown, and a hash of all results.
- `scripts/bench/make_queries.py`: seeded random substrings of the text (8, 20,
  50, 100 bytes on UTF-8 boundaries) plus fixed words.
- `scripts/test_sampling.sh`: prepare + SA/BWT once, then 32/64, 64/128,
  128/256 and 256/512 builds and queries (default readahead and `MADV_RANDOM`),
  a check that all settings give identical results, and the size projected to
  47 GB and 220 GB shards.

### Verification status
- Done: login-node run on 27 MB of HPLT3 text (32/64 and 64/128) gave identical
  results. Index 0.455 -> 0.385 bytes per text byte. On GPFS the "cold" pass only
  causes minor faults (GPFS ignores `posix_fadvise`); the job uses node-local
  NVMe.
- Done: job 30122114 on `7_4.jsonl.zst` (4.0 GB text, 1.63M docs, 86 queries),
  index memory-mapped from node-local NVMe. Summary JSON:
  `/projects/0/hpmlprjs/$USER/indexes/_tests/test_sampling_30122114.json`.
  - Size (bytes of `data.fm9` per text byte; measured at 4 GB / projected to
    220 GB shards): 32/64 0.429 / 0.464, 64/128 0.335 / 0.353, 128/256
    0.288 / 0.297, 256/512 0.265 / 0.269. The wavelet tree alone is 0.242, a
    floor that sampling cannot lower.
  - Warm p50 (ms; count / locate one hit / 400-byte snippet / document):
    32/64 0.11 / 0.75 / 1.06 / 2.44; 64/128 0.11 / 0.54 / 1.35 / 2.75;
    128/256 0.11 / 0.91 / 2.04 / 3.31; 256/512 0.11 / 1.31 / 3.37 / 4.58.
  - Cold p50 from NVMe (pages dropped before every operation): 150-320 ms per
    operation for every setting (count 153-172 ms, locate 149-319 ms). Disk
    latency dominates, not the sampling rate.
  - `MADV_RANDOM`: cold count 3x faster (48 vs 160 ms) but documents slower
    (282 vs 172 ms) and warm documents 4x slower. Not worth it as a global
    setting.
  - **FAIL: the settings return different locate/extract results** (count is
    the same). 64/128 and 256/512 agree; 32/64 and 128/256 each differ.
    Suspected cause: the suffix-array merge's 1,000-byte comparison limit (I7;
    32 hits in this file) leaves the suffix array slightly unsorted, so the BWT
    and the samples disagree in long duplicated regions. If so, the production
    HPLT3 index (2,118 hits) has the same problem.
- Added: `fm_query` takes the plain text as an optional fifth argument and
  checks every located position, snippet and document against it; mismatches
  are logged per query. Job 30123445 (32/64, 64/128, 128/256; JSON
  `.../_tests/test_sampling_30123445.json`, mismatch logs in
  `.../_tests/sampling_30123445/`): all 214 located positions hold the query
  at every setting. One document (query 45, doc 42007, 4,321 bytes) comes back
  wrong at 64/128 and 128/256; it was correct at 32/64 only by luck of sample
  placement.
- Added: `scripts/bench/check_sa.cpp` checks that `sa_data.sdsl` is sorted
  (every adjacent pair, full-suffix comparison, OpenMP; 42 s for 4 GB).
- **Confirmed I7, and it is much bigger than the merge warning suggests.**
  Diagnostic job 30124103 on `7_4.jsonl.zst` (output
  `/projects/0/hpmlprjs/$USER/indexes/_tests/i7_30124103/check_sa.txt`):
  8,715,352 adjacent suffix pairs out of order (0.22% of 4.0G rows). Every
  one shares at least 1,000 bytes (LCP median 1,620, p99 59,386, max 150,244);
  no pair with a shorter shared prefix is wrong. `rust_indexing merge`
  compares suffixes over at most `hacksize` (1,000) bytes and loads each part
  with only 1,000 bytes of overlap, so longer duplicates are ordered
  arbitrarily. Its "match longer than" message prints once per merge thread,
  so the logged "32" means "all 32 threads"; for HPLT3 the 2,118 means almost
  every thread of every shard. The bad document's last 2.2 KB is one of these
  pairs (text position 101,021,870 vs. its copy at 3,873,316,278).
  - Effect: count is correct for patterns up to 1,000 bytes. Extract
    (snippets, documents) can return text from a different copy's context.
    Locate still returns a real occurrence but may return one copy twice and
    miss another. This applies to every sampling setting, including the
    production 32/64, and so to the HPLT3 index built on 2026-12-03.
  - Fixed by step 2.4 below.

### Fixed (2026-12-04)
- I7: new step 2.4 `cpp/sa_repair` (`infini-gram-mini/indexing/cpp/sa_repair.cpp`)
  runs after `rust_indexing concat`. Order by the first 1,000 bytes is
  correct, so suffixes sharing more sit in contiguous runs; the tool finds each
  run, sorts it by full comparison and rewrites its SA entries and BWT bytes
  in place (files memory-mapped, OpenMP). Fixing only the merge would not be
  enough: `make-part` sorts each part over its slice plus 1,000 bytes too, and
  the merge keeps that order. Idempotent; it always runs, also when steps
  2.1-2.3 are skipped because their outputs exist.
  - `indexing.py`: `repair_sa()`, `build_sa_bwt` returns its counts, which go
    into `manifest.json` (`sa_repair`, `timings_s.sa_repair_*`). A missing
    binary is an error; `INFINIGRAM_SA_REPAIR=/path` overrides,
    `INFINIGRAM_SA_REPAIR=off` skips (tests only).
  - The merge message is now logged as "N of M threads saw suffixes sharing
    more than 1,000 bytes" (it prints once per thread).
  - Built in `scripts/infini_gram_mini.def` and `Dockerfile`; README section
    "Suffix-array repair (step 2.4)".
  - `check_sa` now also checks that the SA is a permutation and that
    `BWT[i] == T[SA[i]-1]`; with sortedness that proves SA and BWT exact. It
    exits non-zero otherwise. `test_sampling.sh` runs it after step 2 and stops
    on failure.
  - Verified on 9.8 MB of HPLT3 text: 3,906 unsorted pairs before, 0 after;
    permutation and BWT exact; a second run moves nothing; 0.6 s on 4 threads.
  - Verified on `7_4.jsonl.zst` (4.0 GB text) with the rebuilt container (job
    30139015) in `test_sampling.sh` (job 30139024, all four settings):
    step 2.4 took 53.5 s on 32 threads (about 4% of step 1-2 time); 24.5M
    runs of rows sharing >= 1,000 bytes (60.1M rows, 1.5%; largest 1,326
    rows), 5.9M runs reordered, 18.5M rows moved (0.46%). `check_sa`: 0
    unsorted pairs, permutation and BWT exact. All 214 located positions and
    every snippet and document match the text at every setting, and all
    settings return identical results. RESULT: PASS. Sizes and timings
    unchanged from job 30122114.
  - `sa_repair` no longer forces `msync` on exit: the next step reads the
    files on the same node through the page cache. The forced sync was most of
    the step's time (10 MB test on GPFS: 56 s -> 1.6 s, still exact).
- Sampling conclusion (results now verified exact at every setting): 64/128 is 22-24% smaller than
  32/64 with warm locate/snippet/document still at 0.5-2.8 ms; 128/256 saves
  another 13% at about 2x warm extract time. Cold reads cost 150-300 ms per
  operation at every setting, so caching matters more than sampling.

### Changed (2026-12-04)
- FM-index sampling is now 64/128 (was 32/64), for `data.fm9` and `meta.fm9`.
  The values are macros `FM_SA_DENS` / `FM_ISA_DENS` (defaults 64 / 128) in
  `indexing/cpp/indexing.cpp`, `indexing/cpp/construct.cpp` and
  `engine/src/cpp_engine.h`; override with `-D` at compile time.
- `cpp_indexing --sampling` prints the builder's values; `manifest.json`
  records them as `fm_sampling`.
- The engine checks every loaded index: sdsl stores ceil(n / density) samples,
  so a file built with other densities is refused with a `RuntimeError` naming
  both settings (before, it loaded and returned wrong positions and text). The
  Python module exposes `cpp_engine.SA_DENS` / `ISA_DENS`.
- **Indexes built before 2026-12-04 (32/64, and without step 2.4) no longer
  load in the new engine.** Rebuild them.
- Verified (container job 30141719, login node, 27 MB HPLT3 sample): the CLI
  build runs step 2.4 for data and meta and writes `fm_sampling` 64/128 to the
  manifest; the engine counts and retrieves documents from it; it refuses the
  smoke-test 32/64 index and HPLT3 shard 00 from 2026-12-03 with the message
  "built with SA/ISA sampling about 32/64, but this engine is compiled for
  64/128".
- HPLT3 Dutch rebuild with 64/128 and step 2.4 submitted 2026-12-04 to
  `/scratch-shared/$USER/indexes/hplt3-nld-v2` (plan job 30142158, array job
  30142159, 20 shards, container built in job 30141967). Same input and
  arguments as the first build.
- Results (all 20 shards COMPLETED, 46–81 min each; the first build took
  34–47 min):
  - Doc counts match the first build in every shard (200,688,712 total).
    Every manifest has `fm_sampling` 64/128 and `sa_repair` stats.
  - Size: `data.fm9` is 204.2 GB for 645.9 GB of text (0.316 B per text
    byte, was 0.420). The whole index is 249.6 GB (was 335.3 GB, −26%).
  - Repair: 13.6 billion data rows moved in total (1.9–9.7% of rows sit in
    groups; the largest group has 75,707 rows, in shard 01). The data repair
    takes 11–37 min per shard (find 154–272 s, sort 513–1956 s); the meta
    repair under 1 min. On the 4 GB test it took 1.6 s, so it does not scale
    linearly. Production builds on node-local NVMe (`index_array.sh`), so GPFS
    is not the cause. Profiling job 30159798 found and fixed the cause; see
    "Fixed: slow suffix-array repair" below.
  - Memory: MaxRSS up to 286 GiB (shard 17). The jobs are exclusive, so Slurm
    allows the whole node (336 GiB); `MEM=300` is only the budget passed to
    `indexing.py --mem`. The profiling job confirmed it is the file pages of
    the memory-mapped text, SA and BWT (they count as RSS; the kernel can
    drop them). In the first build only shard 09 went above 210 GB.
  - Query check (job 30153552, shards 00 and 17 loaded to RAM): "Amsterdam"
    counts 2,793,500. 150 passages of 1,200 bytes (over the 1,000-byte merge
    limit) taken from the source of those shards that occur at least twice;
    513 occurrences read back with `get_doc_by_rank`, and every one has the
    query at `needle_offset`. Two more could not be checked: the 2,000-byte
    window cut a UTF-8 character (an existing engine limit, not a wrong
    read).
- The old index `/scratch-shared/$USER/indexes/hplt3-nld` (first build,
  I7 bug, 32/64) was deleted on 2026-12-04 at the user's request.

### Fixed: slow suffix-array repair (2026-12-04)
- Profiling job 30159798 (`scripts/bench/profile_sa_repair.sh`, HPLT3 shard
  17, 38.3 GB text, exclusive genoa node, files on node-local NVMe; 2.1
  billion rows moved, identical in every run):

  | work order, threads | total | find | sort | CPU used | major faults |
  |---|---|---|---|---|---|
  | biggest groups first, 64 (production) | 73.1 min | 263 s | 4,105 s | 10 cores | 9.5 M |
  | suffix-array order, 64 | 14.7 min | 268 s | 602 s | 55 cores | 9.5 k |
  | suffix-array order, 192 | 8.3 min | 102 s | 387 s | 114 cores | 21 k |

  - Cause: taking the biggest groups first jumped randomly across the 192 GB
    memory-mapped SA. Each 5-byte write dirtied a whole 4 KB page, and the
    threads spent most of the sort blocked on page writeback (vmstat: 0%
    user CPU, 60+ blocked threads, 22-28% iowait, 200-340 MB/s written).
    GPFS was not involved.
  - The sort itself is CPU-bound: 5.1 billion comparisons, about 10 KB
    compared past the first 1,000 bytes on average (long duplicated
    documents). 96% of the grouped rows are in groups of 2-16.
  - MaxRSS was 297 GB in all three runs: it is the mapped text, SA and BWT
    (file pages), not memory the repair allocates. The peak in the build
    (above) has the same cause.
- `sa_repair` now always works chunk by chunk in suffix-array order (1 M rows
  per chunk, dynamic scheduling). The global group list and the size-sorted
  order are gone, saving about 36 GB of process memory on this shard. Its
  JSON has a `profile` block: CPU time and page faults per pass, compares,
  bytes compared, time per group-size bucket, per-thread busy time.
- `indexing.py` runs the repair on every core the process may use
  (`os.sched_getaffinity`), not just `--cpus`.
- Checked: `check_sa` ok on the shard-17 result (job 30159798) and on the
  10 MB test file (1 and 8 threads, same 7,812 rows moved as before; a second
  run moves nothing). Container rebuilt (job 30172466).
- Expected effect on a full build: about 8 min per shard instead of 11-37
  (production order took 37 min on shard 17 in the build; 73 min in the
  profiling run).

### Serving benchmark and engine read-around fix (2026-12-05)
- New `scripts/bench/make_queries.py` (query set: 2,500 each of two-word
  phrases, 64/256/1,024-byte substrings of HPLT3 documents, and 64-byte
  strings glued from two documents that are almost never present),
  `scripts/bench/serve_bench.py` (loads shards with mmap like a server, runs
  each query class x `count`/`search` (10 documents, 200-byte context) x 1, 16
  and 64 concurrent users; no query repeated; plus count throughput with 1, 5
  and 20 shards) and `scripts/bench/serve_bench.sh` (copies the hplt3-nld-v2
  data index, 192 GB, to node-local NVMe; `ram`: whole node, index cached;
  `lowmem`: 64 cores, 24 GB job memory including page cache, copy with
  `oflag=direct`, so ~12% of the index fits in cache).
- **Engine fix:** in mmap mode the kernel read up to 4 MB around every page
  fault (read_ahead_kb 4096). FM-index queries touch scattered 4 KB pages, so
  with the index bigger than the cache the NVMe read 7 GB/s (its limit) for
  0.5 queries/s. `cpp_engine.h` now marks every index mapping `MADV_RANDOM`
  after loading (`madvise_files`, from `/proc/self/maps`);
  `INFINIGRAM_MADVISE=normal` turns it off, other values raise. Python:
  `InfiniGramMiniEngine.madvised_mappings`. RAM mode is unchanged. (The
  2026-12-04 sampling test found MADV_RANDOM useless; that index fit in RAM.)
- Results, 20 shards, median latency and best throughput over 16/64 users
  (jobs 30191078 ram, 30191077 lowmem without the fix, 30195295 lowmem with
  it):

  | | ram | lowmem, before | lowmem, MADV_RANDOM |
  |---|---|---|---|
  | count, 1 user, p50 | 0.6-5 ms | 0.7-3.5 s | 14-103 ms |
  | count, best q/s | 1,600-2,500 | 0.5-1.3 | 92-230 |
  | search, 1 user, p50 | 4-32 ms | 1.6-14.5 s | 14-930 ms |
  | search, best q/s | 500-1,100 | 0.3-0.7 | 13-222 |
  | count b64, 64 users: 1 / 5 / 20 shards (q/s) | 10,070 / 4,000 / 1,192 | 205 / 20 / 0.55 | 2,881 / 574 / 139 |

  - With the fix the lowmem node read 408 MB/s on average with 3% CPU and
    2.7% iowait: neither disk bandwidth nor CPU is the limit. Throughput is
    lower at 64 users than at 16, which points at contention inside the one
    process (page faults from many threads share the process's mmap lock on
    this 5.14 kernel); not measured yet.
  - Count throughput x shards is about constant (2,880 / 2,870 / 2,780
    shard-queries per second for 1 / 5 / 20 shards): the cost of a query is
    proportional to the number of shards.
  - Slowest: search for common two-word phrases (p50 0.9 s alone): 10 locates
    and extracts in documents that are mostly not cached.
- Not tested yet: several worker processes instead of threads, a smaller
  cache ratio (52 TB on one VM with 1-2 TB RAM is 2-4%), shards larger than
  32 GB of text.

### Big shards and multi-process serving test (2026-12-05, running)
Question: at 52 TB the index needs ~400 shards of ~350 GB text instead of
~4,200 of 32 GB, so how much slower is one search in a 5-10x bigger shard?
- `scripts/submit_index.sh`: new `PARTITION` and `TIME` overrides for the
  array tasks (defaults genoa, 06:00:00). `index_array.sh` now logs `df` of
  the node-local disk and `free -g` at the start.
- Same Dutch input (646 GB text) rebuilt as 4 shards (~160 GB text each) in
  `/scratch-shared/$USER/indexes/hplt3-nld-big4`: plan job 30216657, array
  job 30216658 on `fat_genoa` (exclusive, `CPUS=192 MEM=1300`, 24 h limit).
  Expected node-local disk peak ~12x the shard's text (parts + merged SA +
  text + BWT), so ~2-3 TB.
- Build results (all 4 COMPLETED; `fat_genoa` nodes have 5.9 TB NVMe and
  1.5 TB RAM):

  | Shard | Text | Docs | `data.fm9` | Wall | SA+BWT | repair | FM (step 3) |
  |---|---|---|---|---|---|---|---|
  | 00 | 185.6 GB | 69.8M | 58.2 GB | 4.3 h | 89 min | 34 min | 125 min |
  | 01 | 164.6 GB | 55.9M | 51.6 GB | 3.3 h | 58 min | 28 min | 107 min |
  | 02 | 164.0 GB | 57.5M | 50.5 GB | 3.3 h | 56 min | 27 min | 106 min |
  | 03 | 131.8 GB | 17.5M | 40.3 GB | 2.7 h | 69 min | 46 min | 74 min |

  - Doc count 200,688,712, as in v2. `data.fm9` 200.7 GB in total (v2:
    204.2 GB); whole index 230 GB.
  - Cost about the same as v2: 13.5 node-hours x 192 cores x 1.5 SBU =
    ~3,900 SBU (v2: ~20.6 genoa node-hours, ~4,000 SBU).
  - Step 3 (FM index, C++/sdsl) is now the longest step: in shard 00
    csa-alphabet took 41 min and the wavelet tree 33 min, both
    single-threaded. Parallelising them is the main build speed-up left.
  - Repair: 7-11% of rows sit in groups sharing >= 1,000 bytes (shard 03,
    with few long documents, 11%); 2.8% (shard 00) to 6.6% (shard 03) of all
    rows moved.
  - MaxRSS up to ~1.3 TB (shard 00) and up to 5.2 TB written to NVMe; as
    before, RSS is mostly mapped file pages.
- `scripts/bench/compare_indexes.py A B QUERIES`: counts must be equal in two
  indexes of the same input, and matches are read back from B at
  `needle_offset`. Job 30223310 read both indexes from GPFS and timed out
  (2 h, not even 100 queries done); `scripts/bench/compare_indexes.sh`
  copies both to node-local NVMe first (381 GB in 14 min). Job 30227696:
  **OK**. 500 queries (100 per class), every count equal in v2 and big4
  (1.67 billion occurrences in total), 399 with matches; 2,334 occurrences
  read back from big4, all with the query at `needle_offset` (19 more cut a
  UTF-8 character at the window edge, the known engine limit). The 1,024-byte
  queries are over the 1,000-byte merge limit, so this also checks the
  repair at 165 GB per shard.
- Big4 benchmark, job 30223309 (`--mem=10G`, 10 GiB limit confirmed on the
  job cgroup; same queries as the 20-shard runs 30216708/30217087):

  | 8 processes, 5% cached | 20 shards | 4 shards |
  |---|---|---|
  | count w2, 1 user p50; 64 users q/s | 14 ms; 411 | 8.5 ms; 1,348 |
  | count b64, 1 user p50; 64 users q/s | 58 ms; 176 | 51 ms; 482 |
  | count neg64, 64 users q/s | 188 | 640 |
  | count b256, 1 user p50; 64 users q/s | 114 ms; 111 | 149 ms; 168 |
  | count b1024, 1 user p50; 64 users q/s | 271 ms; 61 | 497 ms; 61 |
  | search b64, 1 user p50; 64 users q/s | 152 ms; 41 | 202 ms; 46 |
  | search w2, 1 user p50 | 1.3 s | 1.5 s |

  - Short counts (2 words, 64 bytes, and 64-byte non-matches) get 2.5-3.5x
    more throughput under load with 5x fewer shards. Per shard-query, a
    5x bigger shard costs ~1.8x more (count b64: 3,500 vs 1,930
    shard-queries/s), so the cost per byte of text falls ~2.7x.
  - Long counts (1,024 bytes) gain nothing in throughput and are ~1.8x
    slower for one user: there the cost per shard grew about with shard
    size. Not understood yet.
  - Search (count + 10 documents) is about the same or a little slower:
    `engine.search` fetches the 10 documents one after the other in Python,
    so its time is mostly 10 sequential locate + extract calls, not the
    number of shards. Fetching them in parallel is an easy win.
  - Both: ~1-8% CPU, ~2-3% iowait, 0.3-0.45 GB/s read.
- `scripts/bench/serve_bench.py --procs P`: P worker processes, each with its
  own engine on the same mmapped files; the C users are split over them
  (only min(P, C) processes are used, so 1 user stays 1 user). Smoke-tested on
  a 2-shard 60 MB index: same match counts with 1 and 4 processes.
  `serve_bench.sh` takes `PROCS` (list, run in turn) and `SCALING`.
- Baseline: the 20-shard v2 index with `--mem=10G` (~5% of the 192 GB of
  `data.fm9` + `data_offset` can be cached). Job 30216708 ran 1 process; its
  `PROCS="1 8"` environment setting never reached the job, so
  `serve_bench.sh` now takes `MODE [SRC] [PROCS] [SCALING]` as arguments and
  job 30217087 ran 8 processes. The 10 GiB limit is on the job's cgroup (the
  old one-level check printed "max"; it now prints the whole chain).

  | 20 shards, 5% cached | 1 process | 8 processes |
  |---|---|---|
  | count b64, 1 user, p50 | 56 ms | 58 ms |
  | count b64, 16 / 64 users (q/s) | 97 / 83 | 140 / 176 |
  | count w2, 16 / 64 users (q/s) | 217 / 199 | 347 / 411 |
  | count b1024, 64 users (q/s) | 49 | 61 |
  | search b64, 64 users (q/s; p50) | 32; 946 ms | 41; 534 ms |
  | search w2, 1 user, p50 | 1.2 s | 1.3 s |
  | scaling count b64, 64 users: 1 / 5 / 20 shards (q/s) | 1,269 / 374 / 80 | 1,457 / 858 / 188 |

  - 8 processes roughly double throughput at 64 users for counts, and 64
    users is no longer slower than 16: the threads of one process did get in
    each other's way. A server should run several worker processes.
  - One user is not faster (same p50): latency comes from the page faults
    of one query, not from contention.
  - Both runs: ~8% CPU, ~3% iowait, ~0.45 GB/s read. Still neither CPU nor
    disk bandwidth bound; one query's backward search is a chain of
    dependent random reads.
  - The big shards get the same two runs when the build is done.

### Search fetches its documents in parallel (2026-12-06)
- `InfiniGramMiniEngine.search` picked its documents round-robin over the
  shards and fetched them one after the other (`get_doc_by_rank`: locate +
  extract, mostly uncached pages). It now picks the same (shard, rank) pairs
  first and fetches them on a thread pool (the C++ call releases the GIL).
  New argument `max_parallel` (default: one thread per document; 1 = the old
  behaviour). The result order is unchanged.
- Verified on a 2-shard 60 MB index: 960 of 960 searches (4 classes x 60
  queries x `max_results` 1/3/10/25) identical with and without threads.
  With the whole index in the page cache there is nothing to gain (2.9 s vs
  3.1 s for 100 searches); the gain is expected when fetches wait for disk.
- Container rebuilt (job 30231874); low-memory benchmark rerun on big4
  (job 30231877) and v2 (job 30231878), `--mem=10G`, 1 and 8 processes.
- Result, search, 8 processes (before = jobs 30217087 / 30223309; p50 ms,
  q/s):

  | Index | Class | Users | Before p50 | After p50 | Before q/s | After q/s |
  |---|---|---|---|---|---|---|
  | big4 | w2 (10 docs) | 1 | 1,519 | 314 | 0.68 | 3.02 |
  | big4 | w2 | 16 | 1,945 | 832 | 8.0 | 18.5 |
  | big4 | w2 | 64 | 4,191 | 4,097 | 13.8 | 15.4 |
  | big4 | b64 | 16 | 228 (p90 801) | 248 (p90 433) | 33.6 | 53.6 |
  | big4 | b64 | 64 | 535 (p90 1,435) | 638 (p90 966) | 45.8 | 74.4 |
  | v2 | w2 | 1 | 1,293 | 226 | 0.75 | 4.15 |
  | v2 | w2 | 16 | 1,550 | 762 | 9.4 | 19.3 |
  | v2 | w2 | 64 | 3,162 | 3,490 | 16.7 | 17.5 |
  | v2 | b64 | 64 | 534 (p90 1,452) | 777 (p90 1,272) | 40.6 | 59.4 |

  - Searches with many matches: 1 user 4.8-5.7x faster; 16 users about 2x
    the throughput; 64 users no gain (the node is busy anyway).
  - b256/b1024 (mostly one match, nothing to run in parallel): unchanged.
  - With 1 process and 64 users, w2 got worse (big4 4.0 -> 6.1 s, v2 3.7 ->
    6.8 s): 64 x 10 threads in one process contend. Serve with several
    processes, or pass a lower `max_parallel`.
  - neg64 (no fetch at all) moved by up to 20-40% between the runs on v2:
    that is the run-to-run noise between nodes.

### Why long queries do not gain from big shards (2026-12-06)
- New `scripts/bench/long_query_profile.{py,sh}`: copies an index to NVMe,
  then (B) one user, 60 never-seen queries per length, latency and the
  process's page faults per count; (A) how the number of matches drops with
  the number of bytes searched (200 b1024 queries). `--mem=10G`. Jobs
  30232254 (big4) and 30232257 (v2), `logs/serve_bench/long_query_<job>.jsonl`.
- Matches by bytes searched (same on both indexes, as it must be):

  | Bytes | 8 | 16 | 24 | 32 | 48 | 64 | 128 | 256 | 1024 |
  |---|---|---|---|---|---|---|---|---|---|
  | median count | 774,549 | 964 | 4 | 2 | 1 | 1 | 1 | 1 | 1 |
  | share with <= 10 | 1.5% | 18% | 64% | 81% | 89% | 91% | 97% | 99% | 100% |

  After about 48 bytes the search has usually narrowed to the one place the
  text occurs, but `backward_search` keeps going, one dependent step per
  byte, for the remaining ~1,000 bytes. Shards that do not contain the text
  stop after a few dozen bytes.
- Cost by length (one user, cold cache):

  | Bytes | big4 p50 ms | v2 p50 ms | big4 major faults | v2 major faults |
  |---|---|---|---|---|
  | 16 | 27 | 25 | 1,502 | 6,192 |
  | 64 | 75 | 65 | 2,742 | 8,180 |
  | 256 | 265 | 178 | 5,799 | 10,170 |
  | 1,024 | 769 | 357 | 13,258 | 12,729 |

  - Short queries: every shard does the same few steps, so 20 small shards
    read 4x the pages that 4 big ones do (6,192 vs 1,502). That is why big4
    has 2.5-3.5x the throughput on short counts.
  - Long queries: the total pages read are the same (~13,000), which is why
    the throughput was the same (61 q/s on both). But in v2 ~6,000 of them
    are the 20 shards' short starts, done in parallel, and the long chain is
    ~6,700 reads (~6.5 per byte); in big4 the chain is ~11,700 reads (~11.5
    per byte), one after the other. So the chain in a big shard reads about
    1.7x more pages per step and takes 2.2x longer (740 vs 330 ms).
  - Likely reason for more reads per step: each step is a rank on a 4-6
    level wavelet tree, a few pages per level; in a 5x bigger shard less of
    the upper parts of those structures stays in the cache. Not measured
    directly.
- Conclusion: a long count is one serial chain of ~1,000 steps of ~10 disk
  reads each, and only shortening that chain helps its latency. Shard size
  only changes the cost per step.

### Split search for long queries (2026-12-06)
- New `Engine::find_split` (cpp_engine.h) and `find/count/search(...,
  split=True)` in engine.py; off by default. For queries of at least 256
  bytes (2 x `SPLIT_PIECE_LEN` = 128), per shard:
  1. backward-search the last piece (shards without it stop here, after as
     many steps as the plain search);
  2. search the other pieces in parallel threads (at most 16 pieces; longer
     queries get longer pieces);
  3. if the rarest piece has more than `SPLIT_MAX_CANDIDATES` (4) matches,
     finish the plain backward search from step 1's interval;
  4. otherwise locate each candidate (SA sample) and check, one thread per
     piece, that ISA[start + piece offset] lies in that piece's interval.
     The ranks of the confirmed starts are the query's SA interval.
  Exact: the same interval as `find`. Expected: ~256 dependent search steps
  plus ~100 cheaper LF steps instead of 1,024 for a 1,024-byte query, and
  ~25% more page reads in total.
- `split_stats` counts how split searches ended (short / verified /
  fell back / piece absent).
- Exactness on the 2-shard test index (job 30233416): 2,356 real text
  windows of 256-2,000 bytes, 786 with one character changed, 4 repetitive
  ones (`"\n" * 300`, `"de " * 200`, ...), plus 17-100-byte windows with
  4-12-byte pieces to force many candidates: 19,730 comparisons with `find`,
  0 differences; all four outcomes occurred (15,852 verified, 2,271 fell
  back, 5,306 piece absent).
- Speed (`serve_bench.sh lowmem ... 8 - --classes b256,b1024 --modes
  plain,split`, 10 GB, 8 processes; each mode on its own 150 queries; p50 ms
  and q/s):

  | Index | Query | Users | Plain p50 | Split p50 | Plain q/s | Split q/s |
  |---|---|---|---|---|---|---|
  | big4 | b1024 count | 1 | 527 | 171 | 1.9 | 5.5 |
  | big4 | b1024 count | 16 | 504 | 295 | 28.5 | 43.9 |
  | big4 | b1024 count | 64 | 873 (p90 1,091) | 854 (p90 1,324) | 55.0 | 60.9 |
  | big4 | b1024 search | 1 | 603 | 269 | 1.6 | 3.5 |
  | big4 | b1024 search | 64 | 1,261 (p90 1,681) | 1,303 (p90 2,172) | 34.9 | 38.3 |
  | v2 | b1024 count | 1 | 287 | 108 | 2.9 | 7.9 |
  | v2 | b1024 count | 16 | 381 | 251 | 32.6 | 51.8 |
  | v2 | b1024 count | 64 | 992 | 917 | 50.5 | 56.7 |
  | v2 | b1024 search | 1 | 307 | 149 | 2.6 | 5.4 |
  | v2 | b1024 search | 64 | 1,126 (p90 1,665) | 1,204 (p90 2,262) | 37.2 | 34.8 |
  | big4 | b256 count | 1 | 232 | 224 | 4.1 | 4.1 |
  | big4 | b256 count | 64 | 266 | 380 | 189 | 128 |
  | v2 | b256 count | 64 | 494 | 587 | 104 | 90 |

  - 1,024 bytes: one user 2.7-3.1x faster for count, ~2.1x for search (the
    document fetch is not split). 16 users: +55% throughput. 64 users:
    throughput about equal (+11% to -6%), but p90 25-35% worse.
    The expected throughput loss did not show: the NVMe has spare depth that
    one serial chain per query does not use.
  - 256 bytes (2 pieces): no faster for one user, and up to a third less
    throughput at 64 users. So engine.py now only splits queries of at least
    `SPLIT_MIN_LEN` = 512 bytes (4 pieces; not measured separately).
  - Shard searches (big4 / v2): verified 2,078 / 2,295, fell back 69 / 119,
    piece absent 161 / 459.
- Container rebuilt with `SPLIT_MIN_LEN` (job 30233962).
- `serve_bench.py --modes plain,split` (and extra arguments through
  `serve_bench.sh`), `compare_indexes.py --split` (B searched with split).
- Container rebuilt (job 30233457). Running: benchmark big4 (30233462), v2
  (30233463).
- Exactness on the real indexes (job 30233473, `compare_indexes.sh v2 big4
  --split --classes b256,b1024 --n 500`): 1,000 queries, every count of big4
  with split equal to v2 plain (4,425 occurrences); 1,563 occurrences read
  back at the split search's ranks, all correct. Shard searches on big4:
  2,298 verified, 70 fell back, 230 piece absent, 2 short (b256 queries cut
  to a UTF-8 boundary below 256 bytes). OK.

### Faster FM-index build, step 3 (2026-12-06)
Step 3 (`cpp_indexing`: data.fm9, then meta.fm9) was the last mostly
single-threaded step: 7,528 s for big4 shard 00. Per part (data / meta, s):
csa-alphabet 2,463 / 891, wavelet tree 2,008 / 454, SA sampling 327 / 95,
ISA sampling 865 / 248. Changes in `third_party/parallel_sdsl/include/sdsl`,
all of them giving byte-identical `.fm9` files:
- `csa_wt.hpp`, `csa_alphabet_strategy.hpp`: the BWT is loaded into memory
  once, before the alphabet (the wavelet tree loaded it anyway), and the bytes
  are counted from memory on all threads. Before, they were read one by one
  through `int_vector_buffer` (~75 MB/s).
- `construct.hpp` (`sample_sa_isa_one_pass`): SA and ISA samples come from
  one parallel pass over an mmap of the SA file. Before, the file was read
  twice, mostly on one thread. Each chunk's pages are dropped after use, so
  peak memory stays the same.
- `rrr_vector.hpp`: the constructor that compresses the wavelet tree's bit
  vectors runs in two parallel passes (block classes and sizes per chunk of
  2,048 superblocks, prefix sums, then the writes). Before, it was fully
  sequential and took ~90% of the wavelet-tree time.
- `wt_pc.hpp`: the wavelet-tree build prints its sub-steps (5a-5f).
- `scripts/bench/fm_build_test.sh [SOURCE] [old|new|both]`: builds step 3 with
  the container's binary and with one compiled from the repo headers, from
  the same step 1-2 outputs; reports time and peak RSS and `cmp`s the `.fm9`
  files. `NOCACHE=1` for big inputs.

Test on `nld_Latn/7_4` (4.0 GB text, 1.5 GB metadata; genoa, 64 threads;
jobs 30234146, 30234368, 30234497):

| | old | new |
|---|---|---|
| data: alphabet | 51 s | 0.1 s (+2.6 s BWT load) |
| data: wavelet tree | 50 s | 6.1 s (compression 44 s -> 1.0 s) |
| data: SA + ISA sampling | 21 s | 2.5 s |
| meta: all | 35 s | 3.2 s |
| total | 162 s | 17.7 s |
| peak RSS | 10.7 GiB | 10.7 GiB |

`data.fm9`, `meta.fm9`: identical. That input has fewer than 2^32 positions
(32-bit SA entries), so the same test ran on `7_2` (25 GB `.zst`, more than
2^32 positions; exclusive genoa, job 30234668, `NOCACHE=1`, old binary from a
copy of the previous container): **2,149 s -> 327 s (6.6x)**, peak RSS
133.8 GiB in both, `data.fm9` and `meta.fm9` identical. New, data part:
SA+ISA sampling 56 s, BWT load 51 s, wavelet tree 108 s (fill bits 48 s,
compression 15 s); meta part 77 s. Steps 1-2 on this input took 2,587 s, so
the whole build is 38% shorter and step 3 is now ~11% of it.
Container rebuilt with these changes (job 30234669; `cpp_indexing` and
`cpp_indexing_seq` both checked to contain the new code).

### OpenEuroLLM release data and a first servable index (2026-12-06)
- `scripts/fetch_release.sh REGEX [DEST] [COLLECTION]` (staging partition):
  downloads files of an OpenEuroLLM collection by regular expression on the
  manifest paths (`baby/manifest.json` in OpenEuroLLM/training-data-collection;
  public over HTTP from data.openeurollm.eu), 16 byte ranges at once, md5
  checked, done files skipped; `DRY=1` lists only. The Dutch HPLT 3.0 release
  file (52.9 GB `.zst`) came in at ~524 MB/s. `flag` has no public manifest
  yet; its release is on LUMI only.
- Index `baby-hplt3-nld-release` (the PII-masked training release, unlike
  the hplt3-nld v2/big4 source indexes): 1 shard, 33,873,827 documents,
  140.9 GB text, `data.fm9` 44.2 GB + `meta.fm9` 7.4 GB (49 GB in all);
  fat_genoa, 1 h 43 min (array job 30252384), of which step 2.4 `sa_repair`
  43 min (a quarter of all suffixes share >= 1,000 bytes with a neighbour:
  repeated documents and boilerplate) and step 3 7.8 min. Spot check (job
  30266847): 100 random 64-byte passages from the release file are all found,
  returned documents contain them, metadata parses.
- The release repeats documents: 7.9% of its lines are extra copies of an id
  seen before (11.2% of the bytes; nearly all pairs). Dropping them before
  indexing would shrink the index and the repair step.
- `scripts/vm/setup_vm.sh DEVICE [MOUNTPOINT]` + `scripts/vm/README.md`:
  serving VM (Ubuntu 24.04): Docker, volume formatted only if empty and
  mounted by UUID, random-read latency of the volume and root disk (fio);
  README: copy code and index from Snellius with rsync, `docker compose up -d
  api ui`, warm the page cache. Not yet run on a VM.

### Serving-cost experiments: sparser sampling, early-stop search (2026-12-06)
Hosting all of `flag` interactively needs ~22 TB of index on fast storage, so
two ways to cut that work or size were measured.

**SA/ISA sampling 256/256 instead of 64/128** (`scripts/test_sampling.sh`,
job 30259111; 4 GB `nld_Latn/7_4`, genoa node-local NVMe, the same queries as
job 30139024; results identical across settings and equal to the plain text):

| | 64/128 | 256/256 |
|---|---|---|
| `data.fm9` bytes per text byte (projected, 220 GB shard) | 0.353 | 0.279 (-21%) |
| cold p50 ms: count / locate / snippet / document | 160 / 221 / 226 / 231 | 171 / 347 / 290 / 245 |
| cold p90 ms, document | 258 | 411 |
| warm p50 ms: locate / document | 0.52 / 2.8 | 1.48 / 3.9 |

Counts do not change; each uncached document fetch costs about 60-130 ms
more. For flag (after dropping repeated documents and `meta.fm9`) this saves
~3.5 TB of fast storage. Not adopted: production stays 64/128.
`test_sampling.sh` now takes `QUERIES_HEX` (a saved query file), because
`make_queries.py` has since become `serve_bench`'s query maker.

**Early-stop search** (opt-in; defaults unchanged):
- `cpp_engine.h`: `Engine::find_first(query, want, first_round)` searches
  shards in rounds (first `first_round`, then as many as the hit rate so far
  says are needed, twice over; all remaining if nothing found yet) and stops
  at `want` occurrences. The order starts at a shard picked by a hash of the
  query. Unsearched shards get empty segments; `cnt` is then a lower bound.
  `early_stats()` counts calls and shards searched.
- `engine.py`: `search(..., early_stop=True)` (first round
  `EARLY_FIRST_ROUND = 8`), `early_stats` property.
- `scripts/bench/serve_bench.py`: mode `early` (search only),
  `--check_early N` (early vs full search on N queries per class first),
  `ENGINE_ROOT`; `serve_bench.sh`: `ENGINE_BUILD=1` compiles the engine from
  the repo in the job. Pass settings with `sbatch --export=ALL,...`: plain
  environment variables do not reach the job.

v2 (20 shards), 24 GB memory limit, NVMe, one process (job 30259113; 80
queries checked, 0 mismatches; plain and early runs use different query
slices, so differences of ~20% are within noise):

| class | shards searched (early) | p50 ms at 1 user, plain -> early | queries/s at 64 users, plain -> early |
|---|---|---|---|
| w2 (two words) | 8.8 of 20 | 209 -> 271 | 19.9 -> 14.0 |
| b64 | 19.5 | 99 -> 142 | 55 -> 75 |
| b256 | 19.9 | 164 -> 151 | 62 -> 105 |
| neg64 (absent) | 20 | 24 -> 46 | 177 -> 160 |

No gain: for common queries a search's cost is its 10 document fetches, not
the backward search (a short query is ~15 cheap steps per shard), and rare or
absent queries need every shard anyway, now in two rounds. Kept as an
option for deployments with hundreds of shards, where the per-shard part of
a short query adds up; not used by the API.

### Shard-count scaling and a multilingual pilot (2026-12-09 to 2026-12-16)

**Benchmark of a 10x Dutch index** (`serve_bench.sh`, new `COPIES=N`: N
copies of each shard on the NVMe, each its own file so they share no page
cache; later copies come from the first local copy). 10 copies of
`baby-hplt3-nld-release` = 10 shards, 1.41 TB text, 415 GB `data.fm9`
(jobs 30431976 lowmem 24 GB, 30431977 whole node). Queries come from the
release itself (`logs/serve_bench/queries_nld_release.json`); the older
`queries.json` was cut from the unmasked source, so only ~1/3 of its
"present" queries exist in the masked release.

| | lowmem p50 | whole node p50 |
|---|---|---|
| search, 1 user, w2 / b64 / b256 / b1024 | 201 / 205 / 326 / 791 ms | 344 (cold) / 151 / 145 / 207 ms |
| search b64, 16 users | 1.6 s, 8.9 q/s | 0.56 s, 28 q/s |
| search b64, 64 users | 8.8 s, 7.6 q/s | 1.7 s, 29 q/s |
| count b64, 64 users, 1 / 5 / 10 shards | 858 / 193 / 74 q/s | 6182 / 875 / 427 q/s |

Every query runs a backward search in every shard, so throughput falls as
~1/shards while single-user latency stays roughly flat (shards are searched
in parallel). For flag (hundreds of shards) this means few, big shards and
many serving nodes. `serve_bench.py` passes `early_stop` only when used
(engines without it failed on the keyword).

**Pilot shards** (baby release, `fetch_release.sh`, all md5 checked; fat_genoa,
192 CPUs, `MEM=1300`), symlinked together as `indexes/baby-mix7`:

| index | text | index files | docs | build |
|---|---|---|---|---|
| hplt3 nld (from 12-06) | 140.9 GB | 52.1 GB | 33.9 M | 1 h 43 |
| dclm `03_1` (`--meta_keys id url`) | 99.5 GB | 34.8 GB | 17.5 M | 36 min |
| starcoder `0002` | 212.6 GB | 69.3 GB | 56.6 M | 3 h 00 |
| hplt3 ell, 2 shards | 78.3 + 113.1 GB | 51.0 GB | 25.6 M | 1 h 11, 2 h 13 |
| hplt3 ukr, 2 shards | 64.2 + 97.3 GB | 43.8 GB | 23.4 M | 49 min, 2 h 56 |
| **7 shards** | **806 GB** | **251 GB** | | |

The 212.6 GB starcoder shard peaked at 1410 GB MaxRSS (mmapped pages
included), so ~200 GB of text is the practical shard maximum on Snellius.
`logs/serve_bench/queries_mix.json` draws queries from all five sources.

**Benchmark of the 9-shard pilot** (`indexes/baby-mix9`: the 7 shards above
plus Nemotron-CC medium `shard_0014` (85.8 GB text, 21.9 M docs, 36 min) and
FinePDFs `spa_Latn` (54.9 GB, 1.8 M docs, 21 min), ~947 GB of text, 254 GB
`data.fm9` + `data_offset`; queries from all 7 source files,
`logs/serve_bench/queries_mix9.json`; engine from the repo; native runtime).
Jobs 30575256 (64 CPUs, 12 GB limit) and 30575257 (whole node; the index
fits in its page cache). p50 ms and queries/s:

| | 12 GB limit | whole node | 10x Dutch, 24 GB limit |
|---|---|---|---|
| search, 1 user: w2 / b64 / b256 / b1024 | 231 / 192 / 248 / 537 ms | 33 / 5 / 5 / 8 ms | 201 / 205 / 326 / 791 ms |
| search b64, 16 users | 257 ms, 56 q/s | 8 ms, 889 q/s | 1.6 s, 8.9 q/s |
| search b64, 64 users | 792 ms, 70 q/s | 11 ms, 989 q/s | 8.8 s, 7.6 q/s |
| search b1024, 64 users | 950 ms, 39 q/s | 19 ms, 878 q/s | 26 s, 2.4 q/s |
| count b64, 64 users, 1 / 5 / 9 shards | 1607 / 313 / 479 q/s | 6661 / 3353 / 2088 q/s | (1/5/10) 858 / 193 / 74 q/s |

All present queries matched; no neg64 query did. Under the same kind of
memory limit the pilot serves ~9x the searches per second of 10x Dutch:
there every query matched in all 10 identical copies, here a passage
usually lives in one shard, and absent shards cost only a short backward
search. The 10x Dutch "whole node" run was not fully cached (415 GB of
index on a 377 GB node), so its RAM figures are partly disk-bound. The
12 GB scaling numbers are not monotonic (5 shards slower than 9): the match
rate changes with the shard subset (17 / 80 / 150 of 150 queries found), so
read them as noise around ~1/shards.

**Fixed: NUL bytes in documents.** Byte 0 terminates the index text and may
occur once (sdsl asserts `1 == m_C[0]`); source code contains NUL characters,
and the first starcoder build failed after 2 h 55 min. `_parse_record` now
drops `\x00` from the text.

**Added**
- `INDEXING_PY=path` for `submit_index.sh` / `index_array.sh`: run another
  `indexing.py` than the container's (fixes without rebuilding the image).
- `scripts/lumi/rclone_copy.sh SRC [DEST]`: copy any file or directory to
  LUMI-O (`lumi-465002530-private:oellm-index-thomas/DEST` by default) with
  `rclone copy -L` (8 files at once, 128 MB parts, 8 parts at once), then
  `rclone check --one-way` (size + md5). Run it with `bash`: it submits
  itself to `rome` with `ACCOUNT`, `PARTITION`, `TIME`, `CPUS`, `REMOTE`,
  `BUCKET` from the environment. Rome nodes reach LUMI-O directly.
  baby-mix9 (45 files / 297 GB) to
  `oellm-index-thomas/baby-test-300gb/baby-mix9`: job 30654225 took 6 min
  (~835 MB/s), md5 check 2 min, 0 differences. A first run to project
  462001516 (job 30644026, since removed) took 7.5 min (~660 MB/s) and
  2.5 min to check. To serve on LUMI, copy it from LUMI-O to `/flash`
  (the engine mmaps the files).

**Running without Apptainer.** Since kernel 5.14.0-687.75.1 (2026-12-14)
Snellius sets `user.max_user_namespaces = 0`, so Apptainer 1.6 (no setuid
starter installed) and rootless podman cannot start containers.
- `scripts/make_native_rootfs.sh [SIF] [DEST]`: unpacks the SIF's squashfs
  (`apptainer sif dump` + `unsquashfs`, neither needs namespaces) and patches
  `python3.12`, `rust_indexing`, `cpp_indexing(_seq)` and `sa_repair` with
  `patchelf` to use the container's own loader and libraries (glibc 2.39 vs
  the host's 2.34). They then run directly on the host.
- `scripts/lib/igm_exec.sh`: `igm_exec CMD...` runs a container command with
  `IGM_RUNTIME=apptainer|native|proot|auto` (auto: native when user
  namespaces are off); `IGM_BIND_PY` replaces `indexing.py`. Native mode
  drops `LD_PRELOAD` (XALT) and `LD_LIBRARY_PATH`. proot runs the unpatched
  rest of the image (e.g. the compiler) by syscall tracing.
- `submit_index.sh`, `index_array.sh` and `serve_bench.sh` use it;
  `serve_bench.sh` compiles the engine (`ENGINE_BUILD=1`) under proot when
  the runtime is native. Other job scripts still call `apptainer` directly.
- Check: a native rebuild of `baby-hplt3-ukr-release/00` (job 30563776,
  same plan and arguments) gave byte-identical `data.fm9`, `data_offset`,
  `meta.fm9` and `meta_offset`, in 48 min 23 s against 49 min under
  Apptainer (prepare 370 vs 373 s, SA+BWT 2216 vs 2212 s, sa_repair 1383 vs
  1318 s, FM index 166 vs 180 s). 1 GB of zstd decompression in Python took
  2.5-2.6 s native and 2.6-2.8 s under proot.
- `baby-finepdfs-spa` (native, `--meta_keys id url dump language`):
  1,794,681 documents, `data.fm9` 16.5 GB, `meta.fm9` 0.14 GB; 21.5 min.

### Where to serve from: first-time query latency per storage type (2026-12-18)

One `count` query, one user, baby-mix9 shard 00 (HPLT 3.0 Dutch, 44 GB
`data.fm9`), real engine (mmap mode). "First time" = query never asked on
that machine (or, for LUMI-O, never asked against LUMI-O). Ranges over 6
queries per type (3 for LUMI-O rows), median in brackets.

| Index read from | Common phrase (130k-434k hits) | Rare phrase (0-13 hits) | Repeated (local RAM) |
|---|---|---|---|
| Snellius local NVMe | 0.02-0.05 s (0.05) | 0.03-0.04 s (0.04) | 0.0002 s |
| LUMI Lustre /flash | 0.13-0.32 s (0.28) | 0.17-0.30 s (0.23) | 0.0004 s |
| LUMI Lustre /scratch | 1.5-5.0 s (3.7) | 2.2-3.3 s (3.2) | 0.0005 s |
| LUMI -> LUMI-O | 12.6-15.8 s (14.5) | 12.7-13.4 s (13.3) | 0.0005 s |
| Snellius GPFS | 12.6-25.2 s (23) | 13.0-27.2 s (17) | 0.0003 s |
| Snellius -> LUMI-O | 35-80 s (78) | 46-69 s (65) | 0.0003 s |

- Snellius: rome compute node, `--mem=16G`, NVMe copy with `dd
  iflag=direct oflag=direct` (jobs 30726915, 30728139). LUMI: login nodes
  uan02/uan04, files copied from another login node so not in page cache.
- LUMI-O is read through `rclone mount2 --vfs-cache-mode off --buffer-size 0
  --vfs-read-chunk-size 128k`. LUMI blocks FUSE for users (`fusermount3`
  not setuid, no user namespaces), but `singularity exec --fusemount
  "host:rclone mount2 ... /lumio"` works: singularity mounts and hands
  rclone `/dev/fd/3`; a wrapper drops the `-f` it adds. A query makes ~500-
  1100 dependent 128 KB range GETs; LUMI-O's own cache helps only 10-25 %.
- Hit count barely matters for `count` (cost follows query length); rare
  queries can stop early. Queries sharing an ending with an earlier one are
  faster (backward search starts at the end).
- Earlier "~0.2 s on GPFS" was a warm p50 from serve_bench after thousands
  of queries, not a cold first query.
- Conclusion: serve from local NVMe or LUMI /flash; use LUMI-O only to store
  and move indexes (297 GB Snellius -> LUMI-O in 6-7.5 min).

### Prototype deployment: Research Cloud backend + Hugging Face Space (2026-12-23)

Branch `deploy/research-cloud-v0`. A Hugging Face Space serves the public
page; the backend with the index runs on a SURF Research Cloud VM until the
cPouta NVMe VM is ready. Hand-over: `deploy/research-cloud/README.md`.

**API server (`api/api_server.py`), safe to expose behind HTTPS**
- `API_TOKEN`: `/query` and `/indexes` need `Authorization: Bearer <token>`
  (constant-time compare); `/health` stays open and no longer lists indexes.
- Limits from the environment: query length (`MAX_QUERY_BYTES`, 1000),
  `max_results` (`MAX_RESULTS`, 20) and `max_ctx_len` (`MAX_CTX_LEN`, 1000)
  are clamped; at most `MAX_CONCURRENT` (4) queries run at once, others wait
  up to `QUEUE_WAIT` (30 s), then 503. Request body at most 64 KB.
- Only the fields each query type uses are passed to the engine (before,
  every extra JSON field became a keyword argument); they must be
  non-negative integers. Unknown fields are ignored.
- `get_doc_by_rank` is no longer served: a rank past the end of the index
  aborted the process. The page never used it; the engine still has it.
- 500 replies and the log no longer contain the exception text. Each query is
  logged with type, byte length and latency, not the text.
- `create_app_from_config` (gunicorn) sets up logging and exits when no
  index loads. `gunicorn` added to the Docker image.

**UI (`api/ui.py`) doubles as the Space's `app.py`**
- `API_URL`, `API_TOKEN` and limits from the environment (Space secrets);
  the token goes in the `Authorization` header.
- Per-IP limit (`RATE_PER_MIN`, 20; IP: rightmost public one in
  `X-Forwarded-For`), Gradio queue
  (`CONCURRENCY` 4, `QUEUE_SIZE` 32), Gradio's API closed where supported,
  index list refreshed on page load
  (the backend may start after the UI), `UI_NOTE` text under the title.
- Error messages no longer show the backend address; "Find" tab removed.
- Starts on ZeroGPU Spaces (free accounts cannot pick CPU basic): an unused
  `@spaces.GPU` function, only when the `spaces` package is present.

**Engine (`engine.py`)**
- `get_doc_by_rank`/`search`: context cut in the middle of a UTF-8 character
  is trimmed to whole characters. Before, the whole result became an error
  (6-9 of 20 for Greek and Ukrainian queries).

**Added**
- `deploy/research-cloud/`: `compose.yml` (API under gunicorn on
  127.0.0.1:5000, index mounted read-only; profiles `caddy` for HTTPS on
  80/443, `ui` for a local test page), `Caddyfile`, `api_config.json`
  (`baby-mix9`), `env.example`,
  `smoke_test.py` (standard library only: health, 401 without token, counts
  and searches in five languages and code), `download_babymix.sh` (index from
  LUMI-O, checked; again after a reboot wiped `/mnt/scratch`).
- `space/`: `build.sh` fills a Space checkout (`app.py` = `api/ui.py`),
  `card.md` (Space README), `requirements.txt`, `README.md` (setup).
- `scripts/vm/disk_bench.sh DIR...`: fio random-read latency (4 KiB, direct
  I/O, depth 1 and 32) on any directory, without formatting or mounting.
  `setup_vm.sh` uses it, keeps an existing Docker (docker.io conflicts
  with docker-ce) and stops if the disk is mounted elsewhere than the
  given mountpoint.

### Audit before the full build (2026-12-24)

**Fixed, build (`indexing.py`)**
- With more than 1,000 sort jobs (`--cpus` x memory batches, e.g. 192 CPUs and
  `--mem 300` above 107 GB of text) and a remainder over 1,000 bytes, the end of
  the text was left out of the suffix array. Settings used so far had fewer jobs.
- A build killed in step 1 and started again in the same directory continued from
  half-written files and reported success with documents missing. Finished steps
  are now recorded (`steps.json`), and `manifest.json` is written last. The Slurm
  scripts build in an empty node-local directory and were not affected.
- A shard directory with index files but no `manifest.json` or `steps.json` (an
  older or copied index) stops the build and is not deleted.
- Files with an unsupported extension were skipped silently; now logged.
  `.jsonl.gz` is accepted.
- A bad record stops the build with its file and line.

**Added, build**
- `--source_root`, self-check of every shard, size check after the merge.
- `scripts/test_build.py`.

**Changed, queries**
- `/query` `search` returns a random sample of all matches (`seed` for others).
  Before, it was the first matches in alphabetical order of the text that follows.
- `count` and `search` return `by_dataset`, and results a `dataset`.
- A query with a NUL character is refused (it matched the end of each shard).
- Datasets are named after the config entry that lists the shard.
- Research Cloud deployment: containers run without root or capabilities, on a
  read-only file system, with memory and log size limits. The API answers at
  most `RATE_PER_MIN` queries a minute (429 above it).
- The web page shows the total and random examples; `by_dataset` is in the API
  only, not on the page yet.

### Full index build of flag, prepared (2026-12-28)

**Added** `scripts/full/` (`README.md`): builds a whole collection without shared scratch. One job
per unit (files of one dataset, up to ~170 GB of text, or one bigger file): download from LUMI-O to
the node's disk, build, self-check, copy to LUMI-O. Submitting again continues where it stopped.
Plan for `flag`: 285 units, ~69 TB of text, ~280,000 SBU, ~21 TB of index. Only a trial of 4 units was submitted.
`MIX=FILE` (`plan_units.py --mix`) builds only the files of a training mix, given as a Megatron data
list; it stops if a file of the mix is not in the bucket. Plan for the `flag` training mix: 452 files,
253 units, ~54 TB of text, ~220,000 SBU, ~18 TB of index.
`ALSO=NAME=FILE` (`--also`) keeps the files of a second mix in shards of their own, marked in
`units.json`: 278 of the 452 files (89% of the bytes) were also used by `baby` (Prelude 9B).
All 452 files on LUMI-O have the file count and size recorded in the collection's `counts/`.
Shards are now up to 180 GB of text (was 140), so a big DCLM file is one shard and read once less.

**Changed, build (`indexing.py`)**
- `--meta_keys metadata.url` keeps a field from inside `metadata` (code datasets have their URL and
  repository there).
- `make_plan` takes known line counts, so big files are not read an extra time.

**Changed, suffix-array repair (`cpp/sa_repair.cpp`)**
- A very large group of rows that share >= 1000 bytes is now sorted by all threads together, and
  long runs of one byte are skipped in the comparison. Wikipedia tables padded with spaces gave one
  group of 2.1 billion rows, which one thread was still sorting after almost 2 hours; the new version
  repaired that 99 GB shard in 21 minutes (most small groups were already sorted in that test).
- Groups can have more than 2^32 rows.
- Checked: 75 synthetic texts, and on the Wikipedia shard 50 million random neighbouring rows in
  order and no row lost. The container still has the old version; set `INFINIGRAM_SA_REPAIR=/path`
  (in the run's `job.env`) to use a new binary without rebuilding it.

**Fixed, suffix-array repair far too slow on long repeats (`cpp/sa_repair.cpp`, 2026-12-29)**
- Every comparison read the whole repeated passage again, so a repeat of L bytes cost about L^2
  work. AgentTrove (chat logs that repeat the conversation so far) was below 1% after 4 hours, and
  MegaMath 000 at 6.5% after 6.5 hours, so neither could finish within the job's 48 hours.
- It now sorts only about 1 in 128 positions, chosen by a hash of the text around them, by prefix
  doubling, and orders all other rows by the rank of their first such position.
- It checks every row at the end (each row must lead to the row of the byte before it, and the BWT
  bytes must match the text) and exits with an error if one is wrong. The old version had no check.
- The two shards on 192 cores, on copies of the job's files: 61 GB in 14 minutes, 121 GB in 26
  minutes, all rows correct. 898 GB resident at 121 GB of text (mostly the mapped files). In
  the full build it repaired shards of up to 159 GB of text (24 minutes), all rows correct.
- Checked: 3,516 small difficult cases against an independent exact suffix array (the smaller ones
  also against the old version, with the same counts), 866 wrong inputs refused, and a 38 MB build
  gives byte-identical index files with the old and the new version.
- `profile` (time per group size) is no longer in the JSON. New: `anchors`, `tied_anchors`, `rounds`,
  `anchor_s`, `rank_s`, `check_s`.

**Fixed, `scripts/full/build_unit.sh`**
- It asks for a node with its own disk (`--constraint=scratch-node`) and stops if `$TMPDIR` is on the
  shared scratch.
- It works from the node's disk: submitted from the run folder, `indexing.py` there hid the package.

**Fixed, merge step 2.2 (`indexing.py`, 2026-12-29)**
- A shard of more than ~233 GB of text on 192 cores failed with "Too many open files": every merge
  thread opens every part (192 x 768 = 147,456 files, limit 131,072). It now uses as many threads as
  the limit allows (168 there). Checked with a low limit: the old code fails the same way, the new
  code gives byte-identical index files. Shards get that big although the plan says 180 GB, because
  it splits a file by number of lines and later lines can be much longer (HPLT Greek: 114, 122, 240 GB).
- A text or metadata file under ~7 MB crashed the merge on 192 cores ("failed to fill whole buffer"):
  the last split point fell past the end of the first part. It now uses at most sqrt(part length)
  threads. Found with one small language per shard; it always stopped the job, so no finished shard is
  affected. Checked: the failing file with 111 and 16 threads is byte-identical, and four sizes from
  1.2 to 50 kB have the exact suffix order, where the old code fails.

**Added, one language per shard (`plan_shards.py --by_folder`, 2026-12-29)**
- `"by_folder": true` in a line of `units.json` makes the job give every folder (= language, in most
  datasets) shards of its own, so a count per language is exact. Without it the plan is unchanged.
- Used for the 7 units with several languages that had not started: HPLT noisy, part of
  `nemotron-cc-opus-1.1` and the rest of `finepdfs-1.0.0`. 24 units built or running before that
  still have shards with several languages (HPLT clean 7, FinePDFs 8, FinePDFs-edu 5, tower 4).
- The three of those with Dutch were rebuilt (3.9 node-hours): 13 shards, `*-bylang.K`, with exactly
  as many documents as the three mixed ones they replaced. 21 units with mixed shards are left.
- Checked: the smallest language (6 MB compressed) builds as its own shard, 201 of 201 passages traced.

**Fixed, jobs held with "user env retrieval failed" (`submit_full.sh`, 2026-12-29)**
- By default `sbatch` here makes Slurm log in on the node to load the environment. On nodes that had
  just rebooted that took too long, and the job was held until an admin released it. The script now
  submits with `--export=ALL` from a small, clean environment; the restarted jobs ran that way.

### Full index build of the flag mix, done (2026-12-30)

| | |
|---|---|
| input | 452 files, 20.4 TB `.jsonl.zst`, 54.1 TB of text, 11.3 billion documents, 25 datasets |
| index | 425 shards, 17.87 TB (16.25 TiB), 33% of the text |
| cost | 835 `fat_genoa` node-hours, ~240,000 SBU, with the trial, failed and repeated jobs included |
| time | 28 December 19:44 to 30 December 05:36, 32 to 40 nodes at once |

- Checked on LUMI-O: all 253 units have their done marker; every line of the 452 files is in exactly
  one shard; every shard has its five files, a recorded suffix-array repair and one dataset only.
- Every shard found all its test passages. A few could not be traced to their document because the
  passage occurs more than 200 times, which is as far as the check looks.
- 249 of the 253 units were done after 28 hours; the last four took 6 more, mostly in the old
  suffix-array repair (14.5 hours for FineMath, with 558 million rows in one group). The new version
  came near the end and repaired 12 of the shards.
- A next build should group by dataset only, not by language: more shards make a search over
  everything slower.

### Not changed yet
- `--cpus` stays 64 on exclusive 192-core genoa nodes; try 192 on a later
  run.
- Scaling to ~100 TB of zstd (about 300 TB of text) needs its own design pass:
  bigger shards on `fat_genoa`, no `meta.fm9`, a seekable zstd text store, and
  batch (array-job) querying instead of one interactive server.
- The Apptainer image still lacks `flask`/`gradio` (the Docker image has them),
  so the API server and UI do not run from the `.sif`.

### Smaller index without a rebuild (2026-12-30)

**Added** `scripts/full/thin_samples.cpp` and `scripts/full/thin_shards.sh`: copy finished shards with
SA/ISA sampling 256/256 instead of 64/128 (see `scripts/full/README.md`).
- Test on `hplt-4.0-046.0` (Swedish, 114 GB of text), on the Research Cloud VM: 39.0 -> 30.1 GB (-23%) in
  1 minute. 120 searches gave the same counts and the same 565 passages as the original.
- First-time latency, one user, median of 24 queries, original / thinned (range of two runs each):

| | count | 10 passages |
|---|---|---|
| two words | 23-24 / 21-22 ms | 948-957 / 1536-1708 ms |
| 16 bytes | 14-16 / 14-15 ms | 494-562 / 840-904 ms |
| 64 bytes | 32-35 / 30-31 ms | 164-184 / 238-244 ms |

- `flag-mix-v1` (17.87 TB) would become about 13.8 TB. Not run yet.
- The job was tested with small shards and a stand-in for `sbatch`, not on Snellius: resubmitting goes on
  with what is left; a cut-off file, another sampling and a converter with a bug are all refused.

**Measured: searching directly on LUMI-O** (this engine, `rclone mount` on the Research Cloud VM): a new count
takes 13 s on 1 small shard and 25-34 s on 4 shards (0.1 s from local disk), 10 passages 577 s (2 s), and a
count over all 425 shards did not finish in 7 minutes. Counts were correct. Not usable for serving.
