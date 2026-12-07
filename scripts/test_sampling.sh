#!/bin/bash
#SBATCH --job-name=test-sampling
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=100G
#SBATCH --constraint=scratch-node
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#
# FM-index sampling test: how much smaller does the index get with sparser
# SA / ISA samples, and how much slower do locate and extract become?
# Production is 32 / 64; tested: 32/64, 64/128, 128/256, 256/512.
#
#   1. prepare + suffix array + BWT once for one source file (text only),
#      including the step-2.4 repair; prove SA/BWT exact (scripts/bench/check_sa.cpp)
#   2. per sampling setting: build data.fm9 (scripts/bench/fm_sampling_bench.cpp)
#   3. query it memory-mapped from node-local NVMe: count, locate, snippet,
#      document; each cold (pages dropped first) and warm; default readahead
#      and MADV_RANDOM
#   4. check every result against the plain text (located positions really hold
#      the query; snippets and documents equal the text) and that all settings
#      agree; write a summary
#
# Usage: sbatch scripts/test_sampling.sh [SOURCE_FILE]
# Default source: HPLT3 nld_Latn/7_4.jsonl.zst (about 4 GB of text).
# Results: the job log and $RESULTS_DIR/test_sampling_<jobid>.json
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
SIF=${SIF:-/projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif}
SRC=$(realpath "${1:-/projects/0/hpmlprjs/$USER/datasets/nld_Latn/7_4.jsonl.zst}")
RESULTS_DIR=$(realpath -m "${RESULTS_DIR:-/projects/0/hpmlprjs/$USER/indexes/_tests}")
VARIANTS=${VARIANTS:-"32_64 64_128 128_256 256_512"}
PER_LENGTH=${PER_LENGTH:-20}
MADV=${MADV:-"0 1"}
CPUS=${SLURM_CPUS_PER_TASK:-32}
WORK="$TMPDIR/sampling_test"
OUT_JSONL="$WORK/results.jsonl"
mkdir -p "$WORK/bin" "$WORK/tmp" "$WORK/base" "$RESULTS_DIR"
: > "$OUT_JSONL"
echo "host=$(hostname) cpus=$CPUS src=$SRC work=$WORK variants=$VARIANTS"
df -h "$TMPDIR" | tail -1

run() { apptainer exec --bind /gpfs --bind "$TMPDIR" "$SIF" "$@"; }

# 1. compile one build + one query binary per setting
BENCH="$REPO/scripts/bench/fm_sampling_bench.cpp"
[ -f "$BENCH" ] || { echo "Not found: $BENCH (submit from the repo root)"; exit 1; }
for v in $VARIANTS; do
    a=${v%_*}; b=${v#*_}
    run bash -c "
        T=/infini-gram-mini/third_party
        g++ -std=c++17 -O3 -DOPENMP -fopenmp -fpermissive -DFM_BUILD -DSA_DENS=$a -DISA_DENS=$b \
            '$BENCH' -o '$WORK/bin/fm_build_$v' \
            -I\$T/parallel_sdsl/include -L\$T/parallel_sdsl/lib -l:libsdsl_omp.a -ldivsufsort -ldivsufsort64 2>/dev/null
        g++ -std=c++17 -O3 -DSA_DENS=$a -DISA_DENS=$b \
            '$BENCH' -o '$WORK/bin/fm_query_$v' \
            -I\$T/sdsl/include -L\$T/sdsl/lib -lsdsl -ldivsufsort -ldivsufsort64 -pthread 2>/dev/null"
done
run bash -c "T=/infini-gram-mini/third_party
    g++ -std=c++17 -O3 -fopenmp '$REPO/scripts/bench/check_sa.cpp' -o '$WORK/bin/check_sa' \
        -I\$T/sdsl/include -L\$T/sdsl/lib -lsdsl 2>/dev/null"
ls "$WORK/bin"

# 2. shared input: prepare + SA/BWT once (text only, metadata index not needed)
t0=$(date +%s)
run python3 - "$SRC" "$WORK" "$CPUS" <<'PY'
import os, sys
import indexing.indexing as ix
src, work, cpus = sys.argv[1], sys.argv[2], int(sys.argv[3])
spec = ix.RecordSpec(b"\xff", "text", drop_meta_keys=("xml", "seg_langs"))
ix.prepare([(src, 0, -1)], os.path.dirname(src), f"{work}/base", f"{work}/tmp", spec, 65536, cpus)
ix.build_sa_bwt(f"{work}/base", f"{work}/tmp", 90, cpus, "data")
PY
rm -f "$WORK/base/text_meta.sdsl" "$WORK/base/meta_offset"
echo "prepare + SA/BWT: $(( $(date +%s) - t0 )) s"; ls -l "$WORK/base"
CHECK_DIR="$RESULTS_DIR/sampling_${SLURM_JOB_ID:-local}"; mkdir -p "$CHECK_DIR"
echo "== check_sa (suffix array and BWT exact?)"
rc=0
OMP_NUM_THREADS=$CPUS run "$WORK/bin/check_sa" "$WORK/base/text_data.sdsl" "$WORK/base/sa_data.sdsl" \
    "$WORK/base/bwt_data.sdsl" 1000 > "$CHECK_DIR/check_sa.txt" || rc=$?
tail -1 "$CHECK_DIR/check_sa.txt"
[ "$rc" -eq 0 ] || { echo "RESULT: FAIL (suffix array or BWT not exact; see $CHECK_DIR/check_sa.txt)"; exit 1; }
# Queries: QUERIES_HEX (e.g. a saved earlier run's, for comparable numbers);
# make_queries.py has since become serve_bench's query maker (other format).
if [ -n "${QUERIES_HEX:-}" ]; then
    cp "$QUERIES_HEX" "$WORK/queries.hex"
else
    run python3 "$REPO/scripts/bench/make_queries.py" "$WORK/base/text_data.sdsl" "$WORK/queries.hex" "$PER_LENGTH"
fi
[ -s "$WORK/queries.hex" ] || { echo "no queries ($WORK/queries.hex); set QUERIES_HEX"; exit 1; }

# 3. per setting: build from a fresh copy (the build deletes its inputs), then query
for v in $VARIANTS; do
    d="$WORK/v$v"
    rm -rf "$d"; cp -r "$WORK/base" "$d"
    echo "== $v: build"
    OMP_NUM_THREADS=$CPUS run "$WORK/bin/fm_build_$v" "$d" | tail -1 | tee "$WORK/build_$v.json"
    ls -l "$d"
    for madv in $MADV; do
        echo "== $v: query (madv_random=$madv)"
        run "$WORK/bin/fm_query_$v" "$d" "$WORK/queries.hex" "$madv" "$WORK/base/text_data.sdsl" \
            2> "$WORK/mismatch_${v}_$madv.txt" | tee -a "$OUT_JSONL" | cut -c1-400
        grep '^Q ' "$WORK/mismatch_${v}_$madv.txt" | head -20 || true
    done
    # keep only the index files for later settings' disk space
    rm -f "$d"/*.sdsl
done

cp "$WORK"/mismatch_*.txt "$WORK/queries.hex" "$RESULTS_DIR/" 2>/dev/null || true
mkdir -p "$RESULTS_DIR/sampling_${SLURM_JOB_ID:-local}"
mv "$RESULTS_DIR"/mismatch_*.txt "$RESULTS_DIR/queries.hex" "$RESULTS_DIR/sampling_${SLURM_JOB_ID:-local}/" 2>/dev/null || true

# 4. summary
run python3 - "$OUT_JSONL" "$WORK" "$RESULTS_DIR/test_sampling_${SLURM_JOB_ID:-local}.json" "$SRC" <<'PY'
import json, math, os, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
work, out, src = sys.argv[2], sys.argv[3], sys.argv[4]
builds = {}
for r in rows:
    v = f"{r['sa_dens']}_{r['isa_dens']}"
    p = os.path.join(work, f"build_{v}.json")
    if v not in builds and os.path.exists(p):
        builds[v] = json.loads(open(p).read().strip().splitlines()[-1])

def project(r, text_bytes):
    """data.fm9 bytes per text byte for a shard of text_bytes: the wavelet tree
    scales with the text; samples store log2(n)-bit values."""
    n = r["text_len"]
    wt = r["wt_bytes"] / n
    other = (r["file_bytes"] - r["wt_bytes"] - r["sa_sample_bytes"] - r["isa_sample_bytes"]) / n
    bits = math.ceil(math.log2(text_bytes))
    return wt + other + (1 / r["sa_dens"] + 1 / r["isa_dens"]) * bits / 8

hashes = {r["results_hash"] for r in rows}
bad = {f"{r['sa_dens']}/{r['isa_dens']} madv={int(r['madv_random'])}": r.get("text_check") for r in rows}
text_ok = all(c is not None and c["locate_bad"] + c["snippet_bad"] + c["snippet_par_bad"] + c["doc_bad"] == 0
              for c in bad.values())
summary = {"source": src, "host": os.uname().nodename, "identical_results": len(hashes) == 1,
           "text_check_ok": text_ok, "builds": builds, "runs": rows}
print(f"\nidentical results across settings: {len(hashes) == 1}")
print("results vs plain text (mismatches):")
for k, c in bad.items():
    print(f"  {k:>18}: {c}")
print(f"{'setting':>9} {'madv':>4} {'B/text B':>8} {'@47GB':>6} {'@220GB':>6} | "
      f"{'cold ms p50/p90':>17} count | locate | snippet_par | doc(par)  || warm p50 ms: count locate snip_par doc")
for r in rows:
    c, w = r["cold"], r["warm"]
    f = lambda s, k: f"{s[k]['p50_ms']:.1f}/{s[k]['p90_ms']:.1f} ({s[k]['mean_majflt']:.0f}maj,{s[k]['mean_minflt']:.0f}min)"
    print(f"{r['sa_dens']:>4}/{r['isa_dens']:<4} {int(r['madv_random']):>4} {r['bytes_per_text_byte']:8.3f} "
          f"{project(r, 47e9):6.3f} {project(r, 220e9):6.3f} | {f(c,'count')} | {f(c,'locate')} | "
          f"{f(c,'snippet_par')} | {f(c,'doc')} || "
          f"{w['count']['p50_ms']:.2f} {w['locate']['p50_ms']:.2f} {w['snippet_par']['p50_ms']:.2f} {w['doc']['p50_ms']:.2f}")
summary["projected_bytes_per_text_byte"] = {
    f"{r['sa_dens']}_{r['isa_dens']}": {"47GB": round(project(r, 47e9), 4), "220GB": round(project(r, 220e9), 4)}
    for r in rows}
open(out, "w").write(json.dumps(summary, indent=1))
print("summary ->", out)
ok = len(hashes) == 1 and text_ok
print("RESULT:", "PASS" if ok else
      f"FAIL (settings agree: {len(hashes) == 1}; all results match the text: {text_ok})")
sys.exit(0 if ok else 1)
PY
