#!/bin/bash
#SBATCH --job-name=fm-build-test
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=110G
#SBATCH --constraint=scratch-node
#SBATCH --time=01:00:00
#SBATCH --output=logs/fm_build/%x-%j.out
#
# Step 3 (FM-index build) speed-up check: build the FM index of one input
# with the container's cpp_indexing ("old") and with one compiled in this job
# from the repo's third_party/parallel_sdsl headers ("new"), from identical
# copies of the step 1-2 outputs; time both and byte-compare data.fm9 and
# meta.fm9. The patched code must give identical files.
#
#   sbatch scripts/bench/fm_build_test.sh [SOURCE_FILE] [old|new|both]
#
# Step 1-2 outputs are cached in /scratch-shared/$USER/fmtest/<source name>
# (the first run makes them). Default source: HPLT3 nld_Latn/7_4.jsonl.zst
# (4.0 GB text, 1.5 GB metadata). NOCACHE=1: neither read nor write the cache
# (for big inputs, whose step 1-2 outputs are hundreds of GB).
set -euo pipefail

SIF=${SIF:-/projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif}
REPO=${REPO:-$SLURM_SUBMIT_DIR}
SRC=$(realpath "${1:-/projects/0/hpmlprjs/$USER/datasets/nld_Latn/7_4.jsonl.zst}")
RUNS=${2:-both}
CPUS=${SLURM_CPUS_PER_TASK:-64}
CACHE=/scratch-shared/$USER/fmtest/$(basename "$SRC" | sed 's/\.jsonl.*//')
WORK="$TMPDIR/fmtest"
mkdir -p "$WORK" "$(dirname "$CACHE")"
echo "host=$(hostname) cpus=$CPUS src=$SRC cache=$CACHE runs=$RUNS"

run() { apptainer exec --bind /gpfs --bind "$TMPDIR" "$SIF" "$@"; }

# New binary, from the repo headers (same flags as scripts/infini_gram_mini.def).
run bash -c "cd '$REPO/infini-gram-mini/indexing' && g++ -std=c++17 -O3 -DOPENMP -fopenmp -fpermissive \
    cpp/indexing.cpp -o '$WORK/cpp_indexing_new' \
    -I'$REPO/third_party/parallel_sdsl/include' \
    -L/infini-gram-mini/third_party/parallel_sdsl/lib -l:libsdsl_omp.a -ldivsufsort -ldivsufsort64"

# Step 1-2 outputs: from the cache, or made once.
if [ -n "${NOCACHE:-}" ] || [ ! -f "$CACHE/done" ]; then
    run python3 - "$SRC" "$WORK/base" "$WORK/tmp" "$CPUS" <<'PY'
import os, sys, time
import indexing.indexing as ix
src, base, tmp, cpus = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
os.makedirs(base, exist_ok=True); os.makedirs(tmp, exist_ok=True)
spec = ix.RecordSpec(b"\xff", "text", drop_meta_keys=("xml", "seg_langs"))
t = time.time()
ix.prepare([(src, 0, -1)], os.path.dirname(src), base, tmp, spec, 65536, cpus)
for mode in ("data", "meta"):
    ix.build_sa_bwt(base, tmp, 100, cpus, mode)
    ix.repair_sa(base, cpus, mode)
print(f"prepare + SA/BWT: {time.time() - t:.1f} s", flush=True)
PY
    [ -n "${NOCACHE:-}" ] || { rm -rf "$CACHE"; cp -r "$WORK/base" "$CACHE"; touch "$CACHE/done"; }
else
    cp -r "$CACHE" "$WORK/base"; rm -f "$WORK/base/done"
fi
ls -la "$WORK/base"

[ "$RUNS" = both ] && RUNS="old new"
for name in $RUNS; do
    rm -rf "$WORK/$name"; cp -r --reflink=auto "$WORK/base" "$WORK/$name"
    bin=/infini-gram-mini/src/indexing/cpp/cpp_indexing
    [ "$name" = new ] && bin="$WORK/cpp_indexing_new"
    echo "== $name: $bin"
    run python3 - "$bin" "$WORK/$name" "$CPUS" <<'PY'
import os, resource, subprocess, sys, time
binary, d, cpus = sys.argv[1], sys.argv[2], sys.argv[3]
t = time.time()
p = subprocess.run([binary, d], env={**os.environ, "OMP_NUM_THREADS": cpus},
                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
for line in p.stdout.splitlines():
    print("  " + line)
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2
print(f"total: {time.time() - t:.1f} s, peak RSS {rss:.1f} GiB, exit {p.returncode}", flush=True)
sys.exit(p.returncode)
PY
    find "$WORK/$name" -type f ! -name '*.fm9' -delete  # keep disk use to ~2 copies
done

if [ -d "$WORK/old" ] && [ -d "$WORK/new" ]; then
    ok=1
    for f in data.fm9 meta.fm9; do
        if cmp -s "$WORK/old/$f" "$WORK/new/$f"; then echo "$f: IDENTICAL"; else echo "$f: DIFFERENT"; ok=0; fi
    done
    [ $ok = 1 ] && echo "RESULT: PASS" || { echo "RESULT: FAIL"; exit 1; }
fi
