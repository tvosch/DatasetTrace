#!/bin/bash
#SBATCH --job-name=serve-bench
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --constraint=scratch-node
#SBATCH --time=02:00:00
#SBATCH --output=logs/serve_bench/%x-%j.out
#
# Mock query VM: copy an index to node-local NVMe and run serve_bench.py on it.
#
#   sbatch --exclusive          scripts/bench/serve_bench.sh ram
#   sbatch -c 64 --mem=24G      scripts/bench/serve_bench.sh lowmem
#   sbatch -c 64 --mem=10G      scripts/bench/serve_bench.sh lowmem \
#       /scratch-shared/$USER/indexes/hplt3-nld-big4 "1 8" 1,2,4
#   sbatch -c 64 --mem=10G      scripts/bench/serve_bench.sh lowmem \
#       /scratch-shared/$USER/indexes/hplt3-nld-big4 8 - \
#       --classes b256,b1024 --modes plain,split
#
# Arguments: MODE [SRC] [PROCS] [SCALING] [serve_bench.py args...]
# ("-" for SCALING: no scaling runs). Settings are arguments, not
# environment variables: sbatch did not pass PROCS through to job 30216708.
#
# ram:    whole node; the copy leaves the index in the page cache, so queries
#         never wait for the disk (best case, CPU-bound).
# lowmem: the job's memory limit (page cache included) is far smaller than the
#         index, and the copy bypasses the page cache (dd oflag=direct), so
#         queries read the NVMe like a VM whose index is much bigger than RAM
#         (24 GB for 205 GB is ~12%; 52 TB on a 1-2 TB VM would be 2-4%).
#
# SRC: index root (default hplt3-nld-v2). PROCS: worker-process counts, run
# one after the other (default "1"). SCALING: shard counts for the scaling
# runs (default 1,5,20). SIF and QUERIES may be set in the environment, and
# ENGINE_BUILD=1: compile the query engine from this repo's
# infini-gram-mini/engine (in the container, same flags as its own build)
# and benchmark that one instead of the container's.
# IGM_RUNTIME (default auto): how to run the container, see
# scripts/lib/igm_exec.sh. With native, the engine compile runs under proot.
# COPIES=N (default 1): put N copies of every shard on the NVMe, numbered
# 00, 01, ... (pass it with sbatch --export=ALL,COPIES=N). Each copy is its own
# file, so copies share no page cache: 10 copies of a 49 GB shard behave like a
# 490 GB index for I/O, though every query matches in every copy.
# Results: logs/serve_bench/.
set -euo pipefail

MODE=${1:?usage: serve_bench.sh ram|lowmem [SRC] [PROCS] [SCALING]}
SRC=${2:-/scratch-shared/$USER/indexes/hplt3-nld-v2}
SIF=${SIF:-/projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif}
REPO=${REPO:-$SLURM_SUBMIT_DIR}
# shellcheck source=../lib/igm_exec.sh
source "$REPO/scripts/lib/igm_exec.sh"
QUERIES=${QUERIES:-$REPO/logs/serve_bench/queries.json}
PROCS=${3:-1}
SCALING=${4:-1,5,20}
[ "$SCALING" = - ] && SCALING=
shift $(( $# < 4 ? $# : 4 ))
RES="$REPO/logs/serve_bench"
LOCAL="$TMPDIR/idx"
mkdir -p "$RES" "$LOCAL"

echo "mode $MODE on $(hostname), runtime $(igm_runtime), cpus $(nproc), src $SRC, copies ${COPIES:-1}, procs '$PROCS', scaling $SCALING"
# The limit sits on the job's cgroup, a parent of this step's; print the chain.
cg=$(sed -n 's/^0:://p' /proc/self/cgroup)
while [ -n "$cg" ] && [ "$cg" != / ]; do
    echo "memory.max $(cat "/sys/fs/cgroup$cg/memory.max" 2>/dev/null || echo ?) $cg"
    cg=$(dirname "$cg")
done
df -h "$TMPDIR"

COPIES=${COPIES:-1}
t0=$(date +%s)
n=0
for d in "$SRC"/[0-9][0-9]; do
    first=
    for ((c = 0; c < COPIES; c++)); do
        s=$(printf "%02d" "$n"); n=$((n + 1))
        mkdir -p "$LOCAL/$s"
        # Later copies come from the first local copy, not from GPFS.
        from=${first:-$d}
        for f in data.fm9 data_offset; do
            if [ "$MODE" = lowmem ]; then
                dd if="$from/$f" of="$LOCAL/$s/$f" bs=64M iflag=direct oflag=direct status=none
            else
                cp "$from/$f" "$LOCAL/$s/$f"
            fi
        done
        first=${first:-$LOCAL/$s}
    done
done
echo "copied $(du -sh "$LOCAL" | cut -f1) ($n shards, $COPIES copies each) in $(( $(date +%s) - t0 )) s"

if [ -n "${ENGINE_BUILD:-}" ]; then
    mkdir -p "$TMPDIR/igm"
    cp -r "$REPO/infini-gram-mini/engine" "$TMPDIR/igm/"
    # The compiler is not patched for the native runtime: use proot there.
    rt=$(igm_runtime); [ "$rt" = native ] && rt=proot
    IGM_RUNTIME=$rt igm_exec bash -c "cd '$TMPDIR/igm/engine' &&
        c++ -std=c++17 -O3 -shared -fPIC \$(python3.12 -m pybind11 --includes) src/cpp_engine.cpp \
            -o src/cpp_engine\$(python3.12-config --extension-suffix) \
            -I/infini-gram-mini/third_party/sdsl/include -L/infini-gram-mini/third_party/sdsl/lib \
            -lsdsl -ldivsufsort -ldivsufsort64 -pthread"
    export ENGINE_ROOT="$TMPDIR/igm"
    echo "engine compiled from $REPO/infini-gram-mini/engine"
fi
free -g

vmstat -t 10 > "$RES/vmstat_${MODE}_$SLURM_JOB_ID.txt" &
VM=$!
for P in $PROCS; do
    IGM_ENV=(${ENGINE_ROOT:+ENGINE_ROOT="$ENGINE_ROOT"})
    igm_exec python3 "$REPO/scripts/bench/serve_bench.py" "$LOCAL" "$QUERIES" \
            "$RES/results_${MODE}_$SLURM_JOB_ID.jsonl" --label "${MODE}_$(basename "$SRC")_x${COPIES}_p$P" \
            --scaling "$SCALING" --procs "$P" "$@"
done
kill "$VM"
free -g
echo done
