#!/bin/bash
#SBATCH --job-name=compare-idx
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --constraint=scratch-node
#SBATCH --time=02:00:00
#SBATCH --output=logs/serve_bench/%x-%j.out
#
# Run compare_indexes.py on two index roots after copying their data.fm9 and
# data_offset files to node-local NVMe. Reading them from GPFS was too slow:
# job 30223310 did not finish 100 queries in 2 h.
#
#   sbatch scripts/bench/compare_indexes.sh INDEX_A INDEX_B [compare_indexes.py args]
set -euo pipefail

A=${1:?usage: compare_indexes.sh INDEX_A INDEX_B [args]}
B=${2:?usage: compare_indexes.sh INDEX_A INDEX_B [args]}
shift 2
SIF=${SIF:-/projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif}
REPO=${REPO:-$SLURM_SUBMIT_DIR}
QUERIES=${QUERIES:-$REPO/logs/serve_bench/queries.json}

copy() {  # src dst
    for d in "$1"/[0-9][0-9]; do
        mkdir -p "$2/$(basename "$d")"
        cp "$d/data.fm9" "$d/data_offset" "$2/$(basename "$d")/"
    done
}
t0=$(date +%s)
copy "$A" "$TMPDIR/a"
copy "$B" "$TMPDIR/b"
echo "copied $(du -sh "$TMPDIR" | cut -f1) in $(( $(date +%s) - t0 )) s"

apptainer exec --bind /gpfs --bind "$TMPDIR" "$SIF" \
    python3 "$REPO/scripts/bench/compare_indexes.py" "$TMPDIR/a" "$TMPDIR/b" "$QUERIES" "$@"
