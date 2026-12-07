#!/bin/bash
#SBATCH --job-name=long-query
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --constraint=scratch-node
#SBATCH --time=02:00:00
#SBATCH --output=logs/serve_bench/%x-%j.out
#
# Run long_query_profile.py on one index under the same conditions as the
# lowmem serving benchmark (index on node-local NVMe, copied without filling
# the page cache; the job's --mem caps the cache).
#
#   sbatch -c 64 --mem=10G scripts/bench/long_query_profile.sh SRC
set -euo pipefail

SRC=${1:?usage: long_query_profile.sh INDEX_ROOT}
SIF=${SIF:-/projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif}
REPO=${REPO:-$SLURM_SUBMIT_DIR}
QUERIES=${QUERIES:-$REPO/logs/serve_bench/queries.json}
RES="$REPO/logs/serve_bench"
LOCAL="$TMPDIR/idx"
mkdir -p "$LOCAL"

t0=$(date +%s)
for d in "$SRC"/[0-9][0-9]; do
    s=$(basename "$d")
    mkdir -p "$LOCAL/$s"
    for f in data.fm9 data_offset; do
        dd if="$d/$f" of="$LOCAL/$s/$f" bs=64M oflag=direct status=none
    done
done
echo "copied $(du -sh "$LOCAL" | cut -f1) in $(( $(date +%s) - t0 )) s"

apptainer exec --bind /gpfs --bind "$TMPDIR" "$SIF" \
    python3 "$REPO/scripts/bench/long_query_profile.py" "$LOCAL" "$QUERIES" \
        "$RES/long_query_$SLURM_JOB_ID.jsonl" --label "$(basename "$SRC")"
