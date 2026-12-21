#!/bin/bash
#SBATCH --job-name=index-shard
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --constraint=scratch-node
#SBATCH --time=06:00:00
#
# Builds ONE index shard (= $SLURM_ARRAY_TASK_ID) on node-local NVMe ($TMPDIR),
# then copies only the files the query engine needs to $OUT_DIR/NN/.
# Line ranges come from $OUT_DIR/shards.json, written once by the plan job.
#
# Do not sbatch this directly: use scripts/submit_index.sh, which sets
#   SIF DATA_DIR OUT_DIR NUM_SHARDS   (required)
#   CPUS (default 64)  MEM in GiB (default 300)  EXTRA_ARGS INDEXING_PY (optional)
#   REPO IGM_RUNTIME IGM_NATIVE (how to run the container: scripts/lib/igm_exec.sh)
set -euo pipefail

# Settings come from the job.env file submit_index.sh writes (argument 1).
# Relying on sbatch's environment export did not work on Snellius: the
# variables were unset inside array tasks.
if [ $# -ge 1 ]; then
    # shellcheck source=/dev/null
    source "$1"
fi

: "${SIF:?set SIF}" "${DATA_DIR:?set DATA_DIR}" "${OUT_DIR:?set OUT_DIR}" "${NUM_SHARDS:?set NUM_SHARDS}"
CPUS=${CPUS:-64}
MEM=${MEM:-300}
EXTRA_ARGS=${EXTRA_ARGS:-}

SID=${SLURM_ARRAY_TASK_ID:?run as an array job}
SID2=$(printf "%02d" "$SID")
FINAL="$OUT_DIR/$SID2"
LOCAL="$TMPDIR/index"

if [ -f "$FINAL/data.fm9" ] && [ -f "$FINAL/manifest.json" ]; then
    echo "Shard $SID2 already in $FINAL, nothing to do."
    exit 0
fi

echo "Shard $SID2 on $(hostname): local=$LOCAL final=$FINAL cpus=$CPUS mem=${MEM}G"
mkdir -p "$LOCAL"
df -h "$TMPDIR"
free -g

# shellcheck source=lib/igm_exec.sh
source "${REPO:?set REPO}/scripts/lib/igm_exec.sh"
echo "runtime $(igm_runtime)"
# INDEXING_PY (optional): an indexing.py to run instead of the container's
# (fixes without rebuilding the container).
export IGM_BIND_PY=${INDEXING_PY:-}
[ -n "$IGM_BIND_PY" ] && echo "indexing.py from $IGM_BIND_PY"

# /projects and /scratch-shared are symlinks into /gpfs, which is bound.
# shellcheck disable=SC2086  # EXTRA_ARGS is intentionally word-split
igm_exec python3 -m indexing.indexing \
        --data_dir "$DATA_DIR" \
        --save_dir "$LOCAL" \
        --plan_file "$OUT_DIR/shards.json" \
        --num_shards "$NUM_SHARDS" \
        --shard_id "$SID" \
        --mem "$MEM" \
        --cpus "$CPUS" \
        $EXTRA_ARGS

SRC="$LOCAL/$SID2"
if [ ! -f "$SRC/data.fm9" ]; then
    echo "Shard $SID2: no index produced (shard id beyond the plan?), nothing copied."
    exit 0
fi

# Copy to a temp name, then rename, so a half-copied shard never looks complete.
mkdir -p "$OUT_DIR"
rm -rf "$FINAL.partial"
mkdir -p "$FINAL.partial"
for f in data.fm9 data_offset meta.fm9 meta_offset manifest.json; do
    cp "$SRC/$f" "$FINAL.partial/$f"
done
rm -rf "$FINAL"
mv "$FINAL.partial" "$FINAL"
echo "Shard $SID2 copied to $FINAL:"
ls -l "$FINAL"
