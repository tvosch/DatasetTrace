#!/bin/bash
# Submit a full index build: one plan job, then one array task per shard.
#
# Usage:
#   scripts/submit_index.sh NAME DATA_DIR NUM_SHARDS [indexing args ...]
#
# Example (HPLT3 Dutch, 20 shards of ~12-16 GB compressed input each):
#   scripts/submit_index.sh hplt3-nld /projects/0/hpmlprjs/$USER/datasets/nld_Latn 26 \
#       --drop_meta_keys xml seg_langs
#
# Environment overrides:
#   SIF          container (default /projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif)
#   INDEX_ROOT   output root (default /projects/0/hpmlprjs/$USER/indexes); shards go to INDEX_ROOT/NAME/NN
#   CPUS MEM     per array task (defaults 64 and 300 GiB)
#   MAX_PARALLEL array tasks running at once (default 8)
#   PARTITION TIME  for the array tasks (defaults genoa, 06:00:00). Big shards
#                need fat_genoa (1.4 TiB RAM): e.g. PARTITION=fat_genoa
#                TIME=24:00:00 CPUS=192 MEM=1300 for ~160 GB of text per shard.
#   INDEXING_PY  an indexing.py to bind over the container's (e.g. this repo's
#                infini-gram-mini/indexing/indexing.py, for fixes not yet in the SIF)
#   IGM_RUNTIME  apptainer | native | proot | auto (default auto: native when
#                Apptainer cannot run); IGM_NATIVE the tree for native/proot.
#                See scripts/lib/igm_exec.sh and scripts/make_native_rootfs.sh.
#   DRY=1        print the sbatch commands instead of submitting
#
# Runs one dry run on the login node (file sizes only, under a second).
set -euo pipefail

if [ $# -lt 3 ]; then
    sed -n '2,20p' "$0"
    exit 1
fi

NAME=$1
DATA_DIR=$(realpath "$2")
NUM_SHARDS=$3
shift 3
EXTRA_ARGS="$*"

REPO=$(cd "$(dirname "$0")/.." && pwd)
SIF=${SIF:-/projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif}
INDEX_ROOT=${INDEX_ROOT:-/projects/0/hpmlprjs/$USER/indexes}
OUT_DIR=$(realpath -m "$INDEX_ROOT/$NAME")
CPUS=${CPUS:-64}
MEM=${MEM:-300}
MAX_PARALLEL=${MAX_PARALLEL:-8}
PARTITION=${PARTITION:-genoa}
TIME=${TIME:-06:00:00}

# shellcheck source=lib/igm_exec.sh
source "$REPO/scripts/lib/igm_exec.sh"
RUNTIME=$(igm_runtime)
if [ "$RUNTIME" = apptainer ]; then
    [ -f "$SIF" ] || { echo "Container not found: $SIF (build it with scripts/build_apptainer.sh)"; exit 1; }
fi
[ -d "$DATA_DIR" ] || { echo "Not a directory: $DATA_DIR"; exit 1; }

N=$(IGM_BIND_PY=${INDEXING_PY:-} igm_exec python3 -m indexing.indexing \
        --data_dir "$DATA_DIR" --num_shards "$NUM_SHARDS" --dry_run 2>/dev/null)
echo "$NAME: $N shard(s) from $DATA_DIR -> $OUT_DIR (runtime $RUNTIME)"
echo "  indexing args: ${EXTRA_ARGS:-<none>}"

# Settings for the array tasks go in a file next to the output; each task
# sources it (environment export to array tasks was not reliable here).
ENV_FILE="$OUT_DIR/job.env"
write_env() {
    {
        printf 'SIF=%q\n' "$SIF"
        printf 'DATA_DIR=%q\n' "$DATA_DIR"
        printf 'OUT_DIR=%q\n' "$OUT_DIR"
        printf 'NUM_SHARDS=%q\n' "$NUM_SHARDS"
        printf 'CPUS=%q\n' "$CPUS"
        printf 'MEM=%q\n' "$MEM"
        printf 'EXTRA_ARGS=%q\n' "$EXTRA_ARGS"
        printf 'INDEXING_PY=%q\n' "${INDEXING_PY:-}"
        printf 'REPO=%q\n' "$REPO"
        printf 'IGM_RUNTIME=%q\n' "${IGM_RUNTIME:-auto}"
        printf 'IGM_NATIVE=%q\n' "$IGM_NATIVE"
    } > "$ENV_FILE"
}

PLAN_CMD=(sbatch --parsable
    --job-name="plan-$NAME" --partition=genoa
    --cpus-per-task=24 --mem=40G --time=01:00:00
    --output="$REPO/logs/%x-%j.out"
    --wrap="source $ENV_FILE && source $REPO/scripts/lib/igm_exec.sh && \
IGM_BIND_PY=\$INDEXING_PY igm_exec python3 -m indexing.indexing \
--data_dir $DATA_DIR --num_shards $NUM_SHARDS --plan_file $OUT_DIR/shards.json \
--plan_only --cpus 24")
ARRAY_CMD=(sbatch --parsable
    --job-name="index-$NAME"
    --array="0-$((N - 1))%$MAX_PARALLEL"
    --partition="$PARTITION" --time="$TIME"
    --output="$REPO/logs/%x-%A_%a.out"
    "$REPO/scripts/index_array.sh" "$ENV_FILE")

if [ "${DRY:-0}" = 1 ]; then
    echo "DRY=1, would run:"
    printf '  %q' "${PLAN_CMD[@]}"; echo
    printf '  %q' "${ARRAY_CMD[@]:0:1}" --dependency=afterok:'<plan job>' "${ARRAY_CMD[@]:1}"; echo
    exit 0
fi

mkdir -p "$OUT_DIR" "$REPO/logs"
write_env
PLAN_JOB=$("${PLAN_CMD[@]}")
ARRAY_JOB=$("${ARRAY_CMD[0]}" --dependency="afterok:$PLAN_JOB" "${ARRAY_CMD[@]:1}")
echo "plan job:  $PLAN_JOB"
echo "array job: $ARRAY_JOB (0-$((N - 1)), at most $MAX_PARALLEL at once)"
echo "logs:      $REPO/logs/"
