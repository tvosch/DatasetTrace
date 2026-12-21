#!/bin/bash
# Copy a file or directory from Snellius to LUMI-O with rclone, as a Slurm job.
# Run it with bash, not sbatch: it submits itself with the settings below.
#
#   bash scripts/lumi/rclone_copy.sh SRC [DEST]
#   ACCOUNT=myacct TIME=4:00:00 bash scripts/lumi/rclone_copy.sh /scratch-shared/$USER/indexes/baby-mix9
#
# SRC   file or directory (symlinks are followed)
# DEST  path inside the bucket (default: basename of a directory, bucket root for a file)
ACCOUNT=${ACCOUNT:-}                       # Slurm account, empty = your default
PARTITION=${PARTITION:-rome}
TIME=${TIME:-12:00:00}
CPUS=${CPUS:-32}                           # rome: 1/4 node minimum
REMOTE=${REMOTE:-lumi-465002530-private}   # never -public for non-public data
BUCKET=${BUCKET:-oellm-index-thomas}
TRANSFERS=${TRANSFERS:-8}                  # files at once
CHUNK=${CHUNK:-128M}                       # multipart part size
CONCURRENCY=${CONCURRENCY:-8}              # parts at once per file (RAM ~ TRANSFERS*CONCURRENCY*CHUNK)

set -euo pipefail
SRC=$(realpath "${1:?usage: bash rclone_copy.sh SRC [DEST]}")
if [ -d "$SRC" ]; then DEST=${2-$(basename "$SRC")}; else DEST=${2-}; fi

if [ -z "${SLURM_JOB_ID:-}" ]; then
    mkdir -p logs/rclone
    exec sbatch ${ACCOUNT:+--account=$ACCOUNT} --partition="$PARTITION" --time="$TIME" \
        --ntasks=1 --cpus-per-task="$CPUS" --job-name=rclone-lumio \
        --output=logs/rclone/%x-%j.out --export=ALL "$0" "$SRC" "$DEST"
fi

TARGET="$REMOTE:$BUCKET${DEST:+/$DEST}"
echo "$(date) $SRC -> $TARGET on $(hostname)"
rclone copy "$SRC" "$TARGET" -L --transfers "$TRANSFERS" --checkers 16 \
    --s3-chunk-size "$CHUNK" --s3-upload-concurrency "$CONCURRENCY" \
    --stats 1m --stats-one-line -v
# Size and md5 of every source file must match (reads all local data once).
rclone check "$SRC" "$TARGET" -L --one-way --checkers 16
echo "$(date) OK: $SRC -> $TARGET"
