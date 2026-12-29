#!/bin/bash
# Download complete HPLT 4.0 languages of the flag-mix-v1 index (1.27 TB) from
# LUMI-O to this VM, e.g. after a reboot or pause wiped /mnt/scratch. Safe to
# run again: files that are already complete are skipped.
#
#   bash deploy/research-cloud/download_hplt4.sh [DEST]
#   DEST defaults to /mnt/scratch/index/hplt-4.0 (= INDEX_DIR in .env)
#
# Uses the rclone remote lumi-465002530-private if it is configured. Otherwise
# it asks for a LUMI-O key (make one at https://auth.lumidata.eu, project
# 465002530), which is used for this run only and not saved.
set -euo pipefail

DEST=${1:-/mnt/scratch/index/hplt-4.0}
REMOTE=lumi-465002530-private
BUCKET_PATH=oellm-index-thomas/flag-mix-v1/shards
BYTES=1266583449451
FILES=140

# Build units per language: every HPLT 4.0 file of these languages in the flag
# release. Unit 032 was rebuilt per language: 032-bylang.1 is Norwegian Nynorsk,
# left out here because that language is not complete yet.
UNITS=(
    "031.* 032.0 032-bylang.0"      # nld
    "046.*"                         # swe
    "003.* 004.*"                   # ces
    "012.* 013.* 014.* 015.* 016.* 017.* 018.*"  # eng
)

command -v rclone > /dev/null || { sudo apt-get update; sudo apt-get install -y rclone; }

if ! rclone listremotes | grep -qx "$REMOTE:"; then
    REMOTE=lumio
    read -rp "LUMI-O access key: " AK
    read -rsp "LUMI-O secret key: " SK; echo
    export RCLONE_CONFIG_LUMIO_TYPE=s3 RCLONE_CONFIG_LUMIO_PROVIDER=Ceph \
        RCLONE_CONFIG_LUMIO_ENDPOINT=https://lumidata.eu \
        RCLONE_CONFIG_LUMIO_ACCESS_KEY_ID="$AK" \
        RCLONE_CONFIG_LUMIO_SECRET_ACCESS_KEY="$SK"
fi
SRC="$REMOTE:$BUCKET_PATH"

# Docker may have recreated the wiped folder as root.
mkdir -p "$DEST" 2> /dev/null || sudo mkdir -p "$DEST"
[ -w "$DEST" ] || sudo chown "$(id -u):$(id -g)" "$DEST"

set -f  # keep the * in the unit names
for units in "${UNITS[@]}"; do
    include=()
    for u in $units; do include+=(--include "hplt-4.0-$u/**"); done
    echo "== $(date +%T) units $units"
    # rclone compares size and md5 of every file after the transfer.
    rclone copy "$SRC" "$DEST" "${include[@]}" --transfers 6 \
        --multi-thread-streams 12 --stats 1m --stats-one-line --stats-log-level NOTICE
done

read -r files bytes < <(find "$DEST" -type f -printf '%s\n' |
    awk '{s += $1} END {printf "%d %.0f\n", NR, s}')
[ "$files" = "$FILES" ] && [ "$bytes" = "$BYTES" ] ||
    { echo "FAIL: $files files, $bytes bytes (want $FILES, $BYTES)"; exit 1; }

echo "OK: $files files, $bytes bytes. Now (re)start the API:"
echo "  cd $(cd "$(dirname "$0")" && pwd) && docker compose up -d --force-recreate api"
