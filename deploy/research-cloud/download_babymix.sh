#!/bin/bash
# Download the baby-mix9 index (297 GB) from LUMI-O to this VM, e.g. after a
# reboot or pause wiped /mnt/scratch. Safe to run again: files that are already
# complete are skipped.
#
#   bash deploy/research-cloud/download_babymix.sh [DEST]
#   DEST defaults to /mnt/scratch/index/baby-mix9 (= INDEX_DIR in .env)
#
# Uses the rclone remote lumi-465002530-private if it is configured. Otherwise
# it asks for a LUMI-O key (make one at https://auth.lumidata.eu, project
# 465002530), which is used for this run only and not saved.
set -euo pipefail

DEST=${1:-/mnt/scratch/index/baby-mix9}
REMOTE=lumi-465002530-private
BUCKET_PATH=oellm-index-thomas/baby-test-300gb/baby-mix9
BYTES=297232851245
FILES=45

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

echo "== copy $SRC -> $DEST"
rclone copy "$SRC" "$DEST" --transfers 8 --multi-thread-streams 4 -P

echo "== check against LUMI-O (reads every file, takes a while)"
rclone check "$SRC" "$DEST" --one-way -P

read -r files bytes < <(find "$DEST" -type f -printf '%s\n' |
    awk '{s += $1} END {printf "%d %.0f\n", NR, s}')
[ "$files" = "$FILES" ] && [ "$bytes" = "$BYTES" ] ||
    { echo "FAIL: $files files, $bytes bytes (want $FILES, $BYTES)"; exit 1; }

echo "OK: $files files, $bytes bytes. Now (re)start the API:"
echo "  cd $(cd "$(dirname "$0")" && pwd) && docker compose up -d --force-recreate api"
