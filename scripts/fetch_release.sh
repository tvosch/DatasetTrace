#!/bin/bash
#SBATCH --job-name=fetch-release
#SBATCH --partition=staging
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=logs/fetch/%x-%j.out
#
# Download files of an OpenEuroLLM training-data collection (public, at
# data.openeurollm.eu) listed in its manifest, by regular expression on the
# path, and check each against the manifest's md5.
#
#   sbatch scripts/fetch_release.sh REGEX [DEST] [COLLECTION]
#   e.g. sbatch scripts/fetch_release.sh '^hplt-3.0/release/nld_Latn/'
#
# DEST (default /scratch-shared/$USER/openeurollm/<collection>) gets the
# manifest paths below it. COLLECTION: baby (default) or flag. Files that
# exist with the right size and md5 are skipped; DRY=1 only lists the
# selection. Each file is fetched in PARTS byte ranges at once (default 16).
# The manifest is the collection's manifest.json on GitHub
# (OpenEuroLLM/training-data-collection), one JSON object per line.
set -euo pipefail

REGEX=${1:?usage: fetch_release.sh REGEX [DEST] [COLLECTION]}
COLL=${3:-baby}
DEST=${2:-/scratch-shared/$USER/openeurollm/$COLL}
PARTS=${PARTS:-16}
MANIFEST_URL=https://raw.githubusercontent.com/OpenEuroLLM/training-data-collection/main/$COLL/manifest.json
mkdir -p "$DEST"
curl -fsSL "$MANIFEST_URL" -o "$DEST/manifest.json"

# Selection: "url<TAB>path<TAB>size<TAB>md5" per file.
LIST=$(python3 - "$DEST/manifest.json" "$REGEX" <<'PY'
import json, re, sys
rx = re.compile(sys.argv[2])
for line in open(sys.argv[1]):
    if line.strip():
        r = json.loads(line)
        if rx.search(r["path"]):
            print(f'{r["url"]}\t{r["path"]}\t{r["size"]}\t{r["md5"]}')
PY
)
[ -n "$LIST" ] || { echo "no manifest path matches $REGEX"; exit 1; }
echo "$LIST" | awk -F'\t' '{n++; s+=$3; print $2, $3} END {printf "%d file(s), %.1f GB -> '"$DEST"'\n", n, s/1e9}'
[ -n "${DRY:-}" ] && exit 0

fail=0
while IFS=$'\t' read -r url path size md5; do
    out="$DEST/$path"
    mkdir -p "$(dirname "$out")"
    if [ -f "$out" ] && [ "$(stat -c %s "$out")" = "$size" ] && [ -f "$out.md5ok" ]; then
        echo "skip $path (done)"; continue
    fi
    rm -f "$out.md5ok"
    t0=$(date +%s)
    truncate -s "$size" "$out"
    step=$(( (size + PARTS - 1) / PARTS ))
    pids=()
    for ((k = 0; k < PARTS; k++)); do
        a=$(( k * step )); b=$(( a + step - 1 )); [ $b -ge $size ] && b=$(( size - 1 ))
        [ $a -ge $size ] && break
        # Each range is written in place at its offset; curl retries on its own.
        ( curl -fsSL --retry 10 --retry-all-errors --retry-delay 5 -r "$a-$b" "$url" |
          dd of="$out" bs=4M seek="$a" oflag=seek_bytes conv=notrunc status=none ) &
        pids+=($!)
    done
    ok=1
    for p in "${pids[@]}"; do wait "$p" || ok=0; done
    t1=$(date +%s)
    got=$(md5sum "$out" | cut -d' ' -f1)
    if [ $ok = 1 ] && [ "$got" = "$md5" ]; then
        touch "$out.md5ok"
        awk -v s="$size" -v t=$((t1 - t0)) -v p="$path" 'BEGIN {printf "ok   %s: %.1f GB in %d s (%.0f MB/s)\n", p, s/1e9, t, s/1e6/(t>0?t:1)}'
    else
        echo "FAIL $path (curl ok=$ok, md5 $got, expected $md5)"; fail=1
    fi
done <<< "$LIST"
exit $fail
