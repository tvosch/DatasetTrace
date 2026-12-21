#!/bin/bash
# Unpack the infini-gram-mini container into a directory whose programs run
# directly on the host, without Apptainer (for when Apptainer cannot start,
# e.g. user namespaces switched off: sysctl user.max_user_namespaces = 0).
#
#   scripts/make_native_rootfs.sh [SIF] [DEST]
#
# DEST/rootfs is the container's file tree. Python and the indexing binaries
# in it are patched (patchelf) to use the container's own loader and
# libraries, so they do not mix with the host's older glibc. DEST/bin holds
# python3 links for PATH. Everything else (compilers etc.) stays unpatched;
# run those under proot (scripts/lib/igm_exec.sh, IGM_RUNTIME=proot).
#
# The patched paths are absolute: after moving DEST, run this again.
# Default DEST is on /scratch-shared, which is purged after ~14 days unused.
set -euo pipefail

SIF=${1:-/projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif}
DEST=$(realpath -m "${2:-/scratch-shared/$USER/containers/igm_native}")
UNSQUASHFS=/usr/libexec/apptainer/bin/unsquashfs

[ -f "$SIF" ] || { echo "Container not found: $SIF"; exit 1; }
[ -e "$DEST" ] && { echo "$DEST exists; remove it first or pick another DEST"; exit 1; }
command -v patchelf > /dev/null || { echo "patchelf not found"; exit 1; }

# The SIF's root file system is the descriptor of type FS (a squashfs image).
ID=$(apptainer sif list "$SIF" | awk -F'|' '$5 ~ /FS \(Squashfs/ {gsub(/ /, "", $1); print $1; exit}')
[ -n "$ID" ] || { echo "No squashfs partition in $SIF"; exit 1; }

mkdir -p "$DEST"
SQFS="$DEST/rootfs.sqfs"
apptainer sif dump "$ID" "$SIF" > "$SQFS"
"$UNSQUASHFS" -no-xattrs -no-progress -quiet -d "$DEST/rootfs" "$SQFS"
rm -f "$SQFS"

R=$DEST/rootfs
RPATH="$R/usr/lib/x86_64-linux-gnu:$R/lib/x86_64-linux-gnu:$R/usr/local/lib"
# --force-rpath writes DT_RPATH, which (unlike RUNPATH) also covers the
# libraries these load, e.g. Python extension modules and libstdc++.
for b in usr/bin/python3.12 \
         infini-gram-mini/src/indexing/rust_indexing \
         infini-gram-mini/src/indexing/cpp/cpp_indexing \
         infini-gram-mini/src/indexing/cpp/cpp_indexing_seq \
         infini-gram-mini/src/indexing/cpp/sa_repair; do
    [ -f "$R/$b" ] || { echo "skip (missing): $b"; continue; }
    patchelf --set-interpreter "$R/lib64/ld-linux-x86-64.so.2" \
        --force-rpath --set-rpath "$RPATH" "$R/$b"
done
mkdir -p "$DEST/bin"
ln -s ../rootfs/usr/bin/python3.12 "$DEST/bin/python3"
ln -s ../rootfs/usr/bin/python3.12 "$DEST/bin/python3.12"

# Check: Python with the indexer, and each binary starts.
env -i PATH="$DEST/bin:/usr/bin:/bin" PYTHONNOUSERSITE=1 \
    PYTHONPATH="$R/infini-gram-mini/src" \
    python3 -c "import indexing.indexing, engine.src; print('python ok')"
"$R/infini-gram-mini/src/indexing/cpp/cpp_indexing" --sampling
"$R/infini-gram-mini/src/indexing/rust_indexing" --version
echo "native rootfs ready: $DEST ($(du -sh "$DEST" | cut -f1))"
