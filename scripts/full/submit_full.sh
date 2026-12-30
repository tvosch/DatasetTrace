#!/bin/bash
# Submit the units of a full index build that are not finished yet (README.md).
#
#   DRY=1 bash scripts/full/submit_full.sh NAME      # show what would run
#   ONLY='^finewiki' bash scripts/full/submit_full.sh NAME
#   bash scripts/full/submit_full.sh NAME            # again = continue
#
# NAME    the run; its settings, plan and logs are in runs/NAME (not in git).
#         The code is copied there the first time, so changing the repository
#         does not change a running build.
# Environment (saved in runs/NAME/job.env at the first call):
SRC=${SRC:-lumi-465002530-private:flag-collection}
DEST_ROOT=${DEST_ROOT:-lumi-465002530-private:oellm-index-thomas}   # shards go to DEST_ROOT/NAME
DEST=${DEST:-}                          # or this folder, to go on with the shards of an earlier run
MIX=${MIX:-}                            # Megatron data list: index only the files of this mix
ALSO=${ALSO:-}                          # NAME=data list of a second mix: its files get their own shards
COLLECTION=${COLLECTION:-flag}          # first part of the source path in the manifests
SHARD_GB=${SHARD_GB:-180}               # GB of text per shard; biggest one built: 273
CPUS=${CPUS:-192}
MEM=${MEM:-1300}
META_KEYS=${META_KEYS:-id url u title source repo_name path max_stars_repo_name max_stars_repo_path metadata.url metadata.repo_name metadata.path metadata.category}
INFINIGRAM_SA_REPAIR=${INFINIGRAM_SA_REPAIR:-}   # newer sa_repair than the container's; copied to the run
# Environment (every call):
MAX_PARALLEL=${MAX_PARALLEL:-8}         # nodes at once
ONLY=${ONLY:-}                          # regex on the unit name
TIME=${TIME:-2-00:00:00}

set -euo pipefail
NAME=${1:?usage: submit_full.sh NAME}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
RUN_DIR=$(realpath -m "${RUNS:-$REPO/runs}/$NAME")
# shellcheck source=../lib/igm_exec.sh
source "$REPO/scripts/lib/igm_exec.sh"
if [ "$(igm_runtime)" = native ] && [ ! -x "$IGM_NATIVE/bin/python3" ]; then
    echo "No container at $IGM_NATIVE: run scripts/make_native_rootfs.sh first."; exit 1
fi

if [ ! -f "$RUN_DIR/job.env" ]; then
    mkdir -p "$RUN_DIR/logs"
    [ -f "$RUN_DIR/units.json" ] ||
        python3 "$REPO/scripts/full/plan_units.py" "$SRC" "$RUN_DIR/units.json" ${MIX:+--mix "$MIX"} ${ALSO:+--also "$ALSO"}
    [ -z "$MIX" ] || cp "$MIX" "$RUN_DIR/mix.txt"
    cp "$REPO/infini-gram-mini/indexing/indexing.py" "$REPO/scripts/full/build_unit.sh" \
        "$REPO/scripts/lib/igm_exec.sh" "$RUN_DIR/"
    # In its own directory: next to indexing.py it could not import the package of that name.
    mkdir -p "$RUN_DIR/bin" && cp "$REPO/scripts/full/plan_shards.py" "$RUN_DIR/bin/"
    DEST=${DEST:-$DEST_ROOT/$NAME}
    for v in SRC DEST COLLECTION SHARD_GB CPUS MEM META_KEYS SIF IGM_NATIVE; do
        printf '%s=%q\n' "$v" "${!v}"
    done > "$RUN_DIR/job.env.tmp"
    if [ -n "$INFINIGRAM_SA_REPAIR" ]; then
        install -m 750 "$INFINIGRAM_SA_REPAIR" "$RUN_DIR/bin/sa_repair"
        printf 'export INFINIGRAM_SA_REPAIR=%q\n' "$RUN_DIR/bin/sa_repair" >> "$RUN_DIR/job.env.tmp"
    fi
    mv "$RUN_DIR/job.env.tmp" "$RUN_DIR/job.env"
    echo "new run in $RUN_DIR"
fi
# shellcheck source=/dev/null
source "$RUN_DIR/job.env"

if [ -n "$(squeue -h -u "$USER" -n "full-$NAME" 2>/dev/null)" ]; then
    echo "Jobs of $NAME are still queued or running (squeue -n full-$NAME)."
    [ "${DRY:-0}" = 1 ] || exit 1
fi

# The bucket or done/ may not exist yet (exit 3 or 4); any other error stops here.
rc=0
DONE=$(rclone lsf "$DEST/done" 2> "$RUN_DIR/lsf.err") || rc=$?
[ $rc = 0 ] || [ $rc = 3 ] || [ $rc = 4 ] || { cat "$RUN_DIR/lsf.err"; exit 1; }
TODO=$(DONE="$DONE" ONLY="$ONLY" python3 - "$RUN_DIR/units.json" <<'PY'
import json, os, re, sys
done = set(os.environ["DONE"].split())
units = [json.loads(line) for line in open(sys.argv[1])]
left = [(i, u) for i, u in enumerate(units) if u["unit"] not in done]
pick = [(i, u) for i, u in left if re.search(os.environ["ONLY"], u["unit"])]
print(f"{len(units)} units, {len(units) - len(left)} done, {len(pick)} selected "
      f"(~{sum(u['text_est'] for _, u in pick) / 1e12:.1f} TB of text)", file=sys.stderr)
ids, out = [i for i, _ in pick], []
while ids:  # 1,2,3,7 -> 1-3,7
    n = 1
    while n < len(ids) and ids[n] == ids[0] + n:
        n += 1
    out.append(f"{ids[0]}-{ids[n - 1]}" if n > 1 else str(ids[0]))
    ids = ids[n:]
print(",".join(out))
PY
)
[ -n "$TODO" ] || { echo "nothing to submit"; exit 0; }
# --export=ALL from a small environment: with the default here, Slurm logs in on the node to load the
# environment, and just after a reboot that times out and leaves the job held until an admin frees it.
CMD=(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" SHELL=/bin/bash LANG=en_US.UTF-8
    PATH=/usr/local/bin:/usr/bin:/bin ${SBATCH_ACCOUNT:+SBATCH_ACCOUNT="$SBATCH_ACCOUNT"}
    sbatch --export=ALL --job-name="full-$NAME" --array="$TODO%$MAX_PARALLEL" --time="$TIME"
    --output="$RUN_DIR/logs/%a-%A.out" "$RUN_DIR/build_unit.sh" "$RUN_DIR")
if [ "${DRY:-0}" = 1 ]; then
    printf '%q ' "${CMD[@]}"; echo
else
    # Which shard has which files, and is also in the second mix.
    rclone copyto "$RUN_DIR/units.json" "$DEST/units.json"
    "${CMD[@]}"
fi
