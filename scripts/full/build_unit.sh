#!/bin/bash
#SBATCH --partition=fat_genoa
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --constraint=scratch-node
#SBATCH --time=2-00:00:00
#
# One unit of a full index build (= $SLURM_ARRAY_TASK_ID, a line of units.json):
# download its files from LUMI-O to the node's own disk, build its shards one by
# one, copy each to LUMI-O. Uses no shared scratch. Submit with submit_full.sh.
#
# On $DEST:  shards/UNIT.K/   a finished shard; manifest.json is copied last
#            plans/UNIT.json  the unit's shard plan
#            done/UNIT        all shards of the unit are there
# A unit that is submitted again skips the shards that are finished.
set -euo pipefail
RUN_DIR=${1:?run through submit_full.sh}
# shellcheck source=/dev/null
source "$RUN_DIR/job.env"
# shellcheck source=../lib/igm_exec.sh
source "$RUN_DIR/igm_exec.sh"
say() { echo "$(date '+%F %T') $*"; }

IDX=${SLURM_ARRAY_TASK_ID:?run as an array job}
TMP=$(realpath "${TMPDIR:?}")
W="$TMP/unit"
IN="$W/in"
PLAN="$W/plan.json"
mkdir -p "$IN"
# Not in the run folder: its indexing.py would hide the indexing package.
cd "$TMP"
sed -n "$((IDX + 1))p" "$RUN_DIR/units.json" > "$W/unit.json"
UNIT=$(python3 - "$W/unit.json" "$W" <<'PY'
import json, sys
u = json.load(open(sys.argv[1]))
open(sys.argv[2] + "/files.txt", "w").writelines(p + "\n" for p, _, _ in u["files"])
open(sys.argv[2] + "/md5.txt", "w").writelines(f"{m}  {p}\n" for p, _, m in u["files"])
open(sys.argv[2] + "/plan_args.txt", "w").write("--by_folder" if u.get("by_folder") else "")
print(u["unit"])
PY
)
RC=(rclone --retries 10 --low-level-retries 20 --s3-chunk-size 128M --s3-upload-concurrency 8
    --multi-thread-streams 16 --transfers 8 --checkers 16 --stats 5m --stats-one-line)
# rclone exits with 3 or 4 if a path does not exist; any other error must not
# look like "not built yet".
exists() {
    local rc=0 out
    out=$(rclone lsf "$1" 2> "$W/lsf.err") || rc=$?
    case $rc in
    0) [ -n "$out" ] ;;
    3 | 4) return 1 ;;
    *) cat "$W/lsf.err" >&2; say "cannot list $1" >&2; exit 1 ;;
    esac
}

say "unit $UNIT ($IDX) on $(hostname), runtime $(igm_runtime), $DEST"
df -h "$TMP" | tail -1
# Without the scratch-node constraint $TMPDIR is on the shared scratch: slow, and it counts for the quota.
if [ "$(stat -f -c %T "$TMP")" = gpfs ] && [ "${ALLOW_SHARED_TMP:-0}" != 1 ]; then
    say "$TMP is not on the node's own disk"; exit 1
fi
exists "$DEST/done/$UNIT" && { say "already done"; exit 0; }

say "download $(wc -l < "$W/files.txt") file(s)"
"${RC[@]}" copy "$SRC" "$IN" --files-from "$W/files.txt" -v 2>&1 | grep -v ": Copied" || true
# md5sum fails too if a file is missing.
(cd "$IN" && xargs -d '\n' -P 16 -n 1 sh -c 'printf "%s\n" "$0" | md5sum -c --quiet' < "$W/md5.txt")
say "download ok: $(du -sh "$IN" | cut -f1), md5 of every file matches"

# The plan names the files below @IN@: the node's disk has another path in every job.
if exists "$DEST/plans/$UNIT.json"; then
    rclone cat "$DEST/plans/$UNIT.json" | sed "s#@IN@#$IN#g" > "$PLAN"
else
    # shellcheck disable=SC2046  # one option or none
    IGM_BIND_PY=$RUN_DIR/indexing.py igm_exec python3 "$RUN_DIR/bin/plan_shards.py" "$IN" "$PLAN" "$SHARD_GB" \
        $(cat "$W/plan_args.txt") > /dev/null
    sed "s#$IN#@IN@#g" "$PLAN" | rclone rcat "$DEST/plans/$UNIT.json"
fi
read -r N REQUESTED TEXT < <(python3 -c '
import json, sys
p = json.load(open(sys.argv[1]))
print(len(p["shards"]), p["num_shards_requested"], round(p["text_bytes_est"] / 1e9))' "$PLAN")
say "$N shard(s), ~$TEXT GB of text"

for ((K = 0; K < N; K++)); do
    TARGET="$DEST/shards/$UNIT.$K"
    if exists "$TARGET/manifest.json"; then say "shard $K/$N already on LUMI-O"; continue; fi
    say "shard $K/$N: build"
    OUT="$W/ix/$(printf %02d "$K")"
    # shellcheck disable=SC2086  # META_KEYS is a list
    IGM_BIND_PY=$RUN_DIR/indexing.py igm_exec python3 -m indexing.indexing \
        --data_dir "$IN" --source_root "$IN" --save_dir "$W/ix" --plan_file "$PLAN" \
        --num_shards "$REQUESTED" --shard_id "$K" --mem "$MEM" --cpus "$CPUS" --meta_keys $META_KEYS
    # The shard must have searched its own text; the node's path becomes /$COLLECTION.
    python3 - "$OUT/manifest.json" "$IN" "/$COLLECTION" <<'PY'
import json, sys
path, old, new = sys.argv[1:]
text = open(path).read()
check = json.loads(text)["self_check"]
if not check:
    sys.exit("the self-check did not run")
open(path, "w").write(text.replace(old + "/", new + "/"))
PY
    say "shard $K/$N: upload"
    mkdir -p "$W/up"
    mv "$OUT"/{data.fm9,data_offset,meta.fm9,meta_offset} "$W/up/"
    "${RC[@]}" copy "$W/up" "$TARGET"
    rclone check "$W/up" "$TARGET" --one-way 2>&1 | tail -2
    rclone copyto "$OUT/manifest.json" "$TARGET/manifest.json"
    say "shard $K/$N: on LUMI-O, $(du -sh "$W/up" | cut -f1)"
    rm -rf "${W:?}/up" "${W:?}/ix"
done
echo "$N" | rclone rcat "$DEST/done/$UNIT"
say "unit $UNIT done"
