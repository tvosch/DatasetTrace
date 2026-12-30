#!/bin/bash
# Make a smaller copy of a finished index on LUMI-O: SA/ISA sampling 256/256
# instead of 64/128, about 23% smaller. No rebuild; counts and passages stay the
# same, first-time passages take about 1.5-1.8 times as long. See README.md.
# Run it with bash on a login node: it submits itself.
#
#   DRY=1 bash scripts/full/thin_shards.sh        # show what would run
#   ONLY='^finewiki' bash scripts/full/thin_shards.sh     # small trial
#   bash scripts/full/thin_shards.sh              # everything left; again = continue
#   STATUS=1 bash scripts/full/thin_shards.sh     # only compare the two folders
#
# Every shard: download, thin, compare each byte and sample with the original,
# upload, rclone check, manifest.json last. So a shard with a manifest is
# complete. The source is only read. Nothing is deleted on LUMI-O.
SRC=${SRC:-lumi-465002530-private:oellm-index-thomas/flag-mix-v1}
DEST=${DEST:-$SRC-256}
ONLY=${ONLY:-}                  # regex on the shard name
TASKS=${TASKS:-8}               # jobs at once, the shards are divided over them
PAR=${PAR:-3}                   # shards at once in a job
PARTITION=${PARTITION:-genoa}
CPUS=${CPUS:-48}                # genoa: 1/4 node
MEM=${MEM:-80G}
TIME=${TIME:-24:00:00}
KEEP_SA=4 KEEP_ISA=2            # 64/128 -> 256/256

set -euo pipefail
say() { echo "$(date '+%F %T') $*"; }

# ---- one shard (in a job): thin_shards.sh --shard NAME
if [ "${1:-}" = --shard ]; then
    S=$2
    W="$WORK/$S"
    trap 'rm -rf "$W"' EXIT
    mkdir -p "$W/in" "$W/up"
    RC=(rclone --retries 10 --low-level-retries 20 --s3-chunk-size 64M --s3-upload-concurrency 6
        --multi-thread-streams 8 --transfers 4 --stats 0)
    t0=$SECONDS
    # rclone compares size and md5 of every file after the transfer.
    "${RC[@]}" copy "$SRC/shards/$S" "$W/in"
    python3 "$RUN_DIR/manifest.py" check "$W/in"
    t1=$SECONDS
    for f in data.fm9 meta.fm9; do
        "$RUN_DIR/thin_samples" "$W/in/$f" "$W/up/$f" $KEEP_SA $KEEP_ISA | tail -1 | sed "s/^/$S $f: /"
        [ -s "$W/up/$f" ]
    done
    mv "$W/in/data_offset" "$W/in/meta_offset" "$W/up/"
    python3 "$RUN_DIR/manifest.py" write "$W/in" "$W/up" "$W/manifest.json"
    t2=$SECONDS
    "${RC[@]}" copy "$W/up" "$DEST/shards/$S"
    rclone check "$W/up" "$DEST/shards/$S" --one-way 2> "$W/check.log" || { cat "$W/check.log" >&2; exit 1; }
    "${RC[@]}" copyto "$W/manifest.json" "$DEST/shards/$S/manifest.json"
    say "$S done: download $((t1 - t0)) s, thin $((t2 - t1)) s, upload $((SECONDS - t2)) s"
    exit 0
fi

# ---- a job: thin_shards.sh --job RUN_DIR
if [ "${1:-}" = --job ]; then
    RUN_DIR=$2
    # shellcheck source=/dev/null
    source "$RUN_DIR/job.env"
    TMP=$(realpath "${TMPDIR:?}")
    say "task $SLURM_ARRAY_TASK_ID on $(hostname)"
    df -h "$TMP" | tail -1
    if [ "$(stat -f -c %T "$TMP")" = gpfs ]; then say "$TMP is not on the node's own disk"; exit 1; fi
    LIST="$RUN_DIR/todo.$SLURM_ARRAY_TASK_ID"
    # Room for the PAR biggest shards, source and copy together.
    NEED=$(sort -k1,1nr "$LIST" | awk -v p="$PAR" 'NR <= p {s += 1.8 * $1} END {printf "%.0f", s}')
    FREE=$(df -B1 --output=avail "$TMP" | tail -1)
    [ "$FREE" -gt "$NEED" ] || { say "need $((NEED / 10**9)) GB on $TMP, $((FREE / 10**9)) GB free: lower PAR"; exit 1; }
    export WORK="$TMP/thin" RUN_DIR SRC DEST
    mkdir -p "$WORK"
    # Goes on after a shard fails; xargs then ends with an error.
    rc=0
    cut -d' ' -f2 "$LIST" | xargs -P "$PAR" -I{} sh -c 'bash "$0" --shard "$1" || { echo "FAILED $1"; exit 1; }' \
        "$RUN_DIR/thin_shards.sh" {} || rc=1
    [ $rc = 0 ] && say "task done" || say "task done, with FAILED shards: submit again"
    exit $rc
fi

# ---- login node: compare the folders, submit what is left
[ "$SRC" != "$DEST" ] || { echo "DEST must be another folder than SRC"; exit 1; }
REPO=$(cd "$(dirname "$0")/../.." && pwd)
NAME=$(basename "$DEST")
STAMP=$(date +%Y%m%d-%H%M%S)
RUN_DIR=$(realpath -m "${RUNS:-$REPO/runs}/thin-$NAME/$STAMP")
if [ "${DRY:-0}" != 1 ] && [ "${STATUS:-0}" != 1 ] && [ -n "$(squeue -h -u "$USER" -n "thin-$NAME" 2> /dev/null)" ]; then
    echo "Jobs of thin-$NAME are still queued or running (squeue -n thin-$NAME)."; exit 1
fi
mkdir -p "$RUN_DIR"
[ "${DRY:-0}" != 1 ] && [ "${STATUS:-0}" != 1 ] || trap 'rm -rf "$RUN_DIR"' EXIT
LS=(rclone lsjson -R --files-only --no-modtime --no-mimetype --fast-list)
"${LS[@]}" "$SRC/shards" > "$RUN_DIR/src.json"
rc=0
"${LS[@]}" "$DEST/shards" > "$RUN_DIR/dest.json" 2> "$RUN_DIR/dest.err" || rc=$?
case $rc in
0) ;;
3 | 4) echo '[]' > "$RUN_DIR/dest.json" ;;  # the folder does not exist yet
*) cat "$RUN_DIR/dest.err"; exit 1 ;;
esac
N=$(python3 - "$RUN_DIR" "$TASKS" "$ONLY" <<'PY'
import collections, json, re, sys
run, tasks, only = sys.argv[1], int(sys.argv[2]), sys.argv[3]
WANT = {"data.fm9", "data_offset", "meta.fm9", "meta_offset", "manifest.json"}
def shards(name):
    out = collections.defaultdict(dict)
    for f in json.load(open(f"{run}/{name}.json")):
        s, _, file = f["Path"].partition("/")
        out[s][file] = f["Size"]
    return out
src, dest = shards("src"), shards("dest")
broken = [s for s, f in src.items() if not WANT <= set(f)]
if broken:
    sys.exit(f"incomplete shards in the source, e.g. {broken[:3]}")
done = {s for s, f in dest.items() if "manifest.json" in f}
odd = [s for s in done if not WANT <= set(dest[s]) or s not in src
       or any(dest[s][o] != src[s][o] for o in ("data_offset", "meta_offset"))]
if odd:
    sys.exit(f"shards in the destination that do not match the source, e.g. {odd[:3]}")
size = lambda d, names: sum(sum(d[s].values()) for s in names) / 1e12
left = [s for s in src if s not in done]
pick = [s for s in left if re.search(only, s)]
print(f"{len(src)} shards, {size(src, src):.2f} TB; {len(done)} done ({size(src, done):.2f} -> {size(dest, done):.2f} TB), "
      f"{len(left)} left, {len(pick)} selected ({size(src, pick):.2f} TB)", file=sys.stderr)
# Biggest first, each to the task with the least work so far.
load = [[0, i, []] for i in range(min(tasks, len(pick)))]
for s in sorted(pick, key=lambda s: -sum(src[s].values())):
    t = min(load)
    t[0] += sum(src[s].values())
    t[2].append(s)
for total, i, names in load:
    with open(f"{run}/todo.{i}", "w") as fh:
        fh.writelines(f"{sum(src[s].values())} {s}\n" for s in names)
print(len(load))
PY
)
[ "${STATUS:-0}" != 1 ] || exit 0
[ "$N" -gt 0 ] || { echo "nothing to submit"; rm -rf "$RUN_DIR"; exit 0; }

# --export=ALL from a small environment, as in submit_full.sh.
CMD=(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" SHELL=/bin/bash LANG=en_US.UTF-8
    PATH="$(dirname "$(command -v rclone)"):/usr/local/bin:/usr/bin:/bin"
    ${SBATCH_ACCOUNT:+SBATCH_ACCOUNT="$SBATCH_ACCOUNT"}
    sbatch --export=ALL --job-name="thin-$NAME" --array="0-$((N - 1))" --partition="$PARTITION" --constraint=scratch-node
    --nodes=1 --ntasks=1 --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME"
    --output="$RUN_DIR/%a.out" "$RUN_DIR/thin_shards.sh" --job "$RUN_DIR")
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi

# The code goes with the run, so changing the repository does not change the jobs.
cp "$REPO/scripts/full/thin_shards.sh" "$RUN_DIR/"
SDSL="$REPO/third_party/sdsl"
"${CXX:-g++}" -std=c++17 -O3 -fpermissive -w -static-libstdc++ -static-libgcc -I"$SDSL/include" \
    "$REPO/scripts/full/thin_samples.cpp" \
    "$SDSL"/lib/{bits,memory_management,util,ram_fs,ram_filebuf,sfstream,config,uint128_t,uint256_t,wt_helper,io}.cpp \
    -o "$RUN_DIR/thin_samples"
cat > "$RUN_DIR/manifest.py" <<'PY'
"""manifest.py check IN | write IN UP OUT: the source shard is complete / the manifest of the thinned shard."""
import json, os, sys
OLD, NEW = {"sa_dens": 64, "isa_dens": 128}, {"sa_dens": 256, "isa_dens": 256}
FILES = ("data.fm9", "data_offset", "meta.fm9", "meta_offset")
m = json.load(open(sys.argv[2] + "/manifest.json"))
if m.get("fm_sampling") != OLD:
    sys.exit(f"source sampling is {m.get('fm_sampling')}, not {OLD}")
if sys.argv[1] == "check":
    for f in FILES:
        have = os.path.getsize(f"{sys.argv[2]}/{f}")
        if have != m["files"][f]:
            sys.exit(f"{f}: {have} bytes, manifest says {m['files'][f]}")
else:
    m["fm_sampling"] = NEW
    m["thinned_from"] = {"fm_sampling": OLD, "files": m["files"]}
    m["files"] = {f: os.path.getsize(f"{sys.argv[3]}/{f}") for f in FILES}
    json.dump(m, open(sys.argv[4], "w"), indent=2)
PY
for v in SRC DEST PAR; do printf '%s=%q\n' "$v" "${!v}"; done > "$RUN_DIR/job.env"
for f in units.json units-bylang.json; do
    [ -z "$(rclone lsf "$SRC/$f" 2> /dev/null)" ] || rclone copyto "$SRC/$f" "$DEST/$f"
done
"${CMD[@]}"
echo "logs: $RUN_DIR/*.out"
