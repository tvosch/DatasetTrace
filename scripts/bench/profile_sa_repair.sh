#!/bin/bash
#SBATCH --job-name=profile-sa-repair
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --constraint=scratch-node
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#
# Where does step 2.4 (sa_repair) spend its time? Rebuilds the data suffix
# array of one shard on node-local NVMe exactly like index_array.sh (steps 1
# and 2.1-2.3, no repair), keeps a pristine copy, then runs sa_repair in
# several settings on the same input:
#   t64    64 threads (indexing.py --cpus default)
#   t192   all 192 cores (what indexing.py uses for the repair)
# Job 30159798 used this script to compare work orders (biggest groups first:
# 73 min, I/O-bound; suffix-array order: 15 min / 8 min); sa_repair now only
# has the latter.
# Each run logs sa_repair's JSON (with "profile"), /usr/bin/time -v and
# vmstat (user/sys/iowait). The last run's output is checked with check_sa.
#
#   sbatch scripts/bench/profile_sa_repair.sh [PLAN_JSON] [SHARD_ID]
#
# Defaults: the hplt3-nld-v2 plan, shard 17 (the slowest repair there).
# Results: logs/profile_sa_repair_<jobid>/.
set -euo pipefail

PLAN=${1:-/scratch-shared/$USER/indexes/hplt3-nld-v2/shards.json}
SID=${2:-17}
SIF=${SIF:-/projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif}
REPO=${REPO:-$SLURM_SUBMIT_DIR}
MEM=${MEM:-300}
RES="$REPO/logs/profile_sa_repair_${SLURM_JOB_ID}"
W="$TMPDIR/prof"
mkdir -p "$RES" "$W/bin"
echo "node $(hostname), shard $SID of $PLAN, results in $RES"
df -h "$TMPDIR"

run() { apptainer exec --bind /gpfs --bind "$TMPDIR" "$SIF" "$@"; }

# Binaries from the repo (the container may hold an older sa_repair).
run bash -c "T=/infini-gram-mini/third_party
    g++ -std=c++17 -O3 -fopenmp '$REPO/infini-gram-mini/indexing/cpp/sa_repair.cpp' -o '$W/bin/sa_repair' &&
    g++ -std=c++17 -O3 -fopenmp '$REPO/scripts/bench/check_sa.cpp' -o '$W/bin/check_sa' \
        -I\$T/sdsl/include -L\$T/sdsl/lib -lsdsl"

# ---- steps 1 and 2.1-2.3 for the data corpus, as in production --------------
t0=$(date +%s)
run python3 - "$PLAN" "$SID" "$W" "$MEM" <<'EOF'
import json, sys
sys.path.insert(0, "/infini-gram-mini/src")
import indexing.indexing as ix
from pathlib import Path

plan_path, sid, work, mem = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
plan = json.load(open(plan_path))
spec = ix.RecordSpec(doc_sep=b"\xff", text_key="text", meta_keys=None,
                     drop_meta_keys=("xml", "seg_langs"))
save, temp = f"{work}/shard", f"{work}/tmp"
for d in (save, temp):
    Path(d).mkdir(parents=True, exist_ok=True)
ix.prepare([tuple(s) for s in plan["shards"][sid]], plan["common_dir"], save, temp,
           spec, 65_536, 64)
ix._sa_bwt_rust(save, temp, mem, 64, "data")
EOF
echo "build (prepare + SA/BWT) took $(( $(date +%s) - t0 )) s"
S="$W/shard"
ls -l "$S"
# Pristine copy on NVMe if it fits (with 50 GB to spare), else on scratch-shared.
need=$(( $(stat -c %s "$S/sa_data.sdsl") + $(stat -c %s "$S/bwt_data.sdsl") + 50000000000 ))
free=$(( $(df --output=avail -B1 "$TMPDIR" | tail -1) ))
if [ "$free" -gt "$need" ]; then ORIG="$W"; else ORIG="/scratch-shared/$USER/profile_sa_repair_$SLURM_JOB_ID"; mkdir -p "$ORIG"; fi
echo "pristine copy in $ORIG (need $need, NVMe free $free)"
cp "$S/sa_data.sdsl" "$ORIG/sa.orig"
cp "$S/bwt_data.sdsl" "$ORIG/bwt.orig"
df -h "$TMPDIR"

# ---- repair variants ---------------------------------------------------------
variant() {  # name threads
    local name=$1 threads=$2
    cp "$ORIG/sa.orig" "$S/sa_data.sdsl"
    cp "$ORIG/bwt.orig" "$S/bwt_data.sdsl"
    echo "== $name (threads=$threads)"
    vmstat -t 10 > "$RES/vmstat_$name.txt" &
    local vm=$!
    OMP_NUM_THREADS=$threads /usr/bin/time -v -o "$RES/time_$name.txt" \
        apptainer exec --bind "$TMPDIR" "$SIF" \
        "$W/bin/sa_repair" "$S/text_data.sdsl" "$S/sa_data.sdsl" "$S/bwt_data.sdsl" 1000 \
        | tee "$RES/repair_$name.json"
    kill "$vm"
    grep -E "Elapsed|Maximum resident|Major|Minor|Percent of CPU" "$RES/time_$name.txt"
}
variant t64 64
variant t192 192

echo "== check_sa on the t192 result"
OMP_NUM_THREADS=192 run "$W/bin/check_sa" "$S/text_data.sdsl" "$S/sa_data.sdsl" "$S/bwt_data.sdsl" 20 \
    | tee "$RES/check_sa.txt" | tail -1
[ "$ORIG" = "$W" ] || rm -rf "$ORIG"
echo "done; results in $RES"
