#!/bin/bash
#SBATCH --job-name=test-openmp-build
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=110G
#SBATCH --constraint=scratch-node
#SBATCH --time=02:00:00
#
# Phase 1 check for audit item I1 (OpenMP FM-index build), plus a smoke test of
# the new planning / metadata / manifest code. Takes one source file:
#   1. prepare + suffix array + BWT once (shared input)
#   2. FM-index with cpp_indexing_seq and with cpp_indexing (OpenMP), timed
#   3. byte-compare data.fm9 / meta.fm9 and compare query results
#   4. full CLI run: --plan_only, then 2 shards with --drop_meta_keys
#
# Usage: sbatch scripts/test_openmp_build.sh [SOURCE_FILE]
# Default source: HPLT3 nld_Latn/7_4.jsonl.zst (2.0 GB compressed).
# Results: the job log, plus $RESULTS_DIR/test_openmp_<jobid>.json
set -euo pipefail

SIF=${SIF:-/projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif}
SRC=$(realpath "${1:-/projects/0/hpmlprjs/$USER/datasets/nld_Latn/7_4.jsonl.zst}")
# Resolved: /projects is a symlink into /gpfs, and only /gpfs is bound below.
RESULTS_DIR=$(realpath -m "${RESULTS_DIR:-/projects/0/hpmlprjs/$USER/indexes/_tests}")
CPUS=${SLURM_CPUS_PER_TASK:-64}
WORK="$TMPDIR/openmp_test"
mkdir -p "$WORK" "$RESULTS_DIR"
echo "host=$(hostname) cpus=$CPUS src=$SRC work=$WORK"

apptainer exec --bind /gpfs --bind "$TMPDIR" "$SIF" python3 - "$SRC" "$WORK" "$CPUS" \
    "$RESULTS_DIR/test_openmp_${SLURM_JOB_ID:-local}.json" <<'PY'
import json, os, resource, shutil, subprocess, sys, time
from pathlib import Path

import indexing.indexing as ix

src, work, cpus, out_json = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
cpp_dir = Path(ix.__file__).resolve().parent / "cpp"
result = {"source": src, "cpus": cpus, "host": os.uname().nodename}

# 1. shared input: prepare + SA/BWT once
base = work / "base"
base.mkdir(parents=True, exist_ok=True)
(work / "tmp").mkdir(parents=True, exist_ok=True)
spec = ix.RecordSpec(b"\xff", "text", drop_meta_keys=("xml", "seg_langs"))
t = time.time()
ix.prepare([(src, 0, -1)], os.path.dirname(src), str(base), str(work / "tmp"), spec, 65536, cpus)
for mode in ("data", "meta"):
    ix.build_sa_bwt(str(base), str(work / "tmp"), 100, cpus, mode)
result["prepare_sa_bwt_s"] = round(time.time() - t, 1)
result["text_bytes"] = (base / "text_data.sdsl").stat().st_size
result["meta_bytes"] = (base / "text_meta.sdsl").stat().st_size

# 2. FM-index with each binary, from identical copies of the inputs
for name in ("seq", "omp"):
    d = work / name
    shutil.copytree(base, d)
    binary = cpp_dir / ("cpp_indexing_seq" if name == "seq" else "cpp_indexing")
    env = {**os.environ, "OMP_NUM_THREADS": str(cpus)}
    t = time.time()
    p = subprocess.run([str(binary), str(d)], capture_output=True, text=True, env=env)
    result[f"fm_{name}_s"] = round(time.time() - t, 1)
    result[f"fm_{name}_steps"] = p.stdout.strip().splitlines()
    if p.returncode != 0:
        print(p.stderr); sys.exit(f"{name} build failed")
    print(f"{name}: {result[f'fm_{name}_s']} s\n{p.stdout}", flush=True)
result["peak_rss_children_gib"] = round(
    resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2, 1)

# 3. byte compare, then query compare
for f in ("data.fm9", "meta.fm9"):
    same = subprocess.run(["cmp", "-s", str(work / "seq" / f), str(work / "omp" / f)]).returncode == 0
    result[f"identical_{f}"] = same
    print(f"{f}: {'IDENTICAL' if same else 'DIFFERENT'}", flush=True)

from engine.src.engine import InfiniGramMiniEngine
engines = {n: InfiniGramMiniEngine([str(work / n)], load_to_ram=False, get_metadata=True)
           for n in ("seq", "omp")}
queries = ["de", "het is", "Amsterdam", "natuurlijk", "€", "café", "Nederland en België",
           "de de de", "zzzzqqq"]
mismatch = []
for q in queries:
    a, b = engines["seq"].find(q), engines["omp"].find(q)
    if a != b:
        mismatch.append(q)
    if a["cnt"]:
        lo = a["segment_by_shard"][0][0]
        da = engines["seq"].get_doc_by_rank(0, lo, len(q.encode()), 100)
        db = engines["omp"].get_doc_by_rank(0, lo, len(q.encode()), 100)
        if da != db:
            mismatch.append(q + " (doc)")
    print(f"  {q!r}: {a['cnt']}", flush=True)
result["query_mismatches"] = mismatch
result["speedup_fm"] = round(result["fm_seq_s"] / max(result["fm_omp_s"], 0.1), 2)

# 4. CLI smoke test: plan, 2 shards, metadata filter, manifest
cli = work / "cli"
args = ["python3", "-m", "indexing.indexing", "--data_dir", src, "--save_dir", str(cli),
        "--num_shards", "2", "--cpus", str(cpus), "--mem", "100",
        "--drop_meta_keys", "xml", "seg_langs"]
n = subprocess.run(args[:-3] + ["--plan_only"], capture_output=True, text=True, check=True).stdout.strip()
subprocess.run(args, check=True)
manifests = [json.loads((cli / f"{i:02d}" / "manifest.json").read_text()) for i in range(int(n))]
docs = sum(m["doc_count"] for m in manifests)
eng = InfiniGramMiniEngine([str(cli / f"{i:02d}") for i in range(int(n))], False, True)
doc = eng.get_doc_by_rank(0, eng.find("de")["segment_by_shard"][0][0], 2, 50)
meta = json.loads(doc["metadata"])
result["cli"] = {"shards": int(n), "docs": docs, "base_docs": (base / "data_offset").stat().st_size // 8,
                 "xml_dropped": "xml" not in meta["metadata"], "manifest_timings": [m["timings_s"] for m in manifests]}

print(json.dumps(result, indent=1))
Path(out_json).write_text(json.dumps(result, indent=1))
ok = (result["identical_data.fm9"] or not mismatch) and result["cli"]["xml_dropped"] \
     and result["cli"]["docs"] == result["cli"]["base_docs"]
print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
