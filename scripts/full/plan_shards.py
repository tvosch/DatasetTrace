"""Shard plan for the files of one unit, sized by their real amount of text.

    plan_shards.py IN_DIR PLAN_FILE SHARD_GB [--by_folder]   # inside the container

Reads every file once: counts its lines and samples how much of it is text.
Writes the plan of indexing.py with as many shards as needed for SHARD_GB of
text each (a shard can get up to 1.5x that) and prints the number of shards.
--by_folder: no shard holds files of two folders (= languages, in most datasets).
"""

import json
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

import indexing.indexing as ix

SAMPLE_EVERY = 16  # parse one in 16 blocks of 16 MiB


def measure(path: str) -> tuple[int, int]:
    """(lines, estimated bytes of text) of one file."""
    lines = size = sampled = text = 0
    last = b"\n"
    with ix._open_binary(path) as fh:
        n = 0
        while block := fh.read(ix._READ_CHUNK):
            lines += block.count(b"\n")
            size += len(block)
            last = block[-1:]
            if n % SAMPLE_EVERY == 0:
                for line in block.split(b"\n")[1 if n else 0 : -1]:
                    if line.strip():
                        sampled += len(line) + 1
                        text += len(ix._loads(line)["text"].encode())
            n += 1
    if last != b"\n":
        lines += 1
    return lines, round(size * text / sampled) if sampled else size


def main() -> None:
    in_dir, plan_file, shard_gb = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3])
    by_folder = sys.argv[4:] == ["--by_folder"]
    if sys.argv[4:] and not by_folder:
        sys.exit(f"unknown arguments: {sys.argv[4:]}")
    files = ix.collect_input_files([in_dir])
    paths = [p for p, _ in files]
    workers = min(len(paths), len(os.sched_getaffinity(0)))
    with mp.get_context("fork").Pool(workers) as pool:
        measured = dict(zip(paths, pool.map(measure, paths, chunksize=1)))
    lines = {p: n for p, (n, _) in measured.items()}
    groups: dict[str, list[tuple[str, int]]] = {}
    for f in files:
        groups.setdefault(os.path.dirname(f[0]) if by_folder else "", []).append(f)
    plans = []
    for group in groups.values():
        text = sum(measured[p][1] for p, _ in group)
        shards = max(1, math.ceil(text / (shard_gb * 1e9)))
        plans.append(ix.make_plan(group, shards, in_dir, 1, line_counts=lines))
    plan = plans[0]
    if len(plans) > 1:  # one plan; indexing.py wants the files in their original order
        entries = {f["path"]: f for p in plans for f in p["files"]}
        plan["files"] = [entries[p] for p in paths]
        plan["shards"] = [s for p in plans for s in p["shards"]]
        plan["num_shards_requested"] = len(plan["shards"])
        plan["target_bytes"] = sum(s for _, s in files) / len(plan["shards"])
    plan["text_bytes_est"] = sum(t for _, t in measured.values())
    plan_file.write_text(json.dumps(plan, indent=1))
    print(len(plan["shards"]))


if __name__ == "__main__":
    main()
