#!/usr/bin/env python3
"""Split a collection on LUMI-O into units of work (see README.md).

    plan_units.py SRC OUT [--mix FILE] [--also NAME=FILE] [--exclude REGEX] [--unit_gb 170]

SRC: rclone path of the collection. A unit is what one job downloads and
indexes: files of one dataset up to --unit_gb of estimated text, or one bigger
file, which the job cuts into several shards. Writes OUT (JSON, one unit per
line) and prints an overview. --mix takes a Megatron data list ("WEIGHT
DATASET/megatron-lm/..._text_document" per line) and keeps only its files; the
weights are not used, every file is indexed once and completely. --also takes the
list of a second mix: its files get their own units, marked "also": [NAME], so
that a shard never holds both files that are and files that are not in that mix.
Standard library only; reads no data, only the file list.
"""

import argparse
import collections
import json
import re
import subprocess
import sys

# Bytes of text per compressed byte, from the character counts of the collection
# (flag/DATASET/counts, 2026-12-28; bytes per character estimated by script).
# Only for grouping: each job measures its own files.
RATIO = {
    "agenttrove-0.0": 6.7, "common-pile-stackv2-0.1": 3.8, "common-pile-stackv2-edu-0.1": 2.9,
    "dclm-1.0": 2.3, "dochplt-3.1": 4.0, "dolmino-mix-100b-1125": 2.1, "finemath-0.0.0": 2.8,
    "fineopus-filtered-0.4": 2.9, "finepdfs-1.0.0": 3.3, "finepdfs-edu-1.0.0": 3.0,
    "finephrase-0.0.0": 2.5, "finewiki-0.0.0": 1.6, "hplt-4.0": 2.8, "megamath-0.0.0": 3.3,
    "mixture-vitae-1.0": 3.2, "nemotron-cc-1.0": 2.5, "nemotron-cc-opus-1.1": 2.7,
    "nemotron-cc-tower+-0.1": 2.8, "nemotron-mind-0.0": 3.6, "nemotron-pretraining-specialized-1.0": 3.5,
    "nemotron-pretraining-specialized-1.1": 1.3, "openwebmath-0.0.0": 2.8, "starcoder-0.0.0": 4.1,
    "swallow-code-2.0": 1.7, "swallow-math-2.0": 3.1,
}  # others: 3.0
# Struck through in flag/README.md: on LUMI-O but not part of the training mix.
NOT_IN_FLAG = r"^(olmo-mix-1124|openthoughts-3)/"
SBU_PER_TB_TEXT = 14.1 * 288  # 14.1 fat_genoa node-hours per TB of text (baby-mix9 + mix7)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--exclude", default=NOT_IN_FLAG, help="regex on the path, default: %(default)s")
    ap.add_argument("--mix", help="Megatron data list; only the files in it, --exclude is ignored")
    ap.add_argument("--also", metavar="NAME=FILE", help="second mix (data list), kept in units of its own")
    ap.add_argument("--unit_gb", type=float, default=170)
    args = ap.parse_args()

    listing = subprocess.run(
        ["rclone", "lsjson", "-R", "--files-only", "--hash", "--include", "**/release/**.jsonl.zst", args.src],
        check=True, stdout=subprocess.PIPE,
    ).stdout

    def read_mix(path: str) -> set[str]:
        with open(path) as fh:
            return {line.split()[-1] for line in fh if line.strip()}

    mix = read_mix(args.mix) if args.mix else None
    in_mix = set()
    also_name, _, also_file = (args.also or "").partition("=")
    if args.also and not (also_name and also_file):
        ap.error("--also needs NAME=FILE")
    also = read_mix(also_file) if also_file else set()
    in_also = set()
    files = collections.defaultdict(list)
    skipped = collections.Counter()
    for f in sorted(json.loads(listing), key=lambda f: f["Path"]):
        dataset = f["Path"].split("/")[0]
        packed = f["Path"].replace("/release/", "/megatron-lm/").replace(".jsonl.zst", "_text_document")
        if mix is not None:
            keep = packed in mix
            if keep:
                in_mix.add(packed)
        else:
            keep = not (args.exclude and re.search(args.exclude, f["Path"]))
        if not keep:
            skipped[dataset] += f["Size"]
            continue
        md5 = (f.get("Hashes") or {}).get("md5")
        if not md5:
            sys.exit(f"no md5 on LUMI-O for {f['Path']}")
        if packed in also:
            in_also.add(packed)
        files[dataset, packed in also].append((f["Path"], f["Size"], md5))

    if mix is not None and mix != in_mix:
        missing = sorted(mix - in_mix)
        sys.exit(f"{len(missing)} files of the mix are not in {args.src}, e.g. {missing[:3]}")

    if also != in_also:
        missing = sorted(also - in_also)
        sys.exit(f"{len(missing)} files of {also_file} are not among the files to index, e.g. {missing[:3]}")

    units, total = [], 0.0
    numbered = collections.Counter()
    print(f"{'dataset':38}{'files':>6}{'zst TB':>8}{'text TB':>9}{'units':>7}")
    for (dataset, shared), fs in sorted(files.items(), key=lambda kv: -sum(f[1] for f in kv[1])):
        ratio = RATIO.get(dataset, 3.0)
        groups, size = [[]], 0.0
        for f in fs:
            text = f[1] * ratio / 1e9
            if groups[-1] and size + text > args.unit_gb:
                groups.append([])
                size = 0.0
            groups[-1].append(f)
            size += text
        for g in groups:
            units.append({"unit": f"{dataset}-{numbered[dataset]:03d}", "bytes": sum(f[1] for f in g),
                          "text_est": round(sum(f[1] for f in g) * ratio),
                          **({"also": [also_name] if shared else []} if also else {}), "files": g})
            numbered[dataset] += 1
        zst = sum(f[1] for f in fs)
        total += zst * ratio / 1e12
        print(f"{dataset:38}{len(fs):6}{zst / 1e12:8.2f}{zst * ratio / 1e12:9.1f}{len(groups):7}"
              + (f"  also in {also_name}" if shared else ""))
    for dataset, size in skipped.items():
        print(f"{dataset:38} excluded ({size / 1e12:.2f} TB)")

    with open(args.out, "x") as fh:  # never replace a plan: unit names must keep their meaning
        fh.writelines(json.dumps(u) + "\n" for u in units)
    print(f"{len(units)} units, ~{total:.0f} TB of text; about {total * 14.1:.0f} node-hours, "
          f"{total * SBU_PER_TB_TEXT:,.0f} SBU. Largest download {max(u['bytes'] for u in units) / 1e9:.0f} GB. -> {args.out}")


if __name__ == "__main__":
    main()
