"""Check that two indexes of the same corpus give the same answers.

    python3 compare_indexes.py INDEX_A INDEX_B QUERIES.json [--n 100] [--start 2000]
                               [--readback 20] [--threads 64] [--split]

INDEX_A and INDEX_B are index roots with NN/ shard directories built from the
same input with a different number of shards (e.g. hplt3-nld-v2, 20 shards,
and hplt3-nld-big4, 4 shards). For --n queries per class of QUERIES.json
(see make_queries.py), from position --start on:
  1. count(q) must be equal in A and B (the sharding must not change counts);
  2. for queries with matches, up to --readback occurrences per query are read
     back from B with get_doc_by_rank, and the query bytes must be at
     needle_offset (checks the suffix array samples of B).
Prints one JSON line with the totals; exits 1 on any mismatch.
"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/infini-gram-mini/src")
from engine.src.engine import InfiniGramMiniEngine  # noqa: E402


def load(root):
    dirs = [os.path.join(root, d) for d in sorted(os.listdir(root)) if d.isdigit()]
    return InfiniGramMiniEngine(index_dirs=dirs, load_to_ram=False, get_metadata=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("queries")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=2000)
    ap.add_argument("--readback", type=int, default=20)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--classes", default="w2,b64,b256,b1024,neg64")
    ap.add_argument("--split", action="store_true",
                    help="search B with find(split=True) (A as usual): checks the split search too")
    a = ap.parse_args()

    ea, eb = load(a.a), load(a.b)
    qs_all = json.load(open(a.queries))
    tot = {"queries": 0, "count_mismatch": 0, "with_matches": 0, "occurrences": 0,
           "readback_checked": 0, "readback_bad": 0, "readback_undecodable": 0}
    examples = []

    def check(q):
        ca, cb = ea.count(q)["count"], eb.count(q, split=a.split)["count"]
        r = {"ca": ca, "cb": cb, "checked": 0, "bad": 0, "undecodable": 0}
        if cb == 0 or a.readback == 0:
            return q, r
        qb = q.encode()
        segs = eb.find(q, split=a.split)["segment_by_shard"]
        left = a.readback
        for s, (lo, hi) in enumerate(segs):
            for rank in range(lo, min(hi, lo + left)):
                d = eb.get_doc_by_rank(s, rank, len(qb), 2 * len(qb))
                left -= 1
                if "error" in d:
                    r["undecodable"] += 1
                    continue
                r["checked"] += 1
                t = d["text"].encode()
                if t[d["needle_offset"]:d["needle_offset"] + len(qb)] != qb:
                    r["bad"] += 1
            if left <= 0:
                break
        return q, r

    for cls in a.classes.split(","):
        qs = qs_all[cls][a.start:a.start + a.n]
        with ThreadPoolExecutor(a.threads) as ex:
            for q, r in ex.map(check, qs):
                tot["queries"] += 1
                tot["with_matches"] += r["cb"] > 0
                tot["occurrences"] += r["cb"]
                tot["readback_checked"] += r["checked"]
                tot["readback_bad"] += r["bad"]
                tot["readback_undecodable"] += r["undecodable"]
                if r["ca"] != r["cb"] or r["bad"]:
                    tot["count_mismatch"] += r["ca"] != r["cb"]
                    if len(examples) < 10:
                        examples.append({"class": cls, "q": q[:80], **r})
        print(json.dumps({"class_done": cls, **tot}), flush=True)

    if a.split:
        print(json.dumps({"split_stats_b": eb.split_stats}), flush=True)
    print(json.dumps({"result": "OK" if not (tot["count_mismatch"] or tot["readback_bad"])
                      else "MISMATCH", **tot, "examples": examples}), flush=True)
    sys.exit(0 if tot["count_mismatch"] == 0 and tot["readback_bad"] == 0 else 1)


if __name__ == "__main__":
    main()
