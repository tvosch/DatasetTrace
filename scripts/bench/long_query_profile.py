"""Where does the time of a long count go? (shard size vs query length)

    python3 long_query_profile.py INDEX_ROOT QUERIES.json OUT.jsonl [--label X]

The engine's count is sdsl::backward_search over the whole query: one step
per byte, from the last byte to the first, each step depending on the
previous one. Shards run in parallel threads, so one query waits for the
slowest shard's chain of steps.

Part A (narrowing): for 200 1,024-byte queries (class b1024), the number of
matches of the query's last L bytes, i.e. the suffix-array interval after L
backward steps, for L = 8 ... 1024 (total and widest shard).

Part B (cost by length): one user, one query at a time. For each L in
16/64/256/1024, 60 queries never used before in this process (cold where
the cache is too small), each the last L bytes of a b1024 query. Per query:
latency, and the process's minor/major page faults (from /proc/self/stat; the
engine's shard threads are in this process, nothing else runs).
"""
import argparse, json, os, statistics, sys, time

sys.path.insert(0, "/infini-gram-mini/src")
from engine.src.engine import InfiniGramMiniEngine  # noqa: E402

LENGTHS_A = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
LENGTHS_B = [16, 64, 256, 1024]


def faults():
    f = open("/proc/self/stat").read().rsplit(")", 1)[1].split()
    return int(f[7]), int(f[9])  # minflt, majflt (fields 10 and 12)


def tail(q, n):
    """Last n bytes of q, cut to a UTF-8 character boundary."""
    b = q.encode()[-n:]
    return b.decode("utf-8", errors="ignore")


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index_root")
    ap.add_argument("queries")
    ap.add_argument("out")
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    dirs = [os.path.join(a.index_root, d) for d in sorted(os.listdir(a.index_root)) if d.isdigit()]
    eng = InfiniGramMiniEngine(index_dirs=dirs, load_to_ram=False, get_metadata=False)
    qs = json.load(open(a.queries))["b1024"]
    out = open(a.out, "a")

    def emit(rec):
        rec = {"label": a.label, "shards": len(dirs), **rec}
        print(json.dumps(rec), flush=True)
        out.write(json.dumps(rec) + "\n")
        out.flush()

    # Part B first, so its queries meet a cache that Part A has not warmed.
    # Query sets: b1024[0:60], [60:120], ... one block per length.
    for i, L in enumerate(LENGTHS_B):
        lat, mn, mj, cnt = [], [], [], []
        for q in qs[i * 60:(i + 1) * 60]:
            q = tail(q, L)
            f0 = faults()
            t = time.perf_counter()
            c = eng.count(q)["count"]
            lat.append(time.perf_counter() - t)
            f1 = faults()
            mn.append(f1[0] - f0[0])
            mj.append(f1[1] - f0[1])
            cnt.append(c)
        emit({"part": "B", "bytes": L, "n": len(lat),
              "p50_ms": round(pct(lat, 50) * 1e3, 1), "p90_ms": round(pct(lat, 90) * 1e3, 1),
              "mean_ms": round(statistics.mean(lat) * 1e3, 1),
              "minflt_mean": round(statistics.mean(mn)), "majflt_mean": round(statistics.mean(mj)),
              "ms_per_byte": round(statistics.mean(lat) * 1e3 / L, 3),
              "faults_per_byte_per_shard": round(statistics.mean([x + y for x, y in zip(mn, mj)])
                                                 / L / len(dirs), 2),
              "with_matches": sum(c > 0 for c in cnt)})

    # Part A: narrowing of the interval with the number of backward steps.
    rows = {L: [] for L in LENGTHS_A}
    for q in qs[300:500]:
        for L in LENGTHS_A:
            segs = eng.find(tail(q, L))["segment_by_shard"]
            sizes = [hi - lo for lo, hi in segs]
            rows[L].append((sum(sizes), max(sizes)))
    for L in LENGTHS_A:
        tot = [r[0] for r in rows[L]]
        emit({"part": "A", "bytes": L, "n": len(tot),
              "count_p50": pct(tot, 50), "count_p90": pct(tot, 90), "count_max": max(tot),
              "widest_shard_p50": pct([r[1] for r in rows[L]], 50),
              "frac_count_le_1": round(sum(t <= 1 for t in tot) / len(tot), 3),
              "frac_count_le_10": round(sum(t <= 10 for t in tot) / len(tot), 3),
              "frac_count_le_100": round(sum(t <= 100 for t in tot) / len(tot), 3)})


if __name__ == "__main__":
    main()
