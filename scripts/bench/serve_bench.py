"""Serving benchmark for the infini-gram-mini engine (mock of a query VM).

    python3 serve_bench.py INDEX_ROOT QUERIES.json OUT.jsonl [--shards 0,1,...]
                           [--conc 1,16,64] [--ops count,search] [--max_q 300]
                           [--max_s 90] [--scaling 1,5,20] [--procs 1]
                           [--modes plain,split,early]

Loads the shards under INDEX_ROOT (mmap, as a server would), then for every
query class in QUERIES.json (see make_queries.py), operation and concurrency
level runs up to --max_q queries or --max_s seconds, whichever comes first.
No query is used twice (main runs take the first 900 of a class, scaling
runs b64 from 1500 on), so the page cache only helps through the parts of the
index that all queries share.

Operations:
  count   engine.count(q): backward search in every shard (one thread each).
  search  engine.search(q, max_results=10, max_ctx_len=200): count + locate
          and extract up to 10 documents, what a UI shows for one query.

Concurrency: C users at once. With --procs 1 (default) one process runs a
thread pool of C workers (the engine releases the GIL). With --procs P, P
worker processes each load the engine (the mmapped index is shared through the
page cache) and run C/P threads, like a server with P worker processes; this
avoids contention between threads of one process. Writes one JSON line per
run: latency p50/p90/p99/max, queries per second, matches found.

--scaling N1,N2,...: also run count/b64 at the highest concurrency with the
first N shards loaded, to see how throughput falls with the number of shards.
"""
import argparse, json, os, statistics, sys, time
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor

# ENGINE_ROOT: a directory holding engine/src (with a compiled cpp_engine),
# to test an engine built from the repo instead of the container's.
sys.path.insert(0, os.environ.get("ENGINE_ROOT", "/infini-gram-mini/src"))
from engine.src.engine import InfiniGramMiniEngine  # noqa: E402


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def timed(eng, op, queries, conc, deadline, split=False, early=False):
    """Run queries on `conc` threads; return [(seconds, matches)] for those
    started before `deadline`. split: engine find(split=True) for long queries.
    early: search(early_stop=True)."""

    def one(q):
        if time.time() > deadline:
            return None
        t = time.perf_counter()
        if op == "count":
            n = eng.count(q, split=split)["count"]
        else:
            # Pass early_stop only when used: engines built before it lack it.
            kw = {"early_stop": True} if early else {}
            n = len(eng.search(q, max_results=10, max_ctx_len=200, split=split, **kw))
        return time.perf_counter() - t, n

    with ThreadPoolExecutor(max(1, conc)) as ex:
        return [r for r in ex.map(one, queries) if r is not None]


def load(dirs):
    return InfiniGramMiniEngine(index_dirs=dirs, load_to_ram=False, get_metadata=False)


def _worker(dirs, conn):
    eng = load(dirs)
    conn.send(eng.madvised_mappings)
    while True:
        msg = conn.recv()
        if msg is None:
            return
        if msg in ("split_stats", "early_stats"):
            conn.send(getattr(eng, msg))
            continue
        op, queries, conc, deadline, split, early = msg
        conn.send(timed(eng, op, queries, conc, deadline, split, early))


class Pool:
    """P processes, each with its own engine on `dirs`."""

    def __init__(self, dirs, procs):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for _ in range(procs):
            a, b = ctx.Pipe()
            pr = ctx.Process(target=_worker, args=(dirs, b), daemon=True)
            pr.start()
            self.conns.append(a)
            self.procs.append(pr)
        self.madvised_mappings = [c.recv() for c in self.conns]

    def timed(self, op, queries, conc, deadline, split=False, early=False):
        # Use min(P, conc) processes so conc stays the number of users at once;
        # split queries round-robin and threads as evenly as possible.
        P = min(len(self.conns), conc)
        busy = self.conns[:P]
        for i, c in enumerate(busy):
            c.send((op, queries[i::P], conc // P + (i < conc % P), deadline, split, early))
        return [r for c in busy for r in c.recv()]

    def _stats(self, name):
        tot = {}
        for c in self.conns:
            c.send(name)
            for k, v in c.recv().items():
                tot[k] = tot.get(k, 0) + v
        return tot

    @property
    def split_stats(self):
        return self._stats("split_stats")

    @property
    def early_stats(self):
        return self._stats("early_stats")

    def close(self):
        for c in self.conns:
            c.send(None)
        for pr in self.procs:
            pr.join()


def run(eng, op, queries, conc, max_q, max_s, split=False, early=False):
    """eng: an engine (threads in this process) or a Pool (worker processes)."""
    queries = queries[:max_q]
    deadline = time.time() + max_s
    t0 = time.perf_counter()
    if isinstance(eng, Pool):
        res = eng.timed(op, queries, conc, deadline, split, early)
    else:
        res = timed(eng, op, queries, conc, deadline, split, early)
    wall = time.perf_counter() - t0
    lat = [r[0] for r in res]
    found = [r[1] for r in res]
    if not lat:
        return {"n": 0}
    return {
        "n": len(lat), "wall_s": round(wall, 2), "qps": round(len(lat) / wall, 2),
        "p50_ms": round(pct(lat, 50) * 1e3, 1), "p90_ms": round(pct(lat, 90) * 1e3, 1),
        "p99_ms": round(pct(lat, 99) * 1e3, 1), "max_ms": round(max(lat) * 1e3, 1),
        "mean_ms": round(statistics.mean(lat) * 1e3, 1),
        "with_matches": sum(1 for f in found if f > 0),
    }



def check_early(eng, queries, classes, n):
    """search(early_stop=True) against the full search on the first n queries
    of each class: searched shards give the full segment, unsearched ones an
    empty one; as many documents; the same ones when there are fewer than 10."""
    bad = 0
    for cls in classes:
        for q in queries[cls][:n]:
            full = eng.find(q)
            r = eng._engine.find_first(q, 10, 8)
            ok = all(tuple(p) == tuple(f) or tuple(p) == (0, 0)
                     for p, f in zip(r.segment_by_shard, full["segment_by_shard"]))
            ok &= min(10, full["cnt"]) <= r.cnt <= full["cnt"]
            a = eng.search(q, max_results=10, early_stop=True)
            b = eng.search(q, max_results=10)
            ok &= len(a) == len(b)
            if full["cnt"] < 10:
                key = lambda x: x.get("doc_ix", -1)  # -1: error entry (UTF-8 cut)
                ok &= sorted(map(key, a)) == sorted(map(key, b))
            bad += not ok
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index_root")
    ap.add_argument("queries")
    ap.add_argument("out")
    ap.add_argument("--shards", default=None, help="comma list; default all NN dirs")
    ap.add_argument("--conc", default="1,16,64")
    ap.add_argument("--ops", default="count,search")
    ap.add_argument("--classes", default="w2,b64,b256,b1024,neg64")
    ap.add_argument("--max_q", type=int, default=150)
    ap.add_argument("--max_s", type=float, default=90)
    ap.add_argument("--scaling", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--modes", default="plain",
                    help="plain,split,early: run every (class, op, conc) once per mode, each on "
                         "its own queries; split = engine find(split=True); early = "
                         "search(early_stop=True) (search only)")
    ap.add_argument("--check_early", type=int, default=0,
                    help="first check search(early_stop=True) against the full search on N "
                         "queries per class (from the end of each class); exit 1 on a mismatch")
    ap.add_argument("--procs", type=int, default=1,
                    help="worker processes (each loads the engine); threads are split over them")
    a = ap.parse_args()

    shard_dirs = sorted(d for d in os.listdir(a.index_root) if d.isdigit())
    if a.shards:
        shard_dirs = [f"{int(s):02d}" for s in a.shards.split(",")]
    dirs = [os.path.join(a.index_root, d) for d in shard_dirs]
    queries = json.load(open(a.queries))
    out = open(a.out, "a")

    def emit(rec):
        rec = {"label": a.label, **rec}
        print(json.dumps(rec), flush=True)
        out.write(json.dumps(rec) + "\n")
        out.flush()

    def make(ds):
        return Pool(ds, a.procs) if a.procs > 1 else load(ds)

    t = time.time()
    eng = make(dirs)
    emit({"event": "load", "shards": len(dirs), "procs": a.procs,
          "load_s": round(time.time() - t, 1),
          "madvise": os.environ.get("INFINIGRAM_MADVISE", "random"),
          "madvised_mappings": eng.madvised_mappings})

    if a.check_early:
        e = load(dirs) if isinstance(eng, Pool) else eng
        tail = {c: queries[c][-a.check_early:] for c in a.classes.split(",")}
        t = time.time()
        bad = check_early(e, tail, list(tail), a.check_early)
        emit({"event": "check_early", "queries": a.check_early * len(tail), "bad": bad,
              "s": round(time.time() - t, 1)})
        if bad:
            sys.exit(1)

    # Each (class, op, conc) run gets its own slice of the class's queries, so
    # no query is repeated within a process.
    concs = [int(c) for c in a.conc.split(",")]
    for cls in a.classes.split(","):
        qs = queries[cls]
        k = 0
        for op in a.ops.split(","):
            for c in concs:
                for mode in a.modes.split(","):
                    if mode == "early" and op != "search":
                        continue  # counts must be exact: every shard
                    sl = qs[k:k + a.max_q]
                    if len(sl) < a.max_q:  # wrap around if the class runs out
                        sl = qs[:a.max_q]
                    k += len(sl)
                    rec = {"shards": len(dirs), "procs": a.procs, "class": cls, "op": op, "conc": c}
                    if mode != "plain":
                        rec["mode"] = mode
                    st0 = eng.early_stats if mode == "early" else None
                    res = run(eng, op, sl, c, a.max_q, a.max_s, split=mode == "split",
                              early=mode == "early")
                    if st0 is not None and res.get("n"):
                        st1 = eng.early_stats
                        calls = st1["calls"] - st0["calls"]
                        res["mean_shards_searched"] = round(
                            (st1["shards_searched"] - st0["shards_searched"]) / max(1, calls), 2)
                    emit({**rec, **res})
    if "split" in a.modes:
        emit({"event": "split_stats", **eng.split_stats})

    if isinstance(eng, Pool):
        eng.close()
    del eng

    if a.scaling:
        cmax = max(concs)
        qs = queries["b64"]
        for i, ns in enumerate(int(x) for x in a.scaling.split(",")):
            e = make(dirs[:ns])
            sl = qs[1500 + i * a.max_q:][:a.max_q]  # unused by the main runs
            emit({"scaling": True, "shards": ns, "procs": a.procs, "class": "b64", "op": "count",
                  "conc": cmax, **run(e, "count", sl, cmax, a.max_q, a.max_s)})
            if isinstance(e, Pool):
                e.close()
            del e


if __name__ == "__main__":
    main()
