"""Build a small index of difficult data and compare every answer with a plain text scan.

    python3 scripts/test_build.py SEED CPUS      # inside the container; ~30 s

Data: empty, repeated and long periodic documents, NUL and 4-byte characters,
blank lines, a missing final newline, .jsonl/.json.gz/.zst/.parquet. Checks count
(plain and split), position, text, metadata and document length. Works in $WORK
(default /tmp). SRC: source tree (default /infini-gram-mini/src).
"""
import gzip, json, os, random, subprocess, sys, time, shutil
sys.path.insert(0, os.environ.get("SRC", "/infini-gram-mini/src"))
import zstandard, pyarrow as pa, pyarrow.parquet as pq
from engine.src.engine import InfiniGramMiniEngine
R = random.Random(int(sys.argv[1])); W = f"{os.environ.get('WORK', '/tmp')}/test_build_{sys.argv[1]}"; shutil.rmtree(W, ignore_errors=True); os.makedirs(W + "/in/sub")
IDX = [sys.executable, "-m", "indexing.indexing"]
alpha = ["a", "b", " ", "\n", "é", "€", "😀", "Ω", "\t", "\\", '"']
def rnd(n): return "".join(R.choice(alpha) for _ in range(n))
long1, long2 = rnd(3000), rnd(2500)
docs = []
for i in range(1500):
    k = R.random()
    if k < .05: t = ""
    elif k < .15: t = long1[: R.randint(1100, 3000)]
    elif k < .25: t = rnd(R.randint(0, 40)) + long2 + rnd(R.randint(0, 5))
    elif k < .28: t = "a" * R.randint(1, 2500)
    elif k < .31: t = "ab" * R.randint(1, 1500)
    elif k < .35 and docs: t = R.choice(docs)[0]
    elif k < .37: t = "x\x00y" + rnd(20)
    else: t = rnd(R.randint(1, 200))
    docs.append((t, {"id": i, "url": f"http://e/{i}", "drop": "z" * 30}))
files = [("a.jsonl", 0, 400), ("b.json.gz", 400, 700), ("sub/c.jsonl.zst", 700, 1200), ("d.parquet", 1200, 1500)]
where = {}
for name, lo, hi in files:
    p = f"{W}/in/{name}"; part = docs[lo:hi]
    if name.endswith("parquet"):
        pq.write_table(pa.table({"text": [t for t, _ in part], "id": [m["id"] for _, m in part], "url": [m["url"] for _, m in part], "drop": [m["drop"] for _, m in part]}), p)
        for j in range(hi - lo): where[lo + j] = (name, j)
        continue
    out, line = [], 0
    for j, (t, m) in enumerate(part):
        if j % 37 == 5: out.append(""); line += 1            # blank lines
        out.append(json.dumps({"text": t, **m}, ensure_ascii=bool(j % 2))); where[lo + j] = (name, line); line += 1
    raw = ("\n".join(out) + ("\n" if lo else "")).encode()       # a.jsonl: no trailing newline
    open(p, "wb").write(gzip.compress(raw) if name.endswith("gz") else zstandard.compress(raw[:len(raw)//2]) + zstandard.compress(raw[len(raw)//2:]) if name.endswith("zst") else raw)
r = subprocess.run(IDX + ["--data_dir", W + "/in", "--save_dir", W + "/ix", "--num_shards", "3", "--mem", "2", "--cpus", sys.argv[2], "--drop_meta_keys", "drop"], capture_output=True, text=True, cwd=os.environ.get("SRC", "/infini-gram-mini/src"))
if r.returncode: print("BUILD FAILED", r.stderr[-1500:]); sys.exit(1)
os.rename(W + "/ix/shards.json", W + "/shards.json"); [shutil.rmtree(W + "/ix/" + d) for d in os.listdir(W + "/ix") if d.startswith("tmp")]
e = InfiniGramMiniEngine(W + "/ix", False, True)
truth = [t.replace("\x00", "").encode() for t, _ in docs]
def scan(q):
    hits = []
    for i, t in enumerate(truth):
        p = t.find(q)
        while p >= 0: hits.append((i, p)); p = t.find(q, p + 1)
    return hits
qs = [rnd(R.randint(1, 6)) for _ in range(60)] + ["a", "aa", "a" * 1200, "ab" * 700, "zzz", "xy", long1[:1050], long2, long1[200:1900]]
for _ in range(90):
    t = truth[R.randrange(1500)].decode(); n = R.choice([1, 3, 10, 50, 300, 1100, 2000])
    if t: a = R.randrange(len(t)); qs.append(t[a : a + n])
bad = checked = 0
for q in qs:
    qb = q.encode(); h = scan(qb); f = e.find(q)
    if f["cnt"] != len(h) or e.find(q, split=True)["cnt"] != len(h) or e.count(q)["count"] != len(h): bad += 1; print("COUNT", q[:30], f["cnt"], len(h)); continue
    if len(h) > 400: continue
    got = []
    for s, (lo, hi) in enumerate(f["segment_by_shard"]):
        for rank in range(lo, hi):
            ctx = R.choice([0, 7, 50, 5000]); d = e.get_doc_by_rank(s, rank, len(qb), ctx); checked += 1
            if "error" in d: bad += 1; continue
            m = json.loads(d["metadata"]); i = m["metadata"]["id"]
            if (m["path"], m["linenum"]) != where[i] or m["metadata"] != {"id": i, "url": f"http://e/{i}"} or d["doc_len"] != len(truth[i]): bad += 1; print("META", m, where[i], d["doc_len"], len(truth[i]))
            tb = d["text"].encode()
            if ctx == 5000: got.append((i, d["needle_offset"]))
            else: got.append((i, None))
            if tb not in truth[i] or tb[d["needle_offset"]:][: len(qb)] != qb or (ctx == 5000 and tb != truth[i]): bad += 1; print("TEXT", q[:20], i)
    if sorted(i for i, _ in got) != sorted(i for i, _ in h) or not {g for g in got if g[1] is not None} <= set(h): bad += 1; print("LOCATE", q[:30])
    w = e.search(q, 10, 20, early_stop=True)
    if len(w) != min(10, len(h)): bad += 1; print("EARLY", len(w), len(h))
print(f"seed {sys.argv[1]} cpus {sys.argv[2]}: {len(qs)} queries, {checked} occurrences read back, {bad} wrong; shards {e.num_shards}, docs {sum(os.path.getsize(W+'/ix/'+d+'/data_offset')//8 for d in os.listdir(W+'/ix'))}/1500")
shutil.rmtree(W)
sys.exit(bad > 0)
