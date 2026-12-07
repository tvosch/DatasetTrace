"""Make a query set for serve_bench.py from HPLT3 source documents.

    python3 make_queries.py OUT.json SRC.jsonl.zst[:FIRST_LINE] ...

Classes (N each): w2 (two words), b64 / b256 / b1024 (substrings of that many
bytes, so present in the index), neg64 (32 bytes of one document + 32 bytes of
another: almost never present). Substrings start at a word boundary and are
cut back to whole UTF-8 characters.
"""
import io, json, random, sys
import zstandard

N, DOCS_PER_FILE = 2500, 20000
rng = random.Random(0)
docs = []
for arg in sys.argv[2:]:
    path, _, first = arg.partition(":")
    first = int(first or 0)
    with open(path, "rb") as f:
        r = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8")
        for i, line in enumerate(r):
            if i < first:
                continue
            if i >= first + DOCS_PER_FILE:
                break
            t = json.loads(line)["text"].encode()
            if len(t) >= 2048:
                docs.append(t)

def piece(nbytes):
    d = rng.choice(docs)
    s = rng.randrange(0, len(d) - nbytes)
    while s > 0 and d[s - 1:s] not in (b" ", b"\n"):
        s -= 1
    return d[s:s + nbytes].decode("utf-8", "ignore")

out = {"w2": [], "b64": [], "b256": [], "b1024": [], "neg64": []}
while len(out["w2"]) < N:
    w = rng.choice(docs).decode("utf-8", "ignore").split()
    if len(w) > 2:
        i = rng.randrange(len(w) - 1)
        out["w2"].append(w[i] + " " + w[i + 1])
for k in ("b64", "b256", "b1024"):
    out[k] = [piece(int(k[1:])) for _ in range(N)]
out["neg64"] = [piece(32) + piece(32) for _ in range(N)]
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False)
print({k: len(v) for k, v in out.items()}, "from", len(docs), "docs")
