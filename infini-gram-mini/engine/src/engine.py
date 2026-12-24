from __future__ import annotations

import codecs
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

from .models import CountResponse, DocResponse, EngineResponse, FindResponse
from .cpp_engine import Engine

# find(split=True): queries shorter than SPLIT_MIN_LEN bytes are searched as
# usual (at 256 bytes = 2 pieces the split gave no lower latency and less
# throughput: serve_bench jobs 30233462/30233463); piece length in bytes; and
# the most occurrences of the rarest piece that are verified one by one
# before falling back to the plain search.
SPLIT_MIN_LEN = 512
SPLIT_PIECE_LEN = 128
SPLIT_MAX_CANDIDATES = 4

# search(early_stop=True): shards searched in the first round (C++
# Engine::find_first); later rounds are sized from the hit rate.
EARLY_FIRST_ROUND = 8

_REQUIRED_FILES = ("data.fm9", "data_offset")
_REQUIRED_FILES_WITH_META = ("data.fm9", "data_offset", "meta.fm9", "meta_offset")


def _decode_window(raw: bytes) -> tuple[str, int, int]:
    """Decode a byte window that may start or end inside a UTF-8 character.

    Returns the text without those partial characters, the number of bytes
    dropped on the left, and the number of bytes kept. Invalid bytes elsewhere
    (from the corpus itself) become U+FFFD.
    """
    left = 0
    while left < min(3, len(raw)) and raw[left] & 0xC0 == 0x80:
        left += 1
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    text = decoder.decode(raw[left:])  # not final: an incomplete tail stays pending
    return text, left, len(raw) - left - len(decoder.getstate()[0])


def _sample_ranks(
    segments: list[tuple[int, int]], k: int, seed: str
) -> list[tuple[int, int]]:
    """k random (shard, rank) pairs out of all matches (all of them if there are fewer)."""
    total = sum(hi - lo for lo, hi in segments)
    picks = []
    for i in random.Random(seed).sample(range(total), min(k, total)):
        for s, (lo, hi) in enumerate(segments):
            if i < hi - lo:
                picks.append((s, lo + i))
                break
            i -= hi - lo
    return picks


class InfiniGramMiniEngine:
    """FM-index query engine over one or more pre-built index shards."""

    def __init__(
        self,
        index_dirs: str | list[str],
        load_to_ram: bool,
        get_metadata: bool,
    ) -> None:
        if sys.byteorder != "little":
            raise RuntimeError("InfiniGramMiniEngine requires a little-endian system.")

        if isinstance(index_dirs, str):
            # Single root directory: collect all immediate subdirectories as shards.
            root = index_dirs
            if not os.path.isdir(root):
                raise FileNotFoundError(f"Index root directory not found: {root!r}")
            index_dirs = sorted(
                os.path.join(root, d)
                for d in os.listdir(root)
                if os.path.isdir(os.path.join(root, d))
            )
            if not index_dirs:
                raise ValueError(f"No subdirectories found in index root: {root!r}")
        elif not isinstance(index_dirs, list) or not all(
            isinstance(d, str) for d in index_dirs
        ):
            raise TypeError("index_dirs must be a str or a list of strings.")
        if not index_dirs:
            raise ValueError("index_dirs must not be empty.")

        required = _REQUIRED_FILES_WITH_META if get_metadata else _REQUIRED_FILES
        for d in index_dirs:
            if not os.path.isdir(d):
                raise FileNotFoundError(f"Index directory not found: {d!r}")
            missing = [f for f in required if not os.path.exists(os.path.join(d, f))]
            if missing:
                raise FileNotFoundError(
                    f"Index directory {d!r} is missing required file(s): {missing}. "
                    "Has indexing completed successfully?"
                )

        self._index_dirs = index_dirs
        self._load_to_ram = load_to_ram
        self._get_metadata = get_metadata
        self._engine = Engine(index_dirs, load_to_ram, get_metadata)

    @property
    def madvised_mappings(self) -> int:
        """Index mappings marked MADV_RANDOM (mmap mode; INFINIGRAM_MADVISE=normal disables)."""
        return self._engine.madvised_mappings()

    @property
    def num_shards(self) -> int:
        """Number of index shards loaded."""
        return len(self._index_dirs)

    def __repr__(self) -> str:
        return (
            f"InfiniGramMiniEngine("
            f"num_shards={self.num_shards}, "
            f"load_to_ram={self._load_to_ram}, "
            f"get_metadata={self._get_metadata})"
        )

    def __enter__(self) -> InfiniGramMiniEngine:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    @property
    def split_stats(self) -> dict[str, int]:
        """Outcomes of split searches so far (see find(split=True))."""
        short, verified, fallback, absent = self._engine.split_stats()
        return {"short": short, "verified": verified, "fallback": fallback, "absent": absent}

    @property
    def early_stats(self) -> dict[str, int]:
        """search(early_stop=True) so far: calls and shards searched in total."""
        calls, shards = self._engine.early_stats()
        return {"calls": calls, "shards_searched": shards}

    def find(self, query: str, split: bool = False) -> EngineResponse[FindResponse]:
        """Return the suffix-array interval [lo, hi) per shard where *query* occurs.

        split=True: for queries of at least SPLIT_MIN_LEN bytes, search
        pieces of the query in parallel and verify where they meet, instead of
        one byte-by-byte chain (C++ Engine::find_split). Same result; lower
        latency for one long query when the index is on disk, more total work
        per query (so lower throughput on a fully loaded server). Shorter
        queries are searched as usual.
        """
        if not isinstance(query, str):
            raise TypeError(f"query must be str, got {type(query).__name__!r}")
        if split and len(query.encode()) >= SPLIT_MIN_LEN:
            result = self._engine.find_split(query, SPLIT_PIECE_LEN, SPLIT_MAX_CANDIDATES)
        else:
            result = self._engine.find(query)
        return {"cnt": result.cnt, "segment_by_shard": result.segment_by_shard}

    def count(self, query: str, split: bool = False) -> EngineResponse[CountResponse]:
        """Return the number of times *query* appears in the indexed corpus (split: see find)."""
        if not isinstance(query, str):
            raise TypeError(f"query must be str, got {type(query).__name__!r}")
        if split and len(query.encode()) >= SPLIT_MIN_LEN:
            return {"count": self._engine.find_split(query, SPLIT_PIECE_LEN, SPLIT_MAX_CANDIDATES).cnt}
        result = self._engine.count(query)
        return {"count": result.count}

    def get_doc_by_rank(
        self,
        s: int,
        rank: int,
        needle_len: int,
        max_ctx_len: int,
    ) -> EngineResponse[DocResponse]:
        """Retrieve the document containing the occurrence at position *rank* in shard *s*."""
        if not 0 <= s < self.num_shards:
            raise ValueError(
                f"Shard index s={s} is out of range [0, {self.num_shards})."
            )
        if rank < 0:
            raise ValueError(f"rank must be non-negative, got {rank}.")
        if needle_len < 0:
            raise ValueError(f"needle_len must be non-negative, got {needle_len}.")
        if max_ctx_len < 0:
            raise ValueError(f"max_ctx_len must be non-negative, got {max_ctx_len}.")

        result = self._engine.get_doc_by_rank(s, rank, needle_len, max_ctx_len)
        disp_len, needle_offset = result.disp_len, result.needle_offset
        try:
            text = result.text
        except UnicodeDecodeError as exc:
            # The window is cut by bytes: drop the partial characters at its edges.
            text, left, disp_len = _decode_window(exc.object)
            needle_offset -= left
        return {
            "doc_ix": result.doc_ix,
            "doc_len": result.doc_len,
            "disp_len": disp_len,
            "needle_offset": needle_offset,
            "metadata": result.metadata,
            "text": text,
        }

    def count_batch(self, queries: list[str]) -> list[EngineResponse[CountResponse]]:
        """Count occurrences for multiple queries. Returns one result per query."""
        return [self.count(q) for q in queries]

    def find_batch(self, queries: list[str]) -> list[EngineResponse[FindResponse]]:
        """Find suffix-array intervals for multiple queries. Returns one result per query."""
        return [self.find(q) for q in queries]

    def search(
        self,
        query: str,
        max_results: int = 10,
        max_ctx_len: int = 200,
        max_parallel: int | None = None,
        split: bool = False,
        early_stop: bool = False,
        sample_seed: int | None = None,
        segments: list[tuple[int, int]] | None = None,
    ) -> list[EngineResponse[DocResponse]]:
        """Find occurrences and retrieve up to *max_results* documents round-robin across shards.

        The documents are fetched concurrently on up to *max_parallel* threads
        (default: one per document; 1 fetches them one after the other). Each
        fetch is a locate + extract of mostly uncached index pages, and the C++
        call releases the GIL, so this cuts the latency of a search to about
        that of its slowest fetch. The result order is the same either way.
        split: passed to find().
        early_stop: search shards in rounds and stop once *max_results*
        occurrences are found (C++ Engine::find_first): far fewer shards
        searched for common queries; the documents then come from the
        searched shards only. Ignores split.
        sample_seed: None takes the first matches of each shard in suffix-array
        order, i.e. alphabetically by the text that follows the query (line
        breaks and symbols first). An integer takes a random sample of all
        matches instead, the same one for the same query and seed.
        segments: segment_by_shard of an earlier find(query), to not search again.
        """
        if segments is not None:
            find_result = {"segment_by_shard": segments}
        elif early_stop and query:
            r = self._engine.find_first(query, max_results, EARLY_FIRST_ROUND)
            find_result = {"cnt": r.cnt, "segment_by_shard": r.segment_by_shard}
        else:
            find_result = self.find(query, split=split)
        if "error" in find_result:
            return [find_result]  # type: ignore[list-item]

        needle_len = len(query.encode())

        segments = find_result["segment_by_shard"]
        if sample_seed is not None:
            picks = _sample_ranks(segments, max_results, f"{sample_seed}:{query}")
            return self._fetch(picks, needle_len, max_ctx_len, max_parallel)

        # Pick (shard, rank) pairs round-robin across shards, in result order.
        pointers = [lo for lo, _ in segments]
        ends = [hi for _, hi in segments]
        picks: list[tuple[int, int]] = []
        while len(picks) < max_results:
            advanced = False
            for s in range(self.num_shards):
                if len(picks) >= max_results:
                    break
                if pointers[s] < ends[s]:
                    picks.append((s, pointers[s]))
                    pointers[s] += 1
                    advanced = True
            if not advanced:
                break

        return self._fetch(picks, needle_len, max_ctx_len, max_parallel)

    def _fetch(
        self,
        picks: list[tuple[int, int]],
        needle_len: int,
        max_ctx_len: int,
        max_parallel: int | None,
    ) -> list[EngineResponse[DocResponse]]:
        """Retrieve the documents of (shard, rank) pairs; adds the shard number to each."""

        def one(pick: tuple[int, int]) -> EngineResponse[DocResponse]:
            s, rank = pick
            return {**self.get_doc_by_rank(s, rank, needle_len, max_ctx_len), "shard": s}

        workers = min(len(picks), max_parallel or len(picks))
        if workers <= 1:
            return [one(p) for p in picks]
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(one, picks))
