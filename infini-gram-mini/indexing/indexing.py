"""Build FM-index shards from raw text files (parquet, jsonl, json.gz, zst/zstd).

Cluster workflow (see scripts/submit_index.sh):

1. ``--dry_run``    prints the shard count from file sizes only (instant).
2. ``--plan_only``  counts lines once and writes the shard plan (``shards.json``).
3. ``--shard_id N`` (one Slurm array task per shard) reads the plan and builds
   shard N; it never re-counts lines.

Dry run and plan use the same packing code, so the dry-run count is exact.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import glob as _glob
import gzip
import json
import logging
import math
import multiprocessing as mp
import os
import random
import resource
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

import numpy as np

try:
    import orjson

    _loads = orjson.loads
except ImportError:  # pragma: no cover - orjson is optional
    _loads = json.loads

_SA_MIN_CHUNK: int = 1_000
_SDSL_HEADER: int = 8
_FEW_FILES_LIMIT: int = 50
_READ_CHUNK: int = 1 << 24  # 16 MiB of decompressed data per read
_PLAN_VERSION: int = 1
_STEPS_FILE: str = "steps.json"  # finished steps of a shard still being built
# All that a shard stopped during step 1 can contain.
_STEP1_FILES: frozenset[str] = frozenset(
    {"text_data.sdsl", "text_meta.sdsl", "data_offset", "meta_offset", "steps.tmp"}
)
_PIECES_PER_TARGET: int = 2  # split big files into pieces of <= target / 2
_SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".parquet",
    ".jsonl",
    ".json.gz",
    ".jsonl.gz",
    ".zst",
    ".zstd",
)
_INDEXING_DIR: Path = Path(__file__).resolve().parent
# Files a query engine needs from each shard directory.
SHARD_OUTPUT_FILES: tuple[str, ...] = (
    "data.fm9",
    "data_offset",
    "meta.fm9",
    "meta_offset",
    "manifest.json",
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Record parsing
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RecordSpec:
    """How one JSON record becomes a (text, metadata) pair."""

    doc_sep: bytes
    text_key: str
    meta_keys: tuple[str, ...] | None = None  # None = keep every non-text field
    drop_meta_keys: tuple[str, ...] = ()

    def filter_meta(self, record: dict) -> dict:
        if self.meta_keys is not None:
            kept = {k: record[k] for k in self.meta_keys if k in record}
            for key in self.meta_keys:  # "metadata.url": url inside metadata
                outer, _, inner = key.partition(".")
                nested = record.get(outer) if inner else None
                if isinstance(nested, dict) and inner in nested:
                    kept.setdefault(inner, nested[inner])
            return kept
        if self.drop_meta_keys:
            return {k: v for k, v in record.items() if k not in self.drop_meta_keys}
        return record


def _parse_record(
    line: bytes | str, spec: RecordSpec, rel_path: str, linenum: int
) -> tuple[bytes, bytes]:
    """Parse one JSON record into a (data, meta) binary pair."""
    try:
        record = _loads(line)
        text = record.pop(spec.text_key)
        if not isinstance(text, str):
            raise TypeError(f"{spec.text_key!r} is {type(text).__name__}, not a string")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Bad record in {rel_path}, line {linenum} (from 0): {exc!r}") from None
    # Byte 0 ends the index text and may occur only once (sdsl asserts it),
    # so NUL characters inside documents (e.g. in source code) are dropped.
    if "\x00" in text:
        text = text.replace("\x00", "")
    data = spec.doc_sep + text.encode("utf-8")
    meta = (
        json.dumps(
            {"path": rel_path, "linenum": linenum, "metadata": spec.filter_meta(record)}
        )
        + "\n"
    ).encode("utf-8")
    return data, meta


def _is_blank(line: bytes | str) -> bool:
    return not line or line.isspace()


# ---------------------------------------------------------------------------
# Reading source files
# ---------------------------------------------------------------------------


def _open_binary(path: str) -> BinaryIO:
    """Open a line-oriented source file as a decompressed binary stream."""
    if path.endswith(".gz"):
        return gzip.open(path, "rb")
    if path.endswith((".zst", ".zstd")):
        import zstandard as zstd

        return zstd.ZstdDecompressor().stream_reader(
            open(path, "rb"), read_across_frames=True, closefd=True
        )
    if path.endswith(".jsonl"):
        return open(path, "rb")
    raise ValueError(f"Unsupported file format: {path!r}")


def _count_lines(path: str) -> int:
    """Count records in a source file (binary newline counting, no decoding)."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        return pq.read_metadata(path).num_rows
    count, last = 0, b"\n"
    with _open_binary(path) as fh:
        while chunk := fh.read(_READ_CHUNK):
            count += chunk.count(b"\n")
            last = chunk[-1:]
    if last != b"\n":  # final record without a trailing newline
        count += 1
    return count


def _iter_lines(path: str, start_line: int, end_line: int) -> Iterator[bytes | str]:
    """Yield records [start_line, end_line) of a source file; end_line=-1 means EOF.

    Line-oriented files are read in binary chunks. Lines before start_line are
    skipped by counting newlines in each chunk, without splitting or decoding
    them, so late slices of a big file no longer pay to parse the early part.
    """
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        rows = pq.read_table(path).to_pylist()
        stop = end_line if end_line != -1 else len(rows)
        yield from (json.dumps(row) for row in rows[start_line:stop])
        return

    remaining = None if end_line == -1 else end_line - start_line
    if remaining is not None and remaining <= 0:
        return
    to_skip = start_line
    pending = b""
    with _open_binary(path) as fh:
        while chunk := fh.read(_READ_CHUNK):
            if to_skip:
                n = chunk.count(b"\n")
                if n < to_skip:
                    to_skip -= n
                    continue
                pos = -1
                for _ in range(to_skip):
                    pos = chunk.index(b"\n", pos + 1)
                chunk = chunk[pos + 1 :]
                to_skip = 0
            pending += chunk
            lines = pending.split(b"\n")
            pending = lines.pop()
            for line in lines:
                if remaining is not None:
                    if remaining <= 0:
                        return
                    remaining -= 1
                yield line
            if remaining is not None and remaining <= 0:
                return
    if pending and not to_skip and (remaining is None or remaining > 0):
        yield pending


# ---------------------------------------------------------------------------
# Step 1: prepare
# ---------------------------------------------------------------------------


def _sdsl_finalize(fout: BinaryIO) -> None:
    """Append the null-byte sentinel, pad to 8-byte alignment, and write the SDSL header."""
    content_bytes = fout.tell() - _SDSL_HEADER
    fout.write(b"\x00")
    pad = 7 - content_bytes % 8
    if pad:
        fout.write(b"\x00" * pad)
    fout.seek(0)
    fout.write(int((content_bytes + 1) * 8).to_bytes(8, "little"))


def _prepare_few(
    files: list[tuple[str, int, int]],
    common_dir: str,
    save_dir: str,
    spec: RecordSpec,
    batch_size: int,
    cpus: int,
) -> None:
    """Sequential prepare path for small numbers of source files."""
    save = Path(save_dir)
    t0 = time.time()

    with (
        open(save / "text_data.sdsl", "wb") as ds_fout,
        open(save / "data_offset", "wb") as od_fout,
        open(save / "text_meta.sdsl", "wb") as mt_fout,
        open(save / "meta_offset", "wb") as om_fout,
        mp.get_context("fork").Pool(cpus) as pool,
    ):
        ds_fout.write(b"\x00" * _SDSL_HEADER)
        mt_fout.write(b"\x00" * _SDSL_HEADER)
        od = om = 0

        def flush(batch: list) -> None:
            nonlocal od, om
            for data, meta in pool.starmap(_parse_record, batch):
                ds_fout.write(data)
                od_fout.write(od.to_bytes(8, "little"))
                od += len(data)
                mt_fout.write(meta)
                om_fout.write(om.to_bytes(8, "little"))
                om += len(meta)

        for path, start_line, end_line in files:
            rel = os.path.relpath(path, common_dir)
            batch: list = []
            for linenum, line in enumerate(
                _iter_lines(path, start_line, end_line), start_line
            ):
                if _is_blank(line):
                    continue
                batch.append((line, spec, rel, linenum))
                if len(batch) >= batch_size:
                    flush(batch)
                    batch = []
                    gc.collect()
            if batch:
                flush(batch)
            gc.collect()

        _sdsl_finalize(ds_fout)
        _sdsl_finalize(mt_fout)

    log.info("  few-files prepare done in %.1f s", time.time() - t0)


def _map_worker(
    filenum: int,
    path: str,
    start_line: int,
    end_line: int,
    tmp_dir: str,
    spec: RecordSpec,
    rel_path: str,
) -> None:
    """Parse one source file slice into temporary binary shard files."""
    tmp = Path(tmp_dir)
    with (
        open(tmp / f"text_data.{filenum:04d}", "wb") as ds_fout,
        open(tmp / f"data_offset.{filenum:04d}", "wb") as od_fout,
        open(tmp / f"text_meta.{filenum:04d}", "wb") as mt_fout,
        open(tmp / f"meta_offset.{filenum:04d}", "wb") as om_fout,
    ):
        od = om = 0
        for linenum, line in enumerate(
            _iter_lines(path, start_line, end_line), start_line
        ):
            if _is_blank(line):
                continue
            data, meta = _parse_record(line, spec, rel_path, linenum)
            ds_fout.write(data)
            od_fout.write(od.to_bytes(8, "little"))
            od += len(data)
            mt_fout.write(meta)
            om_fout.write(om.to_bytes(8, "little"))
            om += len(meta)


def _prepare_many(
    files: list[tuple[str, int, int]],
    common_dir: str,
    save_dir: str,
    temp_dir: str,
    spec: RecordSpec,
    cpus: int,
) -> None:
    """Parallel map-reduce prepare path for large numbers of source files."""
    save = Path(save_dir)
    tmp = Path(temp_dir) / "files"
    t0 = time.time()

    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    with mp.get_context("fork").Pool(cpus) as pool:
        pool.starmap(
            _map_worker,
            [
                (
                    i,
                    path,
                    start,
                    end,
                    str(tmp),
                    spec,
                    os.path.relpath(path, common_dir),
                )
                for i, (path, start, end) in enumerate(files)
            ],
        )

    data_sizes = [
        os.path.getsize(tmp / f"text_data.{i:04d}") for i in range(len(files))
    ]
    meta_sizes = [
        os.path.getsize(tmp / f"text_meta.{i:04d}") for i in range(len(files))
    ]

    # Sequential reduce: concatenate temp files in order — avoids concurrent random
    # writes to a single huge pre-allocated file (which causes filesystem contention).
    for mode, sizes in (("data", data_sizes), ("meta", meta_sizes)):
        total = sum(sizes)
        pad = 7 - total % 8
        with open(save / f"text_{mode}.sdsl", "wb") as fout:
            fout.write(int((total + 1) * 8).to_bytes(8, "little"))
            fout.writelines(
                (tmp / f"text_{mode}.{i:04d}").read_bytes() for i in range(len(files))
            )
            fout.write(b"\x00" * (1 + pad))

    running_data = running_meta = 0
    with (
        open(save / "data_offset", "wb") as od_fout,
        open(save / "meta_offset", "wb") as om_fout,
    ):
        for i in range(len(files)):
            for fout, mode, running in (
                (od_fout, "data", running_data),
                (om_fout, "meta", running_meta),
            ):
                raw = (tmp / f"{mode}_offset.{i:04d}").read_bytes()
                offsets = np.frombuffer(raw, dtype=np.uint8).view(np.uint64).copy()
                offsets += running
                fout.write(offsets.view(np.uint8).tobytes())
            running_data += data_sizes[i]
            running_meta += meta_sizes[i]

    shutil.rmtree(tmp)
    log.info("  many-files prepare done in %.1f s", time.time() - t0)


def _steps_done(save_dir: str) -> list[str]:
    """Steps that finished in save_dir (steps.json), in order."""
    path = Path(save_dir) / _STEPS_FILE
    return json.loads(path.read_text()) if path.exists() else []


def _mark_done(save_dir: str, step: str) -> None:
    path = Path(save_dir) / _STEPS_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps([*_steps_done(save_dir), step]))
    os.replace(tmp, path)


def prepare(
    files: list[tuple[str, int, int]],
    common_dir: str,
    save_dir: str,
    temp_dir: str,
    spec: RecordSpec,
    batch_size: int,
    cpus: int,
) -> None:
    """Write text_{data,meta}.sdsl and {data,meta}_offset to save_dir."""
    if "prepare" in _steps_done(save_dir):
        log.info("Step 1 (prepare): skipped -- already done.")
        return

    strategy = "few-files" if len(files) <= _FEW_FILES_LIMIT else "many-files"
    log.info("Step 1 (prepare): %d slice(s), strategy=%s", len(files), strategy)

    if strategy == "few-files":
        _prepare_few(files, common_dir, save_dir, spec, batch_size, cpus)
    else:
        _prepare_many(files, common_dir, save_dir, temp_dir, spec, cpus)

    _mark_done(save_dir, "prepare")
    log.info("Step 1 (prepare): done.")


# ---------------------------------------------------------------------------
# Step 2: suffix array + BWT (Rust)
# ---------------------------------------------------------------------------


def _run(cmd: list[str], step: str) -> str:
    """Run a subprocess, raise RuntimeError with stderr on failure, return stdout."""
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"{step} failed (exit {result.returncode}):\n{result.stderr.strip()}"
        )
    return result.stdout


def sa_repair_binary() -> str | None:
    """Path of the suffix-array repair tool (step 2.4), or None if disabled.

    Override with $INFINIGRAM_SA_REPAIR=/path; set it to "off" to skip the
    repair (only for reproducing old, unrepaired builds in tests).
    """
    value = os.environ.get("INFINIGRAM_SA_REPAIR")
    if value == "off":
        return None
    return value or str(_INDEXING_DIR / "cpp" / "sa_repair")


def repair_sa(save_dir: str, cpus: int, mode: str) -> dict | None:
    """Step 2.4: sort suffixes that share >= _SA_MIN_CHUNK bytes (audit I7).

    `rust_indexing` orders suffixes by their first _SA_MIN_CHUNK bytes only,
    so rows that agree further are in arbitrary order and the FM-index returns
    wrong text there. `sa_repair` re-sorts each such run of rows by full
    comparison and rewrites its SA entries and BWT bytes in place. Running it
    on an already-correct suffix array changes nothing. Returns its stats.
    """
    binary = sa_repair_binary()
    if binary is None:
        log.warning("  2.4 sa_repair: SKIPPED ($INFINIGRAM_SA_REPAIR=off); "
                    "locate/extract in repeated text will be wrong.")
        return None
    if not os.path.exists(binary):
        raise RuntimeError(
            f"sa_repair binary not found: {binary}. Rebuild the container or set "
            "$INFINIGRAM_SA_REPAIR (see README)."
        )
    save = Path(save_dir)
    # All cores this process may use, not just --cpus: the repair is
    # CPU-bound and has no memory cost per thread (8 min with 192 threads
    # vs 15 min with 64 on a 38 GB shard, profiling job 30159798).
    threads = max(cpus, len(os.sched_getaffinity(0)))
    log.info("  2.4 sa_repair (%d threads) ...", threads)
    t = time.time()
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    result = subprocess.run(
        [
            binary,
            str(save / f"text_{mode}.sdsl"),
            str(save / f"sa_{mode}.sdsl"),
            str(save / f"bwt_{mode}.sdsl"),
            str(_SA_MIN_CHUNK),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"sa_repair failed (exit {result.returncode}):\n{result.stderr.strip()}"
        )
    stats = json.loads(result.stdout.strip().splitlines()[-1])
    log.info(
        "  2.4 sa_repair: done in %.1f s: %d group(s) of rows sharing >= %d bytes "
        "(%d rows, largest %d); %d group(s) reordered, %d row(s) moved.",
        time.time() - t,
        stats["groups"],
        _SA_MIN_CHUNK,
        stats["rows_in_groups"],
        stats["max_group_rows"],
        stats["groups_reordered"],
        stats["rows_moved"],
    )
    return stats


def build_sa_bwt(
    save_dir: str, temp_dir: str, mem_gib: int, cpus: int, mode: str
) -> dict | None:
    """Build the suffix array and BWT for corpus mode ('data' or 'meta').

    Steps 2.1-2.3 (rust_indexing) are skipped if they finished before; step 2.4
    (repair) always runs, as it is idempotent. Returns repair stats.
    """
    if f"sa_bwt_{mode}" in _steps_done(save_dir):
        log.info("Step 2 (build_sa_bwt / %s): 2.1-2.3 skipped -- already done.", mode)
    else:
        for name in (f"sa_{mode}.sdsl", f"bwt_{mode}.sdsl"):
            (Path(save_dir) / name).unlink(missing_ok=True)
        _sa_bwt_rust(save_dir, temp_dir, mem_gib, cpus, mode)
        _mark_done(save_dir, f"sa_bwt_{mode}")
    t0 = time.time()
    stats = repair_sa(save_dir, cpus, mode)
    log.info("Step 2 (build_sa_bwt / %s): repair done in %.1f s", mode, time.time() - t0)
    return stats


def _sa_bwt_rust(
    save_dir: str, temp_dir: str, mem_gib: int, cpus: int, mode: str
) -> None:
    """Steps 2.1-2.3: suffix array + BWT with rust_indexing (make-part, merge, concat)."""
    save = Path(save_dir)
    ds_path = save / f"text_{mode}.sdsl"
    sa_path = save / f"sa_{mode}.sdsl"
    bwt_path = save / f"bwt_{mode}.sdsl"

    rust = str(_INDEXING_DIR / "rust_indexing")
    t0 = time.time()
    log.info("Step 2 (build_sa_bwt / %s): starting ...", mode)

    with open(ds_path, "rb") as fh:
        ds_size = int.from_bytes(fh.read(_SDSL_HEADER), "little") // 8

    ratio = int(np.ceil(np.log2(ds_size) / 8))

    mem_bytes = mem_gib * 1024**3
    num_batches = 1
    while num_batches * (mem_bytes // 12) < ds_size:
        num_batches *= 2
    total_jobs = max(1, min(num_batches * cpus, ds_size // _SA_MIN_CHUNK))
    chunk = ds_size // total_jobs
    log.info(
        "  corpus=%d B, ratio=%d, %d batch(es) x %d job(s)",
        ds_size,
        ratio,
        num_batches,
        cpus,
    )

    parts_dir = Path(temp_dir) / "parts"
    shutil.rmtree(parts_dir, ignore_errors=True)
    parts_dir.mkdir()

    log.info("  2.1 make-part ...")
    t_step = time.time()
    for batch_start in range(0, total_jobs, cpus):
        procs = []
        for i in range(batch_start, min(batch_start + cpus, total_jobs)):
            s = _SDSL_HEADER + i * chunk
            # The last job takes the remainder of the division too: it can exceed
            # the _SA_MIN_CHUNK overlap when there are more than 1,000 jobs.
            e = _SDSL_HEADER + (
                ds_size
                if i == total_jobs - 1
                else min((i + 1) * chunk + _SA_MIN_CHUNK, ds_size)
            )
            procs.append(
                subprocess.Popen(
                    [
                        rust,
                        "make-part",
                        "--data-file",
                        str(ds_path),
                        "--parts-dir",
                        str(parts_dir),
                        "--start-byte",
                        str(s),
                        "--end-byte",
                        str(e),
                        "--ratio",
                        str(ratio),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            )
        for proc in procs:
            _, stderr = proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"rust_indexing make-part failed:\n{stderr.decode()}"
                )
    log.info("  2.1 make-part: done in %.1f s", time.time() - t_step)

    merged_dir = Path(temp_dir) / "merged"
    bwt_dir = Path(temp_dir) / "bwt"
    shutil.rmtree(merged_dir, ignore_errors=True)
    merged_dir.mkdir()
    shutil.rmtree(bwt_dir, ignore_errors=True)
    bwt_dir.mkdir()

    # Every merge thread opens every part, so a large shard on many cores can pass
    # the open-file limit (192 threads x 768 parts > 131,072). Then use fewer
    # threads: the result is the same.
    n_parts = len(list(parts_dir.iterdir()))
    max_files = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    merge_threads = max(1, min(cpus, (max_files - n_parts - 256) // (n_parts + 2)))
    # It splits the first part at one point per thread, rounded up: with more than
    # sqrt(length) threads the last point can be past the end, and merge crashes.
    # Below 10 bytes per thread it starts fewer threads than concat expects.
    first = ds_size if total_jobs == 1 else min(chunk + _SA_MIN_CHUNK, ds_size)
    merge_threads = max(1, min(merge_threads, math.isqrt(first), (first - 1024) // 10))
    if merge_threads < cpus:
        log.info(
            "  2.2 merge: %d threads instead of %d, for %d parts of %d bytes and at most %d open files",
            merge_threads,
            cpus,
            n_parts,
            first,
            max_files,
        )

    log.info("  2.2 merge ...")
    t_step = time.time()
    merge_out = _run(
        [
            rust,
            "merge",
            "--data-file",
            str(ds_path),
            "--parts-dir",
            str(parts_dir),
            "--merged-dir",
            str(merged_dir),
            "--bwt-dir",
            str(bwt_dir),
            "--num-threads",
            str(merge_threads),
            "--hacksize",
            str(_SA_MIN_CHUNK),
            "--ratio",
            str(ratio),
        ],
        "rust_indexing merge",
    )
    # Suffixes sharing more than `hacksize` bytes are ordered arbitrarily
    # (audit I7); step 2.4 fixes that. rust_indexing prints its message once
    # per merge thread, so this counts threads, not misordered suffixes.
    long_matches = merge_out.count("There is a match longer than")
    if long_matches:
        log.info(
            "  2.2 merge: %d of %d thread(s) saw suffixes sharing more than %d "
            "bytes; step 2.4 re-sorts them.",
            long_matches,
            merge_threads,
            _SA_MIN_CHUNK,
        )
    # One SA entry and one BWT byte per text byte; anything else means lost
    # positions or a cut-off write (rust_indexing ignores errors on its last flush).
    for out_dir, want in ((merged_dir, ds_size * ratio), (bwt_dir, ds_size)):
        have = sum(f.stat().st_size for f in out_dir.iterdir())
        if have != want:
            raise RuntimeError(f"merge wrote {have} bytes to {out_dir}, expected {want}")
    shutil.rmtree(parts_dir)
    log.info("  2.2 merge: done in %.1f s", time.time() - t_step)

    log.info("  2.3 concat ...")
    t_step = time.time()
    _run(
        [
            rust,
            "concat",
            "--data-file",
            str(ds_path),
            "--merged-dir",
            str(merged_dir),
            "--merged-file",
            str(sa_path),
            "--bwt-dir",
            str(bwt_dir),
            "--bwt-file",
            str(bwt_path),
            "--num-threads",
            str(merge_threads),
            "--ratio",
            str(ratio),
        ],
        "rust_indexing concat",
    )
    shutil.rmtree(merged_dir)
    shutil.rmtree(bwt_dir)
    log.info("  2.3 concat: done in %.1f s", time.time() - t_step)

    log.info("Step 2 (build_sa_bwt / %s): 2.1-2.3 done in %.1f s", mode, time.time() - t0)


# ---------------------------------------------------------------------------
# Step 3: FM-index (C++ / SDSL)
# ---------------------------------------------------------------------------


def cpp_indexing_binary() -> str:
    """Path of the FM-index builder; override with $INFINIGRAM_CPP_INDEXING.

    The container ships cpp/cpp_indexing (OpenMP) and cpp/cpp_indexing_seq
    (sequential reference build, for A/B checks).
    """
    return os.environ.get("INFINIGRAM_CPP_INDEXING") or str(
        _INDEXING_DIR / "cpp" / "cpp_indexing"
    )


def fm_sampling() -> dict[str, int]:
    """SA / ISA sampling densities the FM-index builder was compiled with."""
    out = _run([cpp_indexing_binary(), "--sampling"], "cpp_indexing --sampling")
    return json.loads(out.strip().splitlines()[-1])


def build_fm_index(save_dir: str, cpus: int) -> None:
    """Compress the suffix array and BWT into FM-index files via the C++ binary."""

    binary = cpp_indexing_binary()
    log.info("Step 3 (build_fm_index): starting %s with %d thread(s) ...", binary, cpus)
    t0 = time.time()
    env = {**os.environ, "OMP_NUM_THREADS": str(cpus)}
    result = subprocess.run(
        [binary, save_dir], check=False, capture_output=True, text=True, env=env
    )
    if result.stdout:
        log.info(result.stdout.strip())
    if result.returncode != 0:
        raise RuntimeError(f"cpp_indexing failed:\n{result.stderr.strip()}")
    log.info("Step 3 (build_fm_index): done in %.1f s", time.time() - t0)


# ---------------------------------------------------------------------------
# Input discovery and shard planning
# ---------------------------------------------------------------------------


def collect_input_files(data_dirs: list[str]) -> list[tuple[str, int]]:
    """Return a sorted (path, size_bytes) list for all supported files in data_dirs."""
    results: list[tuple[str, int]] = []
    for entry in data_dirs:
        entry = entry.rstrip("/")
        matches = sorted(_glob.glob(entry, recursive=True))
        if not matches:
            matches = [entry]
        for path in matches:
            if os.path.isfile(path):
                if path.endswith(_SUPPORTED_EXTENSIONS):
                    results.append((path, os.path.getsize(path)))
                else:
                    log.warning("Skipping unsupported file type: %s", path)
            elif os.path.isdir(path):
                for root, _, fnames in os.walk(path):
                    for fname in sorted(fnames):
                        if not fname.endswith(_SUPPORTED_EXTENSIONS):
                            log.warning("NOT indexed (unsupported type): %s", os.path.join(root, fname))
                        else:
                            fpath = os.path.join(root, fname)
                            results.append((fpath, os.path.getsize(fpath)))
            else:
                raise FileNotFoundError(f"--data_dir entry not found: {path!r}")
    results.sort(key=lambda x: x[0])
    return results


def _pack(
    files: list[tuple[str, int]], num_shards: int
) -> tuple[float, list[int], list[list[tuple[int, int]]]]:
    """Group file pieces into shards of roughly equal size, from file sizes only.

    A file larger than half the per-shard target is cut into pieces of at most
    target / 2 (equal line counts). Pieces are packed greedily in file order and
    a shard closes once it reaches the target, so shards land between 1.0x and
    1.5x the target. (Pieces as large as the target made shards of up to 2x.)
    Returns (target_bytes, pieces_per_file, shards as [(file_ix, piece_ix)]).
    """
    total = sum(s for _, s in files)
    target = total / num_shards
    max_piece = target / _PIECES_PER_TARGET
    pieces = [
        math.ceil(size / max_piece) if size > max_piece else 1 for _, size in files
    ]
    shards: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    current_size = 0.0
    for fi, ((_, size), n) in enumerate(zip(files, pieces)):
        for pi in range(n):
            current.append((fi, pi))
            current_size += size / n
            if current_size >= target and len(shards) < num_shards - 1:
                shards.append(current)
                current, current_size = [], 0.0
    if current:
        shards.append(current)
    return target, pieces, shards


def count_shards(files: list[tuple[str, int]], num_shards: int) -> int:
    """Number of shards the plan will contain. Uses file sizes only (no I/O)."""
    return len(_pack(files, num_shards)[2]) if files else 0


def make_plan(
    files: list[tuple[str, int]],
    num_shards: int,
    common_dir: str,
    workers: int,
    line_counts: dict[str, int] | None = None,
) -> dict:
    """Build the shard plan, counting lines (in parallel) only for files that are split.

    line_counts: lines per path if they are known already; nothing is read then.
    """
    target, pieces, packed = _pack(files, num_shards)
    line_counts = dict(line_counts or {})
    to_count = [
        files[i][0] for i, n in enumerate(pieces) if n > 1 and files[i][0] not in line_counts
    ]
    if to_count:
        n_workers = max(1, min(workers, len(to_count)))
        log.info(
            "Counting lines in %d file(s) that will be split (%d worker(s)) ...",
            len(to_count),
            n_workers,
        )
        t0 = time.time()
        with mp.get_context("fork").Pool(n_workers) as pool:
            for path, n in zip(to_count, pool.map(_count_lines, to_count, chunksize=1)):
                line_counts[path] = n
        log.info("Line counting done in %.1f s.", time.time() - t0)

    shards: list[list[list]] = []
    for group in packed:
        slices = []
        for fi, pi in group:
            path, _ = files[fi]
            n = pieces[fi]
            if n == 1:
                slices.append([path, 0, -1])
            else:
                lines = line_counts[path]
                per = math.ceil(lines / n)
                slices.append([path, min(pi * per, lines), min((pi + 1) * per, lines)])
        shards.append(slices)

    return {
        "version": _PLAN_VERSION,
        "num_shards_requested": num_shards,
        "target_bytes": target,
        "common_dir": common_dir,
        "files": [
            {"path": p, "size": s, "pieces": n, "lines": line_counts.get(p)}
            for (p, s), n in zip(files, pieces)
        ],
        "shards": shards,
    }


def load_or_make_plan(
    plan_path: Path,
    files: list[tuple[str, int]],
    num_shards: int,
    common_dir: str,
    workers: int,
) -> dict:
    """Load the plan at plan_path if it matches the inputs, else build and save it."""
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        expected = [[p, s] for p, s in files]
        found = [[f["path"], f["size"]] for f in plan.get("files", [])]
        if (
            plan.get("version") != _PLAN_VERSION
            or plan.get("num_shards_requested") != num_shards
            or found != expected
        ):
            raise RuntimeError(
                f"Shard plan {plan_path} was made for other input files or another "
                "--num_shards. Delete it (and any partial shards) to re-plan."
            )
        log.info("Loaded shard plan %s (%d shard(s)).", plan_path, len(plan["shards"]))
        return plan

    plan = make_plan(files, num_shards, common_dir, workers)
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = plan_path.with_name(f"{plan_path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(plan, indent=1))
    os.replace(tmp, plan_path)  # atomic: concurrent readers never see half a plan
    log.info("Wrote shard plan %s (%d shard(s)).", plan_path, len(plan["shards"]))
    return plan


# ---------------------------------------------------------------------------
# Per-shard driver
# ---------------------------------------------------------------------------


def _take_samples(save_dir: str, n: int = 200) -> list[dict]:
    """Random documents (a passage and the metadata line) from the step-1 files."""
    save = Path(save_dir)
    off = {m: np.memmap(save / f"{m}_offset", dtype="<u8", mode="r") for m in ("data", "meta")}
    docs = len(off["data"])
    rng = random.Random(0)
    out = []
    with open(save / "text_data.sdsl", "rb") as data, open(save / "text_meta.sdsl", "rb") as meta:
        end = {
            m: int.from_bytes(f.read(_SDSL_HEADER), "little") // 8 - 1
            for m, f in (("data", data), ("meta", meta))
        }

        def span(mode: str, i: int) -> tuple[int, int]:
            return int(off[mode][i]), int(off[mode][i + 1]) if i + 1 < docs else end[mode]

        for i in [docs - 1, *rng.sample(range(docs), min(n, docs))]:
            a, b = span("data", i)
            a += 1  # document separator
            if b - a < 1:
                continue
            start = max(a, rng.randrange(a, b) - 500)
            data.seek(_SDSL_HEADER + start)
            passage = data.read(min(b, start + 1500) - start)
            while passage and passage[0] & 0xC0 == 0x80:  # start on a whole character
                passage, start = passage[1:], start + 1
            a, b = span("meta", i)
            meta.seek(_SDSL_HEADER + a)
            out.append({
                "doc": i,
                "text": passage.decode("utf-8", "ignore"),
                "meta": meta.read(b - a).decode().rstrip("\n"),
            })
    return out


def self_check(save_dir: str, samples: list[dict]) -> dict | None:
    """Search the finished shard for sampled passages; raise if any answer is wrong.

    Every passage must be found, and one of its occurrences must be in the
    document it came from, with that document's metadata. Passages with many
    copies are checked on their first 200 occurrences only.
    """
    try:
        from engine.src.engine import InfiniGramMiniEngine
    except ImportError:
        log.warning("Self-check skipped: query engine not available here.")
        return None
    engine = InfiniGramMiniEngine([save_dir], load_to_ram=False, get_metadata=True)
    traced = 0
    for s in samples:
        size = len(s["text"].encode())
        lo, hi = engine.find(s["text"])["segment_by_shard"][0]
        if lo >= hi:
            raise RuntimeError(f"Self-check: passage of document {s['doc']} not found")
        for rank in range(lo, min(hi, lo + 200)):
            d = engine.get_doc_by_rank(0, rank, size, 0)
            if d["text"] != s["text"]:
                raise RuntimeError(f"Self-check: wrong text at rank {rank}")
            if d["doc_ix"] == s["doc"]:
                if d["metadata"] != s["meta"]:
                    raise RuntimeError(f"Self-check: wrong metadata for document {s['doc']}")
                traced += 1
                break
        else:
            if hi - lo <= 200:
                raise RuntimeError(f"Self-check: document {s['doc']} not among its matches")
    log.info("Self-check: %d passages found, %d traced to their document.", len(samples), traced)
    return {"passages": len(samples), "traced": traced}


def write_manifest(
    save_dir: str,
    shard_id: int,
    shard_files: list,
    spec: RecordSpec,
    timings: dict[str, float],
    cpus: int,
    sa_repair: dict | None = None,
    self_check: dict | None = None,
) -> None:
    """Record what went into a shard and how it was built (manifest.json)."""
    save = Path(save_dir)
    manifest = {
        "shard_id": shard_id,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "slices": shard_files,
        "doc_count": os.path.getsize(save / "data_offset") // 8,
        "text_key": spec.text_key,
        "doc_sep": spec.doc_sep.hex(),
        "meta_keys": list(spec.meta_keys) if spec.meta_keys is not None else None,
        "drop_meta_keys": list(spec.drop_meta_keys),
        "cpp_indexing": cpp_indexing_binary(),
        "fm_sampling": fm_sampling(),
        "sa_repair": sa_repair,
        "self_check": self_check,
        "threads": cpus,
        "timings_s": {k: round(v, 1) for k, v in timings.items()},
        "files": {
            p.name: p.stat().st_size for p in sorted(save.iterdir()) if p.is_file()
        },
    }
    # Written last and atomically: a shard is complete when manifest.json exists.
    tmp = save / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, save / "manifest.json")


def index_shard(
    shard_id: int,
    shard_files: list,
    common_dir: str,
    save_dir: str,
    temp_dir: str,
    spec: RecordSpec,
    args: argparse.Namespace,
) -> None:
    """Run the full three-step indexing pipeline for a single shard."""
    # Step 3 deletes its inputs as it goes, so a shard stopped there starts over,
    # and so does one stopped in step 1. Without steps.json, anything besides the
    # files of step 1 may be a finished index (older or copied): never delete that.
    steps = _steps_done(save_dir)
    found = set(os.listdir(save_dir)) if os.path.isdir(save_dir) else set()
    if not steps and (other := found - _STEP1_FILES):
        raise RuntimeError(
            f"Shard {shard_id:02d}: {save_dir} has no manifest.json or {_STEPS_FILE}, but "
            f"contains {', '.join(sorted(other))}. It may be a finished index, so it is "
            "not overwritten. Move or delete it, or use another --save_dir."
        )
    if found and (not steps or "fm_index_started" in steps):
        log.warning("Shard %02d: unfinished build found, starting over.", shard_id)
        shutil.rmtree(save_dir)
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    t = time.time()
    prepare(
        [tuple(s) for s in shard_files],
        common_dir,
        save_dir,
        temp_dir,
        spec,
        args.batch_size,
        args.cpus,
    )
    timings["prepare"] = time.time() - t
    repair: dict[str, dict | None] = {}
    for mode in ("data", "meta"):
        t = time.time()
        repair[mode] = build_sa_bwt(save_dir, temp_dir, args.mem, args.cpus, mode=mode)
        timings[f"sa_bwt_{mode}"] = time.time() - t
        if repair[mode] is not None:
            timings[f"sa_repair_{mode}"] = repair[mode]["total_s"]
    samples = _take_samples(save_dir)
    _mark_done(save_dir, "fm_index_started")
    t = time.time()
    build_fm_index(save_dir, args.cpus)
    timings["fm_index"] = time.time() - t
    t = time.time()
    checked = self_check(save_dir, samples)
    timings["self_check"] = time.time() - t
    (Path(save_dir) / _STEPS_FILE).unlink()
    write_manifest(
        save_dir, shard_id, shard_files, spec, timings, args.cpus, sa_repair=repair,
        self_check=checked,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build FM-index shards from raw text files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data_dir",
        required=True,
        nargs="+",
        help="One or more source directories, files, or glob patterns "
        "(e.g. /data/dir1 /data/dir2 or '/data/**/*.parquet').",
    )
    parser.add_argument(
        "--save_dir",
        default=None,
        help="Root output directory; each shard is written to save_dir/NN/. "
        "Required unless --dry_run or --plan_only.",
    )
    parser.add_argument(
        "--temp_dir",
        default=None,
        help="Scratch space for intermediate files (defaults to save_dir).",
    )
    parser.add_argument(
        "--source_root",
        default=None,
        help="Directory that source paths in the metadata are relative to (default: "
        "the deepest common directory). Set it to the collection root, so that a "
        "result says hplt-3.0/release/nld_Latn/shard_0000.jsonl.zst and not only "
        "shard_0000.jsonl.zst.",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="Target number of index shards (sets the size per shard).",
    )
    parser.add_argument(
        "--shard_id",
        type=int,
        default=None,
        help="Process only this shard (0-indexed). Useful for SLURM array jobs.",
    )
    parser.add_argument(
        "--plan_file",
        default=None,
        help="Shard plan JSON (line ranges per shard). Loaded if it exists, "
        "otherwise created. Defaults to save_dir/shards.json. Array jobs should "
        "point at one shared path that a --plan_only job created first.",
    )
    parser.add_argument(
        "--plan_only",
        action="store_true",
        help="Create (or validate) the shard plan, print the shard count, and exit.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print the number of shards from file sizes only and exit. "
        "Uses the same packing as the real plan, so the count is exact.",
    )
    parser.add_argument(
        "--text_key",
        default="text",
        help="JSON field name containing the document text.",
    )
    meta = parser.add_mutually_exclusive_group()
    meta.add_argument(
        "--meta_keys",
        nargs="+",
        default=None,
        help="Keep only these metadata fields (default: keep all non-text fields). "
        "metadata.url keeps the field url inside metadata, as url.",
    )
    meta.add_argument(
        "--drop_meta_keys",
        nargs="+",
        default=[],
        help="Drop these metadata fields (e.g. xml seg_langs for HPLT3).",
    )
    parser.add_argument(
        "--doc_sep",
        default="ff",
        help="Document separator byte as a two-character hex string (e.g. 'ff').",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=65_536,
        help="Records per batch in the few-files prepare path.",
    )
    parser.add_argument(
        "--cpus", type=int, default=mp.cpu_count(), help="Number of CPU cores to use."
    )
    parser.add_argument(
        "--mem",
        type=int,
        default=None,
        help="Available memory in GiB (required when building shards).",
    )
    parser.add_argument(
        "--ulimit",
        type=int,
        default=1_048_576,
        help="Target open-file-descriptor limit (capped at the system hard limit).",
    )
    args = parser.parse_args()

    all_files = collect_input_files(args.data_dir)
    if not all_files:
        raise FileNotFoundError(
            f"No supported files found for --data_dir {args.data_dir!r}"
        )

    if args.dry_run:
        print(count_shards(all_files, args.num_shards))
        return

    building = not args.plan_only
    if args.save_dir is None and (building or args.plan_file is None):
        parser.error("--save_dir is required (or --plan_file with --plan_only)")
    if building and args.mem is None:
        parser.error("--mem is required unless --dry_run or --plan_only is set")
    if sys.byteorder != "little":
        raise RuntimeError("Only little-endian systems are supported.")
    if args.batch_size <= 0:
        raise ValueError(f"--batch_size must be positive, got {args.batch_size}")
    if args.cpus <= 0:
        raise ValueError(f"--cpus must be positive, got {args.cpus}")
    try:
        doc_sep = bytes.fromhex(args.doc_sep)
    except ValueError:
        raise ValueError(
            f"--doc_sep must be a two-character hex string (e.g. 'ff'), got {args.doc_sep!r}"
        )

    if args.save_dir is not None:
        args.save_dir = args.save_dir.rstrip("/")
        args.temp_dir = (args.temp_dir or args.save_dir).rstrip("/")
    plan_path = Path(args.plan_file or os.path.join(args.save_dir, "shards.json"))

    log.info(
        "Found %d source file(s), total %.2f GiB.",
        len(all_files),
        sum(s for _, s in all_files) / 1024**3,
    )
    common_dir = os.path.commonpath([p for p, _ in all_files])
    if os.path.isfile(common_dir):
        common_dir = os.path.dirname(common_dir)
    if args.source_root:
        root = os.path.abspath(args.source_root)
        if os.path.commonpath([root, os.path.abspath(common_dir)]) != root:
            parser.error(f"--source_root {root} does not contain the input ({common_dir})")
        common_dir = root
    log.info("Common source root: %s", common_dir)

    plan = load_or_make_plan(
        plan_path, all_files, args.num_shards, common_dir, args.cpus
    )
    shards = plan["shards"]
    if args.plan_only:
        print(len(shards))
        return

    spec = RecordSpec(
        doc_sep=doc_sep,
        text_key=args.text_key,
        meta_keys=tuple(args.meta_keys) if args.meta_keys else None,
        drop_meta_keys=tuple(args.drop_meta_keys),
    )
    log.info("Metadata fields: keep=%s drop=%s", spec.meta_keys, spec.drop_meta_keys)

    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = min(args.ulimit, hard)
    resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    log.info("File descriptor limit: %d (hard: %d).", target, hard)

    shard_ids = [args.shard_id] if args.shard_id is not None else range(len(shards))
    for sid in shard_ids:
        if sid >= len(shards):
            log.info(
                "Shard %02d: no files assigned (only %d shard(s) total), skipping.",
                sid,
                len(shards),
            )
            continue
        shard_save = os.path.join(args.save_dir, f"{sid:02d}")
        shard_temp = os.path.join(args.temp_dir, f"tmp_{sid:02d}")
        if (Path(shard_save) / "manifest.json").exists():
            log.info("Shard %02d: already complete, skipping.", sid)
            continue

        log.info("Shard %02d: %d slice(s) -> %s", sid, len(shards[sid]), shard_save)
        index_shard(
            sid, shards[sid], common_dir, shard_save, shard_temp, spec, args
        )
        shutil.rmtree(shard_temp, ignore_errors=True)


if __name__ == "__main__":
    main()
