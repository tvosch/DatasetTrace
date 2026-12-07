"""
Standalone script to query an infini-gram-mini index via the Apptainer container.

This file serves as both the outer launcher (run on the host) and the inner runner
(executed by apptainer inside the container). The role is determined by an explicit
--inside-container flag passed by the outer script, not by import detection.

Usage:
    python query_index.py count   --sif <sif> --index-dir <dir> --query <text>
    python query_index.py search  --sif <sif> --index-dir <dir> --query <text> [--max-results N] [--max-ctx-len N]

Example:
    python query_index.py search \
        --sif /scratch-shared/$USER/infini_gram_mini.sif \
        --index-dir /path/to/index \
        --query "the quick brown fox" \
        --max-results 5
"""

import argparse
import json
import os
import subprocess
import sys


# ---------------------------------------------------------------------------
# Inner path: runs inside the container with the real engine
# ---------------------------------------------------------------------------
def run_inside_container(args: argparse.Namespace) -> None:
    from engine.src.engine import InfiniGramMiniEngine

    engine = InfiniGramMiniEngine(
        index_dirs=args.index_dir,
        load_to_ram=args.load_to_ram,
        get_metadata=args.get_metadata,
    )

    if args.command == "count":
        result = engine.count(args.query)
        print(json.dumps(result, indent=2))

    elif args.command == "search":
        results = engine.search(
            args.query,
            max_results=args.max_results,
            max_ctx_len=args.max_ctx_len,
        )
        print(json.dumps(results, indent=2))


# ---------------------------------------------------------------------------
# Outer path: runs on the host and re-invokes this same script inside apptainer
# ---------------------------------------------------------------------------
def run_outside_container(args: argparse.Namespace) -> None:
    if not os.path.isfile(args.sif):
        sys.exit(f"ERROR: SIF image not found: {args.sif}")
    if not os.path.isdir(args.index_dir):
        sys.exit(f"ERROR: Index directory not found: {args.index_dir}")

    script = os.path.abspath(__file__)
    index_dir = os.path.abspath(args.index_dir)
    container_script = "/tmp/_query_index.py"

    inner_args = [
        args.command,
        "--inside-container",
        "--index-dir",
        index_dir,
        "--query",
        args.query,
        "--max-results",
        str(args.max_results),
        "--max-ctx-len",
        str(args.max_ctx_len),
    ]
    if args.load_to_ram:
        inner_args.append("--load-to-ram")
    if args.get_metadata:
        inner_args.append("--get-metadata")

    cmd = [
        "apptainer",
        "exec",
        "--bind",
        f"{index_dir}:{index_dir}",
        "--bind",
        f"{script}:{container_script}",
        args.sif,
        "/usr/bin/python3.12",
        container_script,
        *inner_args,
    ]

    result = subprocess.run(cmd)
    sys.exit(result.returncode)


# ---------------------------------------------------------------------------
# Argument parser (shared by both paths)
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query an infini-gram-mini index via the Apptainer container.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=["count", "search"], help="Query type")
    parser.add_argument(
        "--inside-container", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--sif", default=None, help="Path to the .sif Apptainer image (host only)"
    )
    parser.add_argument(
        "--index-dir", required=True, help="Path to the index root directory"
    )
    parser.add_argument("--query", required=True, help="Query string")
    parser.add_argument(
        "--max-results",
        type=int,
        default=10,
        help="(search) Max documents to return [default: 10]",
    )
    parser.add_argument(
        "--max-ctx-len",
        type=int,
        default=200,
        help="(search) Context window in bytes [default: 200]",
    )
    parser.add_argument(
        "--load-to-ram",
        type=lambda x: x.lower() in ("1", "true", "yes"),
        default=False,
        metavar="BOOL",
        help="Load index into RAM [default: false]",
    )
    parser.add_argument(
        "--get-metadata",
        type=lambda x: x.lower() in ("1", "true", "yes"),
        default=False,
        metavar="BOOL",
        help="Load metadata index (requires meta.fm9 / meta_offset) [default: false]",
    )
    args = parser.parse_args()
    print(args)
    if not args.inside_container and args.sif is None:
        parser.error("--sif is required when running on the host")

    return args


def main() -> None:
    args = parse_args()
    if args.inside_container:
        run_inside_container(args)
    else:
        run_outside_container(args)


if __name__ == "__main__":
    main()
