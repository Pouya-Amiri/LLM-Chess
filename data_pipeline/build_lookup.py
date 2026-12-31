#!/usr/bin/env python3
"""
build_lookup.py — Per-FEN lookup table.

Produces one row per unique FEN with columns:
    fen | k | best_k_moves | best_move

Designed to run as a SLURM array job:
    python build_lookup.py <bucket_index>

Or locally for all buckets:
    python build_lookup.py --all --workers 8
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import polars as pl

# ── Configuration ─────────────────────────────────────────────────────────────
BY_FEN      = "buckets/by_fen"
OUTPUT_DIR  = "buckets/lookup"
N_BUCKETS   = 512
TOP_K       = 5
N_PROB_BINS = 64          # <ctrl0> … <ctrl63>
COMPRESSION = "zstd"
# ─────────────────────────────────────────────────────────────────────────────


def build_lookup(fen_path: str) -> pl.DataFrame:
    """
    Read a by_fen bucket and produce one row per unique FEN:
        fen | k | best_k_moves | best_move
    """
    return (
        pl.scan_parquet(fen_path)
        .select("fen", "move_uci", "win_prob")

        # ── Quantize win_prob -> ctrl token ──────────────────────────────────
        .with_columns(
            pl.col("win_prob")
            .clip(0.0, 1.0)
            .mul(N_PROB_BINS)
            .cast(pl.Int32)
            .clip(0, N_PROB_BINS - 1)
            .alias("ctrl")
        )

        # ── Format each row as  move_uci:<ctrlN> ─────────────────────────────
        .with_columns(
            pl.concat_str(
                pl.col("move_uci"),
                pl.lit(":<ctrl"),
                pl.col("ctrl").cast(pl.String),
                pl.lit(">"),
            ).alias("fmt")
        )

        # ── Top-K per fen ─────────────────────────────────────────────────────
        .sort("win_prob", descending=True)
        .group_by("fen")
        .agg(
            pl.col("fmt").head(TOP_K).alias("moves"),
            pl.col("move_uci").first().alias("best_move"),
        )

        # ── k = actual number of moves (no padding) ──────────────────────────
        .with_columns(
            pl.col("moves").list.len().cast(pl.UInt8).alias("k"),
            pl.col("moves").list.join(",").alias("best_k_moves"),
        )

        .select("fen", "k", "best_k_moves", "best_move")
        .collect()
    )


def process_bucket(bucket: int) -> tuple[int, int, float]:
    out_path = f"{OUTPUT_DIR}/bucket_{bucket:04d}.parquet"
    if os.path.exists(out_path):
        meta = pl.scan_parquet(out_path).select(pl.len()).collect().item()
        return (bucket, meta, 0.0)

    t0 = time.perf_counter()
    fen_path = f"{BY_FEN}/bucket_{bucket:04d}.parquet"

    if not os.path.exists(fen_path):
        print(f"bucket {bucket:04d}  input not found, skipping")
        return (bucket, 0, 0.0)

    result = build_lookup(fen_path)
    result.write_parquet(out_path, compression=COMPRESSION)
    return (bucket, len(result), time.perf_counter() - t0)


# ── Entry points ──────────────────────────────────────────────────────────────

def run_single(bucket: int) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    bucket_idx, n_rows, elapsed = process_bucket(bucket)
    if elapsed == 0.0:
        print(f"bucket {bucket_idx:04d}  already done ({n_rows:,} rows)")
    else:
        print(f"bucket {bucket_idx:04d}  {n_rows:,} rows  {elapsed:.1f}s")


def run_all(workers: int) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Processing {N_BUCKETS} buckets with {workers} workers ...\n")
    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_bucket, b): b for b in range(N_BUCKETS)}
        for fut in as_completed(futs):
            b, n, t = fut.result()
            completed += 1
            tag = "skip" if t == 0.0 else f"{t:.1f}s"
            print(f"[{completed:4d}/{N_BUCKETS}] bucket {b:04d}  {n:>12,} rows  {tag}")


def main() -> None:
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("bucket", type=int, nargs="?",
                       help="Single bucket index (used by SLURM array task)")
    group.add_argument("--all", action="store_true",
                       help="Process all buckets locally")
    parser.add_argument("--workers", type=int, default=8,
                        help="Worker processes when --all is used (default: 8)")
    args = parser.parse_args()

    if args.all:
        run_all(args.workers)
    elif args.bucket is not None:
        run_single(args.bucket)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
