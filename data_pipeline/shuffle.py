import glob
import os
import resource
import signal
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

# ── Configuration ─────────────────────────────────────────────────────────────
INPUT_GLOB     = "train_sharded/*.parquet"
OUTPUT_FEN     = "buckets/by_fen"
OUTPUT_NEW_FEN = "buckets/by_new_fen"
N_BUCKETS      = 512
pa.set_cpu_count(16)
# Accumulate this many rows per bucket before flushing a row-group.
# Larger = fewer, bigger row-groups (better for downstream readers).
# 256K rows × ~50 bytes/row ≈ 12 MB per bucket buffer → ~6 GB total RAM budget.
# Lower this if you have less than 32 GB free.
BUFFER_ROWS    = 512_000

COMPRESSION    = "zstd"

SINGLE_PASS    = True
# ─────────────────────────────────────────────────────────────────────────────


def ensure_fd_limit(n_needed: int) -> None:
    """Try to raise the open-file-descriptor limit to cover all writers."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = n_needed + 128  # writers + stdin/out/err + misc
    if soft < target:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (min(target, hard), hard))
            print(f"Raised FD limit: {soft} → {min(target, hard)}")
        except ValueError:
            print(
                f"\nWARNING: open-file limit ({soft}) is below what we need ({target}).\n"
                f"Run this before starting:  ulimit -n {target}\n"
                f"Or set SINGLE_PASS = False to halve the requirement.",
                file=sys.stderr,
            )


def hash_to_buckets(col: pd.Series, n: int) -> np.ndarray:
    """
    Vectorized bucket assignment.
    pandas.util.hash_pandas_object uses xxHash internally (C speed, no GIL).
    Consistent within a run; does NOT match DuckDB's hash() — fine for bucketing.
    """
    return (pd.util.hash_pandas_object(col, index=False) % n).to_numpy(dtype=np.uint32)


class BucketWriterSet:
    """
    N open ParquetWriters with a per-bucket row-group buffer.
    Small per-shard slices are accumulated until BUFFER_ROWS is reached,
    then flushed as a single large row-group — good for downstream read perf.
    """

    def __init__(self, output_dir: str, schema: pa.Schema, n: int, label: str):
        os.makedirs(output_dir, exist_ok=True)
        self.n       = n
        self.label   = label
        self.writers = [
            pq.ParquetWriter(
                f"{output_dir}/bucket_{i:04d}.parquet",
                schema=schema,
                compression=COMPRESSION,
                write_statistics=True,   # enables predicate pushdown downstream
            )
            for i in range(n)
        ]
        self._bufs:     list[list[pa.Table]] = [[] for _ in range(n)]
        self._buf_rows: list[int]            = [0]  * n

    # ── Public ────────────────────────────────────────────────────────────────

    def route(self, table: pa.Table, col_name: str) -> None:
        """Compute bucket for col_name in table, then route every row."""
        col     = table.column(col_name).to_pandas()
        buckets = hash_to_buckets(col, self.n)

        # Sort by bucket so we can slice contiguous runs → no per-row Python loop
        order   = np.argsort(buckets, kind="stable")
        s_tbl   = table.take(pa.array(order))
        s_bkts  = buckets[order]

        uniq, first_idx, counts = np.unique(
            s_bkts, return_index=True, return_counts=True
        )
        for b, start, cnt in zip(uniq.tolist(), first_idx.tolist(), counts.tolist()):
            self._append(b, s_tbl.slice(start, cnt))

    def close(self) -> None:
        for i in range(self.n):
            self._flush(i)
            self.writers[i].close()

    # ── Internal ──────────────────────────────────────────────────────────────

    def _append(self, bucket: int, chunk: pa.Table) -> None:
        self._bufs[bucket].append(pa.concat_tables([chunk]))
        self._buf_rows[bucket] += len(chunk)
        if self._buf_rows[bucket] >= BUFFER_ROWS:
            self._flush(bucket)

    def _flush(self, bucket: int) -> None:
        if not self._bufs[bucket]:
            return
        merged = pa.concat_tables(self._bufs[bucket])
        self.writers[bucket].write_table(merged)
        self._bufs[bucket]     = []
        self._buf_rows[bucket] = 0


def run(
    files:      list[str],
    fen_dir:    str,
    schema:     pa.Schema,
    new_fen_dir: str | None = None,
) -> None:
    fen_ws = BucketWriterSet(fen_dir,     schema, N_BUCKETS, "fen")
    nf_ws  = BucketWriterSet(new_fen_dir, schema, N_BUCKETS, "new_fen") \
             if new_fen_dir else None

    def _close_all():
        print("Flushing and closing writers …")
        fen_ws.close()
        if nf_ws:
            nf_ws.close()

    # Close writers cleanly on Ctrl-C so output files are not truncated
    def _sig(sig, frame):
        print("\nInterrupted.", file=sys.stderr)
        _close_all()
        sys.exit(1)

    signal.signal(signal.SIGINT,  _sig)
    signal.signal(signal.SIGTERM, _sig)

    for fpath in tqdm(files, desc="shards", unit="shard", smoothing=0.05):
        tbl = pq.read_table(fpath)       # read one shard (~100–500 MB)
        fen_ws.route(tbl, "fen")
        if nf_ws:
            nf_ws.route(tbl, "new_fen")  # same in-memory table, no extra I/O
        del tbl                          # release memory before next shard

    _close_all()


def main() -> None:
    files = sorted(glob.glob(INPUT_GLOB))
    if not files:
        sys.exit(f"ERROR: no parquet files found at {INPUT_GLOB!r}")
    print(f"Input shards : {len(files):,}")
    print(f"Buckets      : {N_BUCKETS}")
    print(f"Mode         : {'single-pass (both outputs)' if SINGLE_PASS else 'two-pass'}")

    schema = pq.read_schema(files[0])

    n_writers = N_BUCKETS * (2 if SINGLE_PASS else 1)
    ensure_fd_limit(n_writers)

    if SINGLE_PASS:
        print(f"\nSingle pass → {OUTPUT_FEN}  +  {OUTPUT_NEW_FEN}")
        run(files, OUTPUT_FEN, schema, new_fen_dir=OUTPUT_NEW_FEN)
    else:
        print(f"\nPass 1/2 → {OUTPUT_FEN}")
        run(files, OUTPUT_FEN, schema)
        print(f"\nPass 2/2 → {OUTPUT_NEW_FEN}")
        run(files, OUTPUT_NEW_FEN, schema)

    print(f"\nDone.")
    print(f"  {OUTPUT_FEN}/     — {N_BUCKETS} files")
    print(f"  {OUTPUT_NEW_FEN}/ — {N_BUCKETS} files")


if __name__ == "__main__":
    main()