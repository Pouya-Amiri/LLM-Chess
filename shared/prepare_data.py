#!/usr/bin/env python3
"""Build and audit a leak-free FEN -> shuffled top-k/value-buckets/best-move corpus."""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "buckets" / "lookup"
DATA_DIR = ROOT / "data" / "base_corpus"
TOKENIZER_DIR = DATA_DIR / "tokenizer"
MODEL_DIR = ROOT / "models" / "gemma-3-270m"
N_BUCKETS = 512
BATCH_ROWS = 50_000
VAL_PER_MILLE = 10
FORMAT_VERSION = "gemma3-fen-k-shuffled-buckets-best-v2"
MAX_SEQUENCE_LENGTH = 256
SPECIAL_TOKENS = (["<fen>", "<k>", "<moves>", "<best_move>"]
                  + [f"<ctrl{i}>" for i in range(64)])
MOVE_WITH_BUCKET = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?:<ctrl(?:[0-9]|[1-5][0-9]|6[0-3])>$")
UCI_MOVE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$" )


def atomic_npy(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as handle:
        np.save(handle, array)
    os.replace(temporary, path)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def normalize_fens(frame):
    fields = pl.col("fen").str.split(" ")
    board = fields.list.get(0)
    for digit in range(8, 0, -1):
        board = board.str.replace_all(str(digit), "." * digit)
    board = board.str.replace_all("/", "")
    raw_castling = fields.list.get(2)
    castling = pl.concat_str([
        pl.when(raw_castling.str.contains("K")).then(pl.lit("K")).otherwise(pl.lit("-")),
        pl.when(raw_castling.str.contains("Q")).then(pl.lit("Q")).otherwise(pl.lit("-")),
        pl.when(raw_castling.str.contains("k")).then(pl.lit("k")).otherwise(pl.lit("-")),
        pl.when(raw_castling.str.contains("q")).then(pl.lit("q")).otherwise(pl.lit("-")),
    ])
    ep = fields.list.get(3).replace("-", "--").str.pad_end(2, "-")
    normalized = pl.concat_str(
        [board, fields.list.get(1), castling, ep,
         fields.list.get(4).str.zfill(5), fields.list.get(5).str.zfill(5)],
        separator="|",
    )
    return frame.with_columns(normalized.alias("normalized_fen"))


def digest(fen):
    return hashlib.sha256(fen.encode("ascii")).digest()


def split_for(key):
    return "validation" if int.from_bytes(key[:8], "big") % 1000 < VAL_PER_MILLE else "train"


def shuffled_candidates(text, key):
    candidates = text.split(",")
    # A local hash-derived Fisher-Yates shuffle is stable across workers,
    # Python versions, retries, and checkpoint resumes.
    state = int.from_bytes(key[8:16], "big")
    for position in range(len(candidates) - 1, 0, -1):
        state = (6364136223846793005 * state + 1442695040888963407) & ((1 << 64) - 1)
        other = state % (position + 1)
        candidates[position], candidates[other] = candidates[other], candidates[position]
    return candidates


def prepare_tokenizer():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(TOKENIZER_DIR)
    atomic_json(DATA_DIR / "format.json", {
        "format_version": FORMAT_VERSION,
        "text": "<fen>\\n{normalized_fen}\\n<k>\\n{k}\\n<moves>\\n{shuffled_move:ctrl,...}\\n<best_move>\\n{best_move}<eos>",
        "loss_mask": "FEN and k are masked; loss starts at <moves>",
        "normalization": "64 expanded board chars|turn|KQkq-or-dashes|ep-or-dashes|halfmove-5|fullmove-5",
        "split": "sha256(normalized_fen) first_64_bits modulo 1000 < 10",
        "shuffle": "deterministic Fisher-Yates seeded by SHA-256 bytes 8..15",
        "source": str(INPUT_DIR),
    })
    print(f"Tokenizer saved to {TOKENIZER_DIR} ({len(tokenizer):,} tokens)", flush=True)


def source_preflight():
    """Read every Parquet footer and validate representative rows."""
    expected_schema = {"fen": pl.String, "k": pl.UInt8,
                       "best_k_moves": pl.String, "best_move": pl.String}
    files, total_rows = [], 0
    for bucket in range(N_BUCKETS):
        source = INPUT_DIR / f"bucket_{bucket:04d}.parquet"
        if not source.exists():
            raise FileNotFoundError(source)
        schema = pl.read_parquet_schema(source)
        actual = {name: schema[name] for name in expected_schema if name in schema}
        if actual != expected_schema or set(schema) != set(expected_schema):
            raise ValueError(f"bucket {bucket}: schema mismatch: {schema}")
        rows = pl.scan_parquet(source).select(pl.len()).collect().item()
        if rows <= 0:
            raise ValueError(f"bucket {bucket}: source file is empty")
        # Full row validation happens while tokenizing. This catches systemic
        # format problems cheaply before allocating 512 array tasks.
        sample = pl.read_parquet(source, columns=list(expected_schema), n_rows=16)
        sample = normalize_fens(sample)
        validate_frame(sample, bucket)
        for row, record in enumerate(sample.iter_rows(named=True)):
            validate_record(record["fen"], int(record["k"]), record["best_k_moves"],
                            record["best_move"], bucket, row)
        stat = source.stat()
        files.append({"bucket": bucket, "rows": rows, "size": stat.st_size,
                      "mtime_ns": stat.st_mtime_ns})
        total_rows += rows
    report = {"status": "PASS", "format_version": FORMAT_VERSION,
              "source_dir": str(INPUT_DIR), "buckets": N_BUCKETS,
              "total_rows": total_rows, "files": files,
              "scope": "all Parquet footers/schemas plus first 16 rows per bucket; all rows revalidated during tokenization"}
    atomic_json(DATA_DIR / "SOURCE_PREFLIGHT_OK.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "files"}, indent=2), flush=True)


def validate_frame(frame, bucket):
    required = {"fen", "k", "best_k_moves", "best_move", "normalized_fen"}
    if set(frame.columns) != required:
        raise ValueError(f"bucket {bucket}: unexpected columns {frame.columns}")
    if any(frame.null_count().row(0)):
        raise ValueError(f"bucket {bucket}: null values found")
    bad_fen = frame.filter(
        (pl.col("normalized_fen").str.len_chars() != 86)
        | (~pl.col("fen").str.contains(
            r"^(?:[prnbqkPRNBQK1-8]+/){7}[prnbqkPRNBQK1-8]+ [wb] (?:-|[KQkq]+) (?:-|[a-h][36]) [0-9]+ [1-9][0-9]*$"
        ))
    )
    if len(bad_fen):
        raise ValueError(f"bucket {bucket}: invalid FEN; sample={bad_fen.head(1).to_dicts()}")


def validate_record(fen, k, candidate_text, best_move, bucket, row):
    if not 1 <= k <= 5:
        raise ValueError(f"bucket {bucket} row {row}: k={k} is outside 1..5")
    candidates = candidate_text.split(",")
    if len(candidates) != k or len(set(candidates)) != k:
        raise ValueError(f"bucket {bucket} row {row}: k/candidate count or uniqueness mismatch")
    if not UCI_MOVE.fullmatch(best_move):
        raise ValueError(f"bucket {bucket} row {row}: invalid best_move={best_move!r}")
    if any(not MOVE_WITH_BUCKET.fullmatch(item) for item in candidates):
        raise ValueError(f"bucket {bucket} row {row}: malformed candidate list={candidate_text!r}")
    if candidates[0].split(":", 1)[0] != best_move:
        raise ValueError(f"bucket {bucket} row {row}: best_move is not the source's top move")
    return candidates


def tokenize_bucket(bucket):
    from transformers import AutoTokenizer
    source = INPUT_DIR / f"bucket_{bucket:04d}.parquet"
    if not source.exists():
        raise FileNotFoundError(source)
    if not (TOKENIZER_DIR / "tokenizer.json").exists():
        raise FileNotFoundError(f"missing {TOKENIZER_DIR}; run --prepare-tokenizer first")
    outputs = {}
    for split in ("train", "validation"):
        directory = DATA_DIR / f"{split}_tokens"
        outputs[split] = {part: directory / f"bucket_{bucket:04d}_{part}.npy"
                          for part in ("tokens", "offsets", "ctx_lens", "keys")}
    manifest_path = DATA_DIR / "manifests" / f"bucket_{bucket:04d}.json"
    all_outputs = [path for group in outputs.values() for path in group.values()]
    if manifest_path.exists() and all(path.exists() for path in all_outputs):
        print(f"bucket {bucket:04d}: complete, skipping", flush=True)
        return

    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    frame = normalize_fens(pl.read_parquet(source, columns=["fen", "k", "best_k_moves", "best_move"]))
    validate_frame(frame, bucket)
    split_rows = {"train": [], "validation": []}
    k_histogram = {str(value): 0 for value in range(1, 6)}
    ctrl_histogram = {str(value): 0 for value in range(64)}
    seen_keys = set()
    for row, record in enumerate(frame.iter_rows(named=True)):
        candidates = validate_record(record["fen"], int(record["k"]), record["best_k_moves"],
                                     record["best_move"], bucket, row)
        key = digest(record["normalized_fen"])
        if key in seen_keys:
            raise ValueError(f"bucket {bucket}: duplicate normalized FEN at row {row}")
        seen_keys.add(key)
        shuffled = shuffled_candidates(record["best_k_moves"], key)
        k_histogram[str(record["k"])] += 1
        for candidate in candidates:
            ctrl_histogram[candidate.rsplit("<ctrl", 1)[1][:-1]] += 1
        split_rows[split_for(key)].append((record["normalized_fen"], int(record["k"]),
                                           ",".join(shuffled), record["best_move"], key))

    split_stats = {}
    for split, examples in split_rows.items():
        flat, offsets, contexts, keys = [], [0], [], []
        min_length, max_length = None, 0
        for start in range(0, len(examples), BATCH_ROWS):
            batch = examples[start:start + BATCH_ROWS]
            prefixes = [f"<fen>\n{fen}\n<k>\n{k}\n" for fen, k, _, _, _ in batch]
            full = [f"{prefix}<moves>\n{moves}\n<best_move>\n{best}"
                    for prefix, (_, _, moves, best, _) in zip(prefixes, batch)]
            prefix_ids = tokenizer(prefixes, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
            for ids, prefix, (_, _, _, _, key) in zip(full_ids, prefix_ids, batch):
                ids = ids + [tokenizer.eos_token_id]
                if len(ids) > MAX_SEQUENCE_LENGTH:
                    raise ValueError(f"bucket {bucket}: sequence length {len(ids)} exceeds {MAX_SEQUENCE_LENGTH}")
                flat.extend(ids)
                offsets.append(len(flat))
                contexts.append(len(prefix))
                keys.append(key)
                min_length = len(ids) if min_length is None else min(min_length, len(ids))
                max_length = max(max_length, len(ids))
        arrays = {
            "tokens": np.asarray(flat, dtype=np.uint32),
            "offsets": np.asarray(offsets, dtype=np.uint64),
            "ctx_lens": np.asarray(contexts, dtype=np.uint16),
            "keys": np.asarray(keys, dtype="S32"),
        }
        for part, array in arrays.items():
            atomic_npy(outputs[split][part], array)
        split_stats[split] = {"rows": len(examples), "tokens": len(flat),
                              "min_sequence_tokens": min_length or 0,
                              "max_sequence_tokens": max_length}

    source_stat = source.stat()
    atomic_json(manifest_path, {
        "format_version": FORMAT_VERSION,
        "bucket": bucket,
        "source": str(source),
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "rows": len(frame),
        "splits": split_stats,
        "k_histogram": k_histogram,
        "ctrl_histogram": ctrl_histogram,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    })
    print(json.dumps({"bucket": bucket, "rows": len(frame), "splits": split_stats}), flush=True)


def build_indexes():
    manifests = []
    missing = []
    for bucket in range(N_BUCKETS):
        path = DATA_DIR / "manifests" / f"bucket_{bucket:04d}.json"
        if not path.exists():
            missing.append(bucket)
        else:
            manifest = json.loads(path.read_text())
            if manifest.get("format_version") != FORMAT_VERSION or manifest.get("bucket") != bucket:
                raise ValueError(f"invalid manifest {path}")
            manifests.append(manifest)
    if missing:
        raise RuntimeError(f"missing {len(missing)} bucket manifests; first: {missing[:10]}")
    for split in ("train", "validation"):
        directory = DATA_DIR / f"{split}_tokens"
        buckets, total_rows, total_tokens = [], 0, 0
        for manifest in manifests:
            bucket = manifest["bucket"]
            prefix = f"bucket_{bucket:04d}_"
            paths = {part: directory / f"{prefix}{part}.npy"
                     for part in ("tokens", "offsets", "ctx_lens", "keys")}
            if not all(path.exists() for path in paths.values()):
                raise FileNotFoundError(f"incomplete {split} artifacts for bucket {bucket}")
            count = manifest["splits"][split]["rows"]
            token_count = manifest["splits"][split]["tokens"]
            buckets.append({"bucket": bucket, "n_rows": count, "n_tokens": token_count,
                            "tokens_file": paths["tokens"].name,
                            "offsets_file": paths["offsets"].name,
                            "ctx_lens_file": paths["ctx_lens"].name,
                            "keys_file": paths["keys"].name,
                            "global_row_start": total_rows})
            total_rows += count
            total_tokens += token_count
        atomic_json(directory / "index.json", {"format_version": FORMAT_VERSION, "split": split,
                    "total_rows": total_rows, "total_tokens": total_tokens, "buckets": buckets})
        print(f"{split}: {total_rows:,} rows, {total_tokens:,} tokens", flush=True)


def index_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    format_path = DATA_DIR / "format.json"
    if not format_path.exists() or json.loads(format_path.read_text()).get("format_version") != FORMAT_VERSION:
        raise RuntimeError("missing or stale format.json; prepare the tokenizer again")
    totals = {}
    maximum = 0
    minimum = None
    artifact_stats = {}
    index_hashes = {}
    for split in ("train", "validation"):
        directory = DATA_DIR / f"{split}_tokens"
        index_path = directory / "index.json"
        index = json.loads(index_path.read_text())
        if index.get("format_version") != FORMAT_VERSION or index.get("split") != split:
            raise ValueError(f"invalid index metadata: {index_path}")
        index_hashes[split] = index_digest(index_path)
        rows, tokens = 0, 0
        for item in index["buckets"]:
            arrays = {name: np.load(directory / item[f"{name}_file"], mmap_mode="r")
                      for name in ("tokens", "offsets", "ctx_lens", "keys")}
            count = item["n_rows"]
            if arrays["tokens"].dtype != np.uint32 or arrays["offsets"].dtype != np.uint64 \
                    or arrays["ctx_lens"].dtype != np.uint16 or arrays["keys"].dtype != np.dtype("S32"):
                raise ValueError(f"wrong dtype in {split} bucket {item['bucket']}")
            if len(arrays["offsets"]) != count + 1 or len(arrays["ctx_lens"]) != count \
                    or len(arrays["keys"]) != count:
                raise ValueError(f"array length mismatch in {split} bucket {item['bucket']}")
            if int(arrays["offsets"][0]) != 0 or int(arrays["offsets"][-1]) != len(arrays["tokens"]):
                raise ValueError(f"bad offsets in {split} bucket {item['bucket']}")
            lengths = np.diff(arrays["offsets"])
            if count and (np.any(lengths <= 0) or np.any(lengths > MAX_SEQUENCE_LENGTH)
                          or np.any(arrays["ctx_lens"] == 0) or np.any(arrays["ctx_lens"] >= lengths)):
                raise ValueError(f"bad sequence/context lengths in {split} bucket {item['bucket']}")
            for key in arrays["keys"]:
                raw = key.tobytes()
                if split_for(raw) != split:
                    raise ValueError(f"LEAKAGE: key in {split} belongs in {split_for(raw)}")
            # Identical FENs necessarily belong to the same split, so checking
            # uniqueness within each source bucket/split is sufficient and
            # avoids retaining 512 open memory maps until the second split.
            duplicates = count - len(np.unique(arrays["keys"]))
            if duplicates:
                raise ValueError(
                    f"duplicate normalized FEN keys in {split} source bucket "
                    f"{item['bucket']}: {duplicates}"
                )
            rows += count
            tokens += len(arrays["tokens"])
            if count:
                minimum = int(lengths.min()) if minimum is None else min(minimum, int(lengths.min()))
                maximum = max(maximum, int(lengths.max()))
            for name in ("tokens", "offsets", "ctx_lens", "keys"):
                path = directory / item[f"{name}_file"]
                stat = path.stat()
                artifact_stats[str(path.relative_to(ROOT))] = [stat.st_size, stat.st_mtime_ns]
            # np.load(..., mmap_mode='r') owns an mmap/file descriptor. Close
            # deterministically rather than waiting for cyclic GC across 512
            # buckets and two splits.
            for array in arrays.values():
                mmap = getattr(array, "_mmap", None)
                if mmap is not None:
                    mmap.close()
        if rows != index["total_rows"] or tokens != index["total_tokens"]:
            raise ValueError(f"index totals mismatch for {split}")
        totals[split] = rows

    if not totals.get("train") or not totals.get("validation"):
        raise ValueError("empty train or validation split")
    report = {
        "audit_version": 2,
        "status": "PASS",
        "format_version": FORMAT_VERSION,
        "train_rows": totals["train"],
        "validation_rows": totals["validation"],
        "duplicate_keys_within_source_buckets": 0,
        "min_sequence_tokens": minimum,
        "max_sequence_tokens": maximum,
        "index_sha256": index_hashes,
        "artifact_stats": artifact_stats,
        "guarantee": "train/validation assignment is a pure SHA-256 function of complete normalized FEN",
    }
    atomic_json(DATA_DIR / "LEAKAGE_AUDIT_OK.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "artifact_stats"}, indent=2), flush=True)


def verify(samples=3):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    for split in ("train", "validation"):
        directory = DATA_DIR / f"{split}_tokens"
        index = json.loads((directory / "index.json").read_text())
        item = next(item for item in index["buckets"] if item["n_rows"])
        tokens = np.load(directory / item["tokens_file"], mmap_mode="r")
        offsets = np.load(directory / item["offsets_file"], mmap_mode="r")
        contexts = np.load(directory / item["ctx_lens_file"], mmap_mode="r")
        print(f"--- {split} ---")
        for row in range(min(samples, item["n_rows"])):
            ids = tokens[int(offsets[row]):int(offsets[row + 1])].tolist()
            print(tokenizer.decode(ids))
            print(f"tokens={len(ids)} context={int(contexts[row])}")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-tokenizer", action="store_true")
    group.add_argument("--source-preflight", action="store_true")
    group.add_argument("--bucket", type=int)
    group.add_argument("--build-index", action="store_true")
    group.add_argument("--audit", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.prepare_tokenizer:
        prepare_tokenizer()
    elif args.source_preflight:
        source_preflight()
    elif args.bucket is not None:
        if not 0 <= args.bucket < N_BUCKETS:
            raise ValueError("bucket must be 0..511")
        tokenize_bucket(args.bucket)
    elif args.build_index:
        build_indexes()
    elif args.audit:
        audit()
    else:
        verify()


if __name__ == "__main__":
    main()
