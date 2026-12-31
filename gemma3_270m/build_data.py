#!/usr/bin/env python3
"""Build and audit the token stores of the four Gemma 3 270M experiments.

One pass over each lookup bucket writes all four stores, so every experiment
trains on exactly the same positions with the same SHA-256 train/validation split
as the base corpus (the audit checks the keys against the base corpus).
Normalization, split and candidate shuffle are imported from
shared/prepare_data.py, not re-implemented.

    e1_fen_move     <bos><fen>\\n{fen}\\n<best_move>\\n{uci}<eos>                         Gemma BPE
    e2_fen_k_moves  <bos><fen>\\n{fen}\\n<k>\\n{k}\\n<moves>\\n{shuffled uci:<ctrlN>,...}
                    \\n<best_move>\\n{uci}<eos>                                             Gemma BPE
    e3_fen_move_next_fen
                    <bos><fen>\\n{fen}\\n<best_move>\\n{uci}\\n<next_fen>\\n{fen after uci}<eos>  Gemma BPE
    e4_fen_move_chess_vocab
                    <bos> <fen> c1..c86 <best_move> MOVE <eos>                           custom vocabulary

("\\n" is a real newline.) Loss starts at <best_move> (e1, e3, e4) or <moves> (e2).
Per row the store also keeps the token span of the best move, so every experiment
reports the same best-move metric.

Checks per row, beyond those of shared/prepare_data.py: python-chess accepts the
position as valid; the best move and every candidate are legal; the scalar and
vectorised normalizations agree; the masked context and the text up to the move
are exact token prefixes; the move span decodes to the best move; the resulting
FEN (e3) is normalized like the input FEN.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import chess
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chess_vocab import BUCKETS, MARKERS, MOVES, ChessVocab  # noqa: E402


def _load(name, path):
    """Import a module by file path, without putting its directory on sys.path
    (the Gemma 3 directories also contain modules called train/chess_dataset)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


g3 = _load("corpus_prepare_data", ROOT / "shared" / "prepare_data.py")  # normalization, split, shuffle, row checks
normalize_fen = _load("g3_fen_format", ROOT / "shared" / "fen_format.py").normalize_fen  # scalar normalization

INPUT_DIR = ROOT / "buckets" / "lookup"
DATA_DIR = ROOT / "data" / "gemma3_270m"
TOKENIZER_DIR = DATA_DIR / "tokenizer"
MODEL_DIR = ROOT / "models" / "gemma-3-270m"
BASE_CORPUS = ROOT / "data" / "base_corpus"
N_BUCKETS = 512
BATCH_ROWS = 50_000
MAX_LEN = 255  # lengths are stored as uint8
EXPERIMENTS = ("e1_fen_move", "e2_fen_k_moves", "e3_fen_move_next_fen", "e4_fen_move_chess_vocab")
FORMAT_VERSION = "gemma3-270m-v1"
MOVE_SET = frozenset(MOVES)
CHECK_CORPUS = True  # audit: identical keys/order to the base corpus (selftest on slices turns it off)
PARTS = {"tokens": np.uint32, "offsets": np.uint64, "ctx_lens": np.uint16,
         "move_start": np.uint16, "move_end": np.uint16, "keys": "S32"}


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


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)


def prepare_tokenizer():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    if (tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.bos_token_id) != (0, 1, 2):
        raise RuntimeError("unexpected Gemma special-token ids")
    base = len(tokenizer)
    added = MARKERS + BUCKETS
    tokenizer.add_special_tokens({"additional_special_tokens": added})
    if tokenizer.convert_tokens_to_ids(added) != list(range(base, base + len(added))):
        raise RuntimeError("added tokens are not contiguous after the base vocabulary")
    probe = "<fen>\n....|w|KQkq|--|00000|00001\n<k>\n5\n<moves>\ne2e4:<ctrl34>\n<best_move>\ne2e4\n<next_fen>\n"
    pieces = tokenizer.convert_ids_to_tokens(tokenizer(probe, add_special_tokens=False)["input_ids"])
    for token in added[:5] + ["<ctrl34>"]:
        if token not in pieces:
            raise RuntimeError(f"{token} is split by the tokenizer")
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(TOKENIZER_DIR)
    vocab = ChessVocab()
    vocab.save(DATA_DIR / "chess_vocab.json")
    atomic_json(DATA_DIR / "format.json", {
        "format_version": FORMAT_VERSION, "source": str(INPUT_DIR),
        "normalization": "64 expanded board chars|turn|KQkq-or-dashes|ep-or-dashes|halfmove-5|fullmove-5",
        "split": "sha256(normalized_fen) first_64_bits modulo 1000 < 10 (validation)",
        "shuffle": "deterministic Fisher-Yates seeded by SHA-256 bytes 8..15 (e2)",
        "next_fen": "python-chess Board.push(best_move); default en-passant convention (= source data)",
        "experiments": {
            "e1_fen_move": "<bos><fen>\\n{fen}\\n<best_move>\\n{uci}<eos>; loss from <best_move>",
            "e2_fen_k_moves": "<bos><fen>\\n{fen}\\n<k>\\n{k}\\n<moves>\\n{shuffled uci:<ctrlN>,...}\\n<best_move>\\n{uci}<eos>; loss from <moves>",
            "e3_fen_move_next_fen": "<bos><fen>\\n{fen}\\n<best_move>\\n{uci}\\n<next_fen>\\n{next_fen}<eos>; loss from <best_move>",
            "e4_fen_move_chess_vocab": "<bos> <fen> 86 FEN chars <best_move> MOVE <eos> in chess_vocab.json; loss from <best_move>",
        },
        "gemma_tokenizer_size": len(tokenizer), "chess_vocab_size": len(vocab),
    })
    print(f"Tokenizer saved ({len(tokenizer):,} tokens); chess vocabulary {len(vocab):,} tokens", flush=True)


# ----------------------------------------------------------------------------- per-bucket build
def checked_rows(bucket):
    """Validated rows of one lookup bucket, in source order."""
    frame = g3.normalize_fens(pl.read_parquet(INPUT_DIR / f"bucket_{bucket:04d}.parquet",
                                              columns=["fen", "k", "best_k_moves", "best_move"]))
    g3.validate_frame(frame, bucket)
    rows, seen = [], set()
    for row, record in enumerate(frame.iter_rows(named=True)):
        candidates = g3.validate_record(record["fen"], int(record["k"]), record["best_k_moves"],
                                        record["best_move"], bucket, row)
        normalized = record["normalized_fen"]
        scalar = normalize_fen(record["fen"])
        if scalar != normalized:
            raise ValueError(f"bucket {bucket} row {row}: scalar and vectorised normalization differ for "
                             f"{record['fen']!r}: scalar {scalar!r} vs vectorised {normalized!r}")
        key = g3.digest(normalized)
        if key in seen:
            raise ValueError(f"bucket {bucket} row {row}: duplicate normalized FEN")
        seen.add(key)
        board = chess.Board(record["fen"])
        if not board.is_valid():
            raise ValueError(f"bucket {bucket} row {row}: invalid position {record['fen']}")
        legal = {move.uci() for move in board.legal_moves}
        uci = [c.split(":", 1)[0] for c in candidates]
        if record["best_move"] not in legal or any(m not in legal for m in uci):
            raise ValueError(f"bucket {bucket} row {row}: illegal best/candidate move in {record['fen']}")
        if any(m not in MOVE_SET for m in uci):
            raise ValueError(f"bucket {bucket} row {row}: move outside the ChessBench action space")
        board.push(chess.Move.from_uci(record["best_move"]))
        rows.append({"fen": normalized, "k": int(record["k"]), "best": record["best_move"],
                     "moves": ",".join(g3.shuffled_candidates(record["best_k_moves"], key)),
                     "next_fen": normalize_fen(board.fen()), "key": key,
                     "split": g3.split_for(key)})
    return rows


def bpe_texts(experiment, r):
    """(context text, text up to the move, full text) for a Gemma-BPE experiment."""
    if experiment == "e2_fen_k_moves":
        context = f"<fen>\n{r['fen']}\n<k>\n{r['k']}\n"
        before = f"{context}<moves>\n{r['moves']}\n<best_move>\n"
        return context, before, before + r["best"]
    context = f"<fen>\n{r['fen']}\n"
    before = f"{context}<best_move>\n"
    full = before + r["best"]
    if experiment == "e3_fen_move_next_fen":
        full += f"\n<next_fen>\n{r['next_fen']}"
    return context, before, full


def encode_bpe(experiment, rows, tokenizer, bucket):
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    out = []
    for start in range(0, len(rows), BATCH_ROWS):
        batch = rows[start:start + BATCH_ROWS]
        texts = [bpe_texts(experiment, r) for r in batch]
        ctx_ids = tokenizer([t[0] for t in texts], add_special_tokens=False)["input_ids"]
        pre_ids = tokenizer([t[1] for t in texts], add_special_tokens=False)["input_ids"]
        thru_ids = tokenizer([t[1] + r["best"] for t, r in zip(texts, batch)], add_special_tokens=False)["input_ids"]
        full_ids = tokenizer([t[2] for t in texts], add_special_tokens=False)["input_ids"]
        for r, c, p, m, f in zip(batch, ctx_ids, pre_ids, thru_ids, full_ids):
            if f[:len(c)] != c or f[:len(p)] != p or f[:len(m)] != m:
                raise ValueError(f"{experiment} bucket {bucket}: token prefix property violated for {r['fen']}")
            if "".join(tokenizer.convert_ids_to_tokens(f[len(p):len(m)])) != r["best"]:
                raise ValueError(f"{experiment} bucket {bucket}: move span does not decode to {r['best']}")
            out.append(([bos] + f + [eos], len(c) + 1, len(p) + 1, len(m) + 1))
    return out


def encode_chess_vocab(rows):
    vocab = ChessVocab()
    return [vocab.encode_fen_move(r["fen"], r["best"]) for r in rows]


def write_split(experiment, bucket, split, rows, encoded):
    directory = DATA_DIR / experiment / f"{split}_tokens"
    flat, offsets, ctx, ms, me, keys = [], [0], [], [], [], []
    for r, (ids, context, move_start, move_end) in zip(rows, encoded):
        if not (0 < context <= move_start < move_end < len(ids) <= MAX_LEN):
            raise ValueError(f"{experiment} bucket {bucket}: bad spans {context} {move_start} {move_end} {len(ids)}")
        flat.extend(ids); offsets.append(len(flat)); ctx.append(context)
        ms.append(move_start); me.append(move_end); keys.append(r["key"])
    arrays = {"tokens": flat, "offsets": offsets, "ctx_lens": ctx, "move_start": ms, "move_end": me, "keys": keys}
    for part, values in arrays.items():
        atomic_npy(directory / f"bucket_{bucket:04d}_{part}.npy", np.asarray(values, dtype=PARTS[part]))
    lengths = np.diff(np.asarray(offsets))
    return {"rows": len(rows), "tokens": len(flat),
            "min_sequence_tokens": int(lengths.min()) if len(rows) else 0,
            "max_sequence_tokens": int(lengths.max()) if len(rows) else 0}


def build_bucket(bucket):
    manifests = [DATA_DIR / e / "manifests" / f"bucket_{bucket:04d}.json" for e in EXPERIMENTS]
    if all(m.exists() for m in manifests):
        print(f"bucket {bucket:04d}: complete, skipping", flush=True)
        return
    started = time.monotonic()
    tokenizer = load_tokenizer()
    rows = checked_rows(bucket)
    by_split = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation")}
    source = INPUT_DIR / f"bucket_{bucket:04d}.parquet"
    for experiment, manifest in zip(EXPERIMENTS, manifests):
        stats = {}
        for split, split_rows in by_split.items():
            encoded = (encode_chess_vocab(split_rows) if experiment == "e4_fen_move_chess_vocab"
                       else encode_bpe(experiment, split_rows, tokenizer, bucket))
            stats[split] = write_split(experiment, bucket, split, split_rows, encoded)
        atomic_json(manifest, {"format_version": FORMAT_VERSION, "experiment": experiment, "bucket": bucket,
                               "source": str(source), "source_size": source.stat().st_size,
                               "source_mtime_ns": source.stat().st_mtime_ns, "rows": len(rows), "splits": stats})
    print(json.dumps({"bucket": bucket, "rows": len(rows),
                      "elapsed_seconds": round(time.monotonic() - started, 1)}), flush=True)


# ----------------------------------------------------------------------------- index + audit
def build_index(experiment):
    for split in ("train", "validation"):
        directory = DATA_DIR / experiment / f"{split}_tokens"
        buckets, total_rows, total_tokens = [], 0, 0
        for bucket in range(N_BUCKETS):
            manifest = json.loads((DATA_DIR / experiment / "manifests" / f"bucket_{bucket:04d}.json").read_text())
            if manifest["format_version"] != FORMAT_VERSION or manifest["bucket"] != bucket:
                raise ValueError(f"invalid manifest for bucket {bucket}")
            files = {f"{part}_file": f"bucket_{bucket:04d}_{part}.npy" for part in PARTS}
            stat = manifest["splits"][split]
            buckets.append({"bucket": bucket, "n_rows": stat["rows"], "n_tokens": stat["tokens"],
                            "global_row_start": total_rows, **files})
            total_rows += stat["rows"]
            total_tokens += stat["tokens"]
        lengths = np.empty(total_rows, dtype=np.uint8)
        for item in buckets:
            diff = np.diff(np.load(directory / item["offsets_file"], mmap_mode="r"))
            lengths[item["global_row_start"]:item["global_row_start"] + item["n_rows"]] = diff
        atomic_npy(directory / "lengths_u8.npy", lengths)
        atomic_json(directory / "index.json", {"format_version": FORMAT_VERSION, "experiment": experiment,
                    "split": split, "total_rows": total_rows, "total_tokens": total_tokens,
                    "lengths_file": "lengths_u8.npy", "buckets": buckets})
        print(f"{experiment} {split}: {total_rows:,} rows, {total_tokens:,} tokens", flush=True)


def audit(experiment):
    totals, stats, hashes, extremes = {}, {}, {}, [10 ** 9, 0]
    for split in ("train", "validation"):
        directory = DATA_DIR / experiment / f"{split}_tokens"
        index_path = directory / "index.json"
        index = json.loads(index_path.read_text())
        if index["format_version"] != FORMAT_VERSION or index["split"] != split or index["experiment"] != experiment:
            raise ValueError(f"invalid index {index_path}")
        hashes[split] = hashlib.sha256(index_path.read_bytes()).hexdigest()
        lengths_path = directory / index["lengths_file"]
        global_lengths = np.load(lengths_path, mmap_mode="r")
        rows = tokens = 0
        for item in index["buckets"]:
            a = {part: np.load(directory / item[f"{part}_file"], mmap_mode="r") for part in PARTS}
            n = item["n_rows"]
            for part, dtype in PARTS.items():
                if a[part].dtype != np.dtype(dtype):
                    raise ValueError(f"{split} bucket {item['bucket']}: {part} has dtype {a[part].dtype}")
            if len(a["offsets"]) != n + 1 or any(len(a[p]) != n for p in ("ctx_lens", "move_start", "move_end", "keys")):
                raise ValueError(f"{split} bucket {item['bucket']}: array length mismatch")
            if int(a["offsets"][0]) != 0 or int(a["offsets"][-1]) != len(a["tokens"]):
                raise ValueError(f"{split} bucket {item['bucket']}: bad offsets")
            lengths = np.diff(a["offsets"])
            ctx, ms, me = (a[p].astype(np.int64) for p in ("ctx_lens", "move_start", "move_end"))
            if n and not (np.all(ctx > 0) and np.all(ctx <= ms) and np.all(ms < me) and np.all(me < lengths)
                          and np.all(lengths <= MAX_LEN)):
                raise ValueError(f"{split} bucket {item['bucket']}: bad context/move spans")
            if not np.array_equal(global_lengths[item["global_row_start"]:item["global_row_start"] + n], lengths):
                raise ValueError(f"{split} bucket {item['bucket']}: length array disagrees with offsets")
            if any(g3.split_for(key.tobytes()) != split for key in a["keys"]):
                raise ValueError(f"LEAKAGE: {split} bucket {item['bucket']} holds a key of the other split")
            if len(np.unique(a["keys"])) != n:
                raise ValueError(f"{split} bucket {item['bucket']}: duplicate positions")
            if CHECK_CORPUS:
                reference = np.load(BASE_CORPUS / f"{split}_tokens" / item["keys_file"], mmap_mode="r")
                if not np.array_equal(a["keys"], reference):
                    raise ValueError(f"{split} bucket {item['bucket']}: positions differ from the base corpus")
            if n:
                extremes = [min(extremes[0], int(lengths.min())), max(extremes[1], int(lengths.max()))]
            rows += n
            tokens += len(a["tokens"])
            for part in PARTS:
                path = directory / item[f"{part}_file"]
                stats[str(path.relative_to(ROOT))] = [path.stat().st_size, path.stat().st_mtime_ns]
        stats[str(lengths_path.relative_to(ROOT))] = [lengths_path.stat().st_size, lengths_path.stat().st_mtime_ns]
        if rows != index["total_rows"] or tokens != index["total_tokens"]:
            raise ValueError(f"{split}: index totals mismatch")
        totals[split] = rows
    if CHECK_CORPUS:
        gemma3 = json.loads((BASE_CORPUS / "LEAKAGE_AUDIT_OK.json").read_text())
        if (gemma3["train_rows"], gemma3["validation_rows"]) != (totals["train"], totals["validation"]):
            raise ValueError("split sizes differ from the base corpus")
    report = {"status": "PASS", "audit_version": 1, "format_version": FORMAT_VERSION, "experiment": experiment,
              "train_rows": totals["train"], "validation_rows": totals["validation"],
              "min_sequence_tokens": extremes[0], "max_sequence_tokens": extremes[1],
              "identical_keys_and_order_as_base_corpus": CHECK_CORPUS, "index_sha256": hashes,
              "artifact_stats": stats,
              "guarantee": "train/validation assignment is a pure SHA-256 function of the complete normalized FEN"}
    atomic_json(DATA_DIR / experiment / "LEAKAGE_AUDIT_OK.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "artifact_stats"}, indent=2), flush=True)


def verify(experiment, samples=2):
    tokenizer, vocab = load_tokenizer(), ChessVocab()
    for split in ("train", "validation"):
        directory = DATA_DIR / experiment / f"{split}_tokens"
        item = json.loads((directory / "index.json").read_text())["buckets"][0]
        a = {part: np.load(directory / item[f"{part}_file"], mmap_mode="r") for part in PARTS}
        for row in range(min(samples, item["n_rows"])):
            ids = a["tokens"][int(a["offsets"][row]):int(a["offsets"][row + 1])].tolist()
            decode = vocab.decode if experiment == "e4_fen_move_chess_vocab" else tokenizer.decode
            print(f"--- {experiment} {split} row {row}: {len(ids)} tokens, loss from {int(a['ctx_lens'][row])}, "
                  f"move tokens {int(a['move_start'][row])}:{int(a['move_end'][row])}")
            print(decode(ids))


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-tokenizer", action="store_true")
    group.add_argument("--bucket", type=int)
    group.add_argument("--build-index", metavar="EXPERIMENT")
    group.add_argument("--audit", metavar="EXPERIMENT")
    group.add_argument("--verify", metavar="EXPERIMENT")
    args = parser.parse_args()
    for name in (args.build_index, args.audit, args.verify):
        if name is not None and name not in EXPERIMENTS:
            parser.error(f"experiment must be one of {EXPERIMENTS}")
    if args.prepare_tokenizer:
        prepare_tokenizer()
    elif args.bucket is not None:
        if not 0 <= args.bucket < N_BUCKETS:
            parser.error("bucket must be 0..511")
        build_bucket(args.bucket)
    elif args.build_index:
        build_index(args.build_index)
    elif args.audit:
        audit(args.audit)
    else:
        verify(args.verify)


if __name__ == "__main__":
    main()
