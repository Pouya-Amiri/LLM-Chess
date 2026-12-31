#!/usr/bin/env python3
"""Token store for Gemma 4 E2B trained exactly like the 270M e1 model (FEN -> best move).

    <bos><fen>\\n{86-char normalized FEN}\\n<best_move>\\n{uci}<eos>      loss from <best_move>

Text, positions, order, split and loss spans are those of e1 (gemma3_270m/e1_fen_move). The rows are
built by e1's own code (gemma3_270m/build_data.py: checked_rows, encode_bpe, write_split, build_index,
audit, all with their per-row checks), with Gemma 4's tokenizer plus the same 69 added tokens in the
same order (so only the token ids differ). Gemma 4's base vocabulary has 262,144 tokens, Gemma 3's
262,145, and pad/eos/bos are 0/1/2 in both.

Independent check of every bucket before it is written: the freshly tokenized rows must equal e1's
audited store of the same bucket, row for row: identical SHA-256 keys in the same order, identical
context / move spans, and identical token ids after mapping e1's added-token ids down by one
(e1 ids < 262,144 unchanged; e1 never uses id 262,144, which is asserted).

    python gemma4_e1/build_data.py --prepare-tokenizer
    python gemma4_e1/build_data.py --bucket N          (build_data.slurm array 0-511)
    python gemma4_e1/build_data.py --index-and-audit   (index, full audit vs the base corpus, sample decode)
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# e1's pipeline, loaded by path under its own name: this file is also called build_data, and appending
# (not prepending) gemma3_270m keeps `import train` etc. resolving to gemma4_e1's modules.
_saved_path = list(sys.path)
_spec = importlib.util.spec_from_file_location("g3s_build_data", ROOT / "gemma3_270m" / "build_data.py")
bd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bd)  # it puts gemma3_270m at the FRONT of sys.path; undo that
sys.path[:] = _saved_path + [str(ROOT / "gemma3_270m")]
from chess_vocab import BUCKETS, MARKERS  # noqa: E402  (gemma3_270m/chess_vocab.py, already imported by bd)

EXPERIMENT = "e1_fen_move"
FORMAT_VERSION = "gemma4-e2b-e1-v1"
DATA_DIR = ROOT / "data" / "gemma4_e1"
TOKENIZER_DIR = DATA_DIR / "tokenizer"
GEMMA4_MODEL = ROOT / "models" / "gemma-4-e2b"
E1_STORE = ROOT / "data" / "gemma3_270m" / EXPERIMENT
GEMMA3_BASE = 262_145   # e1 (Gemma 3) base vocabulary; added tokens start here
GEMMA4_BASE = 262_144   # Gemma 4 base vocabulary; added tokens start here

bd.DATA_DIR, bd.TOKENIZER_DIR, bd.FORMAT_VERSION = DATA_DIR, TOKENIZER_DIR, FORMAT_VERSION


def prepare_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEMMA4_MODEL, local_files_only=True)
    if (len(tok), tok.pad_token_id, tok.eos_token_id, tok.bos_token_id) != (GEMMA4_BASE, 0, 1, 2):
        raise RuntimeError("unexpected Gemma 4 base vocabulary or special-token ids")
    added = MARKERS + BUCKETS
    tok.add_special_tokens({"additional_special_tokens": added})
    if tok.convert_tokens_to_ids(added) != list(range(GEMMA4_BASE, GEMMA4_BASE + len(added))):
        raise RuntimeError("added tokens are not contiguous after the base vocabulary")
    e1 = AutoTokenizer.from_pretrained(ROOT / "data" / "gemma3_270m" / "tokenizer", local_files_only=True)
    if e1.convert_tokens_to_ids(added) != list(range(GEMMA3_BASE, GEMMA3_BASE + len(added))):
        raise RuntimeError("e1's added tokens are not where expected")
    probe = "<fen>\n....|w|KQkq|--|00000|00001\n<best_move>\ne2e4"
    pieces = tok.convert_ids_to_tokens(tok(probe, add_special_tokens=False)["input_ids"])
    for token in ("<fen>", "<best_move>"):
        if token not in pieces:
            raise RuntimeError(f"{token} is split by the tokenizer: {pieces}")
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(TOKENIZER_DIR)
    bd.atomic_json(DATA_DIR / "format.json", {
        "format_version": FORMAT_VERSION, "model": str(GEMMA4_MODEL),
        "text": "<bos><fen>\\n{normalized_fen}\\n<best_move>\\n{uci}<eos>; loss from <best_move> (= e1)",
        "positions_split_order": "identical to data/gemma3_270m/e1_fen_move (checked per bucket and by the audit)",
        "tokenizer": f"Gemma 4 ({GEMMA4_BASE:,}) + the same {len(added)} added tokens as e1, in the same order",
        "independent_check": "tokens == e1 tokens with ids >= 262,145 mapped to id - 1; keys and spans identical",
        "vocabulary_size": len(tok)})
    print(f"Tokenizer saved ({len(tok):,} tokens)", flush=True)


def e1_bucket(split, bucket):
    d = E1_STORE / f"{split}_tokens"
    return {p: np.load(d / f"bucket_{bucket:04d}_{p}.npy") for p in bd.PARTS}


def check_against_e1(split, bucket, rows, encoded):
    ref = e1_bucket(split, bucket)
    keys = np.array([r["key"] for r in rows], dtype="S32")
    if not np.array_equal(keys, ref["keys"]):
        raise ValueError(f"{split} bucket {bucket}: positions or order differ from e1")
    ids = np.concatenate([np.asarray(e[0], dtype=np.int64) for e in encoded]) if encoded else np.zeros(0, np.int64)
    offsets = np.concatenate([[0], np.cumsum([len(e[0]) for e in encoded])]).astype(np.uint64)
    e1_ids = ref["tokens"].astype(np.int64)
    if np.any(e1_ids == GEMMA4_BASE):
        raise ValueError(f"{split} bucket {bucket}: e1 uses id {GEMMA4_BASE}, which has no Gemma 4 counterpart")
    mapped = np.where(e1_ids >= GEMMA3_BASE, e1_ids - 1, e1_ids)
    if not (np.array_equal(offsets, ref["offsets"]) and np.array_equal(ids, mapped)):
        raise ValueError(f"{split} bucket {bucket}: tokens differ from e1's (after the id mapping)")
    for k, part in ((1, "ctx_lens"), (2, "move_start"), (3, "move_end")):
        if not np.array_equal(np.array([e[k] for e in encoded], dtype=np.uint16), ref[part]):
            raise ValueError(f"{split} bucket {bucket}: {part} differ from e1's")


def build_bucket(bucket):
    manifest = DATA_DIR / EXPERIMENT / "manifests" / f"bucket_{bucket:04d}.json"
    if manifest.exists():
        print(f"bucket {bucket:04d}: complete, skipping", flush=True)
        return
    started = time.monotonic()
    tok = bd.load_tokenizer()
    if (len(tok), tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) != (GEMMA4_BASE + 69, 2, 1, 0):
        raise RuntimeError("tokenizer is not the prepared Gemma 4 + 69 tokenizer")
    rows = bd.checked_rows(bucket)
    stats = {}
    for split in ("train", "validation"):
        split_rows = [r for r in rows if r["split"] == split]
        encoded = bd.encode_bpe(EXPERIMENT, split_rows, tok, bucket)
        check_against_e1(split, bucket, split_rows, encoded)
        stats[split] = bd.write_split(EXPERIMENT, bucket, split, split_rows, encoded)
    source = bd.INPUT_DIR / f"bucket_{bucket:04d}.parquet"
    bd.atomic_json(manifest, {"format_version": FORMAT_VERSION, "experiment": EXPERIMENT, "bucket": bucket,
                              "source": str(source), "source_size": source.stat().st_size,
                              "source_mtime_ns": source.stat().st_mtime_ns, "rows": len(rows), "splits": stats,
                              "checked_against_e1": True})
    print(json.dumps({"bucket": bucket, "rows": len(rows), "elapsed_seconds": round(time.monotonic() - started, 1)}),
          flush=True)


def index_and_audit():
    bd.build_index(EXPERIMENT)
    bd.audit(EXPERIMENT)  # keys and order vs the base corpus, splits, spans, lengths, no duplicates
    ours = json.loads((DATA_DIR / EXPERIMENT / "LEAKAGE_AUDIT_OK.json").read_text())
    e1 = json.loads((E1_STORE / "LEAKAGE_AUDIT_OK.json").read_text())
    for key in ("train_rows", "validation_rows", "min_sequence_tokens", "max_sequence_tokens"):
        if ours[key] != e1[key]:
            raise RuntimeError(f"{key}: {ours[key]} differs from e1's {e1[key]}")
    for split in ("train", "validation"):
        a = json.loads((DATA_DIR / EXPERIMENT / f"{split}_tokens" / "index.json").read_text())
        b = json.loads((E1_STORE / f"{split}_tokens" / "index.json").read_text())
        if (a["total_rows"], a["total_tokens"]) != (b["total_rows"], b["total_tokens"]):
            raise RuntimeError(f"{split}: totals differ from e1's")
    bd.verify(EXPERIMENT)
    print("GEMMA4 E1 STORE AUDIT PASSED (rows, tokens and lengths equal e1's)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-tokenizer", action="store_true")
    group.add_argument("--bucket", type=int)
    group.add_argument("--index-and-audit", action="store_true")
    args = parser.parse_args()
    if args.prepare_tokenizer:
        prepare_tokenizer()
    elif args.bucket is not None:
        build_bucket(args.bucket)
    else:
        index_and_audit()


if __name__ == "__main__":
    main()
