#!/usr/bin/env python3
"""Tokenize one FineWeb-Edu parquet file into fixed 512-token windows for the chess + NL mix run.

Tokenizer: e1's (data/gemma3_270m/tokenizer: Gemma 3 + the 69 chess tokens), so the NL half and the chess half share
one vocabulary and the trained model is an ordinary e1-format checkpoint. Each document becomes <bos> text <eos>; the
documents are concatenated in file order and cut into consecutive 512-token windows (packing; the tail shorter than a
window is dropped). A document is dropped if its tokens contain a FORBIDDEN id: a special token (Gemma's control tokens
such as <bos>/<eos>/<pad>/<start_of_turn>/image tokens, and our 69 chess tokens: web text that literally contains
"<fen>" would otherwise teach the chess markers in NL context) or a reserved token (<unusedN>, [multimodal]). Gemma's
other added tokens are ordinary vocabulary ("\n", runs of spaces, ...) and are kept. Empty documents are dropped too;
both are counted.

Deduplication: FineWeb-Edu is deduplicated within each crawl, not across crawls; 14.1% of the documents of the 52
training files repeat an earlier one and 19.9% of the held-out file's documents occur in the occur in the training files. This script keeps
a training document only at its first occurrence (in the manifest's file order; exact text, 64-bit sha256 prefix,
from the hashing pass, which must finish for all files first), and a held-out document only if it occurs in no training file.

    python gemma3_270m_mix/tokenize_nl.py --index N --hash-only   first pass: data/fineweb_edu/dochash/<stem>.dochash.npy
    python gemma3_270m_mix/tokenize_nl.py --index N               second pass (N = 0..train-1, -1 = held-out)
Writes data/fineweb_edu/windows512_dedup/<stem>.bin (uint32, row-major windows) and <stem>.json (counts, sha256s).
"""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/fineweb_edu/raw"
OUT = ROOT / "data/fineweb_edu/windows512_dedup"
HASHES = ROOT / "data/fineweb_edu/dochash"  # first pass: per-document hashes that drive the deduplication
TOKENIZER = ROOT / "data/gemma3_270m/tokenizer"
WINDOW = 512
BOS, EOS = 2, 1
VERSION = "fineweb-edu-windows512-v2-dedup"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--batch", type=int, default=2000)
    parser.add_argument("--hash-only", action="store_true", help="first pass: only write the hashes of the usable documents")
    args = parser.parse_args()
    manifest = json.loads((RAW / "MANIFEST.json").read_text())
    item = manifest["heldout"] if args.index == -1 else manifest["train"][args.index]
    src = RAW / item["file"]
    stem = Path(item["file"]).stem
    out_bin, out_meta = OUT / f"{stem}.bin", OUT / f"{stem}.json"
    out_hash = HASHES / f"{stem}.dochash.npy"
    (HASHES if args.hash_only else OUT).mkdir(parents=True, exist_ok=True)
    if (out_hash if args.hash_only else out_meta).exists():
        print(f"{stem}: already done", flush=True)
        return
    if src.stat().st_size != item["size"] or sha256(src) != item["sha256"]:
        raise RuntimeError(f"{src}: does not match the download manifest")
    tok = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    if len(tok) != 262_214 or tok.bos_token_id != BOS or tok.eos_token_id != EOS:
        raise RuntimeError("unexpected tokenizer (expected e1's: 262,214 tokens, bos 2, eos 1)")
    # hashes that disqualify a document: every earlier training file (held-out: every training file)
    earlier = [] if args.hash_only else manifest["train"] if args.index == -1 else manifest["train"][:args.index]
    prior = np.unique(np.concatenate([np.load(HASHES / f"{Path(x['file']).stem}.dochash.npy") for x in earlier])
                      if earlier else np.empty(0, dtype=np.uint64))
    seen_here = set()
    print(f"{stem}: {len(prior):,} distinct document hashes from {len(earlier)} earlier/training files", flush=True)
    added_tokens = json.loads((TOKENIZER / "tokenizer.json").read_text())["added_tokens"]
    added = np.array(sorted(a["id"] for a in added_tokens
                            if a["special"] or re.fullmatch(r"<unused\d+>|\[multimodal\]", a["content"])), dtype=np.int64)
    if not (len(added) > 6000 and all(i in set(added.tolist()) for i in (0, 1, 2, 262145, 262213))):
        raise RuntimeError("unexpected forbidden-token set")
    t0 = time.time()
    stats = {"docs": 0, "docs_kept": 0, "docs_dropped_added_token": 0, "docs_dropped_empty": 0,
             "docs_dropped_duplicate": 0, "doc_tokens_kept": 0, "windows": 0, "tail_tokens_dropped": 0}
    tmp = out_hash.with_suffix(".partial") if args.hash_only else out_bin.with_suffix(".partial")
    buffer = np.empty(0, dtype=np.uint32)
    doc_hashes = []  # first 8 bytes of sha256(text) of every kept document: train/held-out overlap check (index_nl.py)
    with tmp.open("wb") as handle:
        table = pq.ParquetFile(src)
        for rg in range(table.num_row_groups):
            texts = table.read_row_group(rg, columns=["text"]).column("text").to_pylist()
            for s in range(0, len(texts), args.batch):
                encoded = tok(texts[s:s + args.batch], add_special_tokens=False)["input_ids"]
                pieces = []
                for text, ids in zip(texts[s:s + args.batch], encoded):
                    stats["docs"] += 1
                    if not ids:
                        stats["docs_dropped_empty"] += 1
                        continue
                    arr = np.asarray(ids, dtype=np.int64)
                    if np.isin(arr, added, assume_unique=False).any():
                        stats["docs_dropped_added_token"] += 1
                        continue
                    h = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
                    if args.hash_only:
                        doc_hashes.append(h)
                        continue
                    if h in seen_here or (len(prior) and int(prior[min(int(np.searchsorted(prior, np.uint64(h))), len(prior) - 1)]) == h):
                        stats["docs_dropped_duplicate"] += 1
                        continue
                    seen_here.add(h)
                    stats["docs_kept"] += 1
                    doc_hashes.append(h)
                    stats["doc_tokens_kept"] += len(arr) + 2
                    pieces.append(np.concatenate([[BOS], arr, [EOS]]).astype(np.uint32))
                if pieces:
                    buffer = np.concatenate([buffer] + pieces)
                n = len(buffer) // WINDOW
                if n:
                    handle.write(buffer[:n * WINDOW].tobytes())
                    stats["windows"] += n
                    buffer = buffer[n * WINDOW:]
            print(f"{stem}: row group {rg + 1}/{table.num_row_groups}, {stats['windows']:,} windows, "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    if args.hash_only:
        with tmp.open("wb") as handle:
            np.save(handle, np.array(doc_hashes, dtype=np.uint64))
        os.replace(tmp, out_hash)
        print(f"{stem}: {len(doc_hashes):,} document hashes", flush=True)
        return
    stats["tail_tokens_dropped"] = int(len(buffer))
    if tmp.stat().st_size != stats["windows"] * WINDOW * 4:
        raise RuntimeError("window file size does not match the count")
    os.replace(tmp, out_bin)
    np.save(OUT / f"{stem}.dochash.npy", np.array(doc_hashes, dtype=np.uint64))
    meta = {"version": VERSION, "source": item, "split": "heldout" if args.index == -1 else "train", "window": WINDOW,
            "dtype": "uint32", **stats, "bin": out_bin.name, "bin_sha256": sha256(out_bin), "dochash": f"{stem}.dochash.npy",
            "tokenizer_sha256": sha256(TOKENIZER / "tokenizer.json"), "forbidden_ids": int(len(added)),
            "dedup_prior_hashes": int(len(prior)), "dedup_from": str(HASHES.relative_to(ROOT)),
            "seconds": round(time.time() - t0)}
    out_meta.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
