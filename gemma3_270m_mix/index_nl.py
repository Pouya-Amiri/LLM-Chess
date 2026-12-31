#!/usr/bin/env python3
"""Audit the tokenized FineWeb-Edu windows and write NL_AUDIT_OK.json, which the mix trainer requires.

Checks: every training file of the download manifest and the held-out file are tokenized with e1's tokenizer, by
this version; each window file has exactly windows x 512 uint32 tokens and its recorded sha256; every token id is a
base-vocabulary id (< 262,145: no chess token, no added token) except <bos>/<eos>, which are ids 2 and 1; the
window counts add up to at least what the run needs (28 per optimizer step x 2,040,455 steps); no document occurs
twice in the training files and no held-out document occurs in them (exact text, 64-bit sha256 prefix; v2 store).

    python gemma3_270m_mix/index_nl.py            (index_nl.slurm, CPU)
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/fineweb_edu/raw"
OUT = ROOT / "data/fineweb_edu/windows512_dedup"
TOKENIZER = ROOT / "data/gemma3_270m/tokenizer/tokenizer.json"
WINDOW, BASE_VOCAB = 512, 262_145
NEEDED = 28 * 2_040_455
VERSION = "fineweb-edu-windows512-v2-dedup"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check_file(meta):
    path = OUT / meta["bin"]
    if meta["version"] != VERSION or meta["window"] != WINDOW or meta["dtype"] != "uint32":
        raise RuntimeError(f"{path}: unexpected version/window/dtype")
    if path.stat().st_size != meta["windows"] * WINDOW * 4:
        raise RuntimeError(f"{path}: size does not match {meta['windows']} windows")
    if sha256(path) != meta["bin_sha256"]:
        raise RuntimeError(f"{path}: sha256 differs from the tokenizer's record")
    data = np.memmap(path, dtype=np.uint32, mode="r", shape=(meta["windows"], WINDOW))
    bos = eos = 0
    for s in range(0, meta["windows"], 200_000):
        block = np.asarray(data[s:s + 200_000])
        if block.max() >= BASE_VOCAB:
            raise RuntimeError(f"{path}: token id {int(block.max())} outside the base vocabulary")
        bos += int((block == 2).sum())
        eos += int((block == 1).sum())
        if int((block == 0).sum()):
            raise RuntimeError(f"{path}: contains <pad>")
    stat = path.stat()
    return {"bin": meta["bin"], "windows": meta["windows"], "stat": [stat.st_size, stat.st_mtime_ns],
            "bin_sha256": meta["bin_sha256"], "source": meta["source"], "docs_kept": meta["docs_kept"],
            "docs_dropped_added_token": meta["docs_dropped_added_token"], "docs_dropped_empty": meta["docs_dropped_empty"],
            "docs_dropped_duplicate": meta["docs_dropped_duplicate"],
            "bos": bos, "eos": eos, "dochash": meta["dochash"]}


def main():
    t0 = time.time()
    manifest = json.loads((RAW / "MANIFEST.json").read_text())
    tok_sha = sha256(TOKENIZER)
    metas = []
    for item in manifest["train"] + [manifest["heldout"]]:
        meta = json.loads((OUT / f"{Path(item['file']).stem}.json").read_text())
        if meta["source"] != item or meta["tokenizer_sha256"] != tok_sha:
            raise RuntimeError(f"{item['file']}: tokenized from another source or with another tokenizer")
        metas.append(meta)
        print(f"checking {meta['bin']} ({meta['windows']:,} windows)", flush=True)
    files = [check_file(m) for m in metas]
    train, heldout = files[:-1], files[-1]
    if metas[-1]["split"] != "heldout" or any(m["split"] != "train" for m in metas[:-1]):
        raise RuntimeError("split labels do not match the manifest")
    total = sum(f["windows"] for f in train)
    if total < NEEDED:
        raise RuntimeError(f"only {total:,} training windows; the run needs {NEEDED:,}")
    all_train = np.concatenate([np.load(OUT / f["dochash"]) for f in train])
    train_hashes = np.unique(all_train)
    if len(train_hashes) != len(all_train) or len(all_train) != sum(f["docs_kept"] for f in train):
        raise RuntimeError(f"{len(all_train) - len(train_hashes)} training documents occur more than once")
    held = np.load(OUT / heldout["dochash"])
    overlap = int(np.isin(held, train_hashes).sum())
    if overlap or len(np.unique(held)) != len(held):
        raise RuntimeError(f"{overlap} held-out documents occur in the training files (or repeat within the file)")
    body = {"status": "PASS", "version": VERSION, "tokenizer_sha256": tok_sha, "window": WINDOW,
            "download_manifest_sha256": sha256(RAW / "MANIFEST.json"), "revision": manifest["revision"],
            "train_files": train, "heldout_file": heldout, "train_windows": total,
            "train_tokens": total * WINDOW, "needed_windows": NEEDED,
            "docs_kept": sum(f["docs_kept"] for f in train), "docs_dropped_added_token": sum(f["docs_dropped_added_token"] for f in train),
            "docs_dropped_duplicate": sum(f["docs_dropped_duplicate"] for f in train),
            "heldout_docs": int(len(held)), "heldout_docs_in_train": overlap, "seconds": round(time.time() - t0)}
    body["sha256"] = hashlib.sha256(json.dumps({k: body[k] for k in ("train_files", "heldout_file", "tokenizer_sha256")},
                                               sort_keys=True).encode()).hexdigest()
    (OUT / "NL_AUDIT_OK.json").write_text(json.dumps(body, indent=2) + "\n")
    print(json.dumps({k: v for k, v in body.items() if k not in ("train_files",)}, indent=1), flush=True)
    print("NL STORE AUDIT PASSED", flush=True)


if __name__ == "__main__":
    main()
