#!/usr/bin/env python3
"""Download the FineWeb-Edu sample/100BT parquet files used by the chess + NL mix run (pinned revision, sha256
checked against the hub's LFS hash). Network I/O only (login node). Files: the first --train-files in sorted order
for training, the LAST file of the sample as the held-out NL evaluation set (never trained on).

    python gemma3_270m_mix/download_nl.py
Writes data/fineweb_edu/raw/<file> and data/fineweb_edu/raw/MANIFEST.json.
"""
import argparse
import hashlib
import json
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "HuggingFaceFW/fineweb-edu"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
OUT = ROOT / "data/fineweb_edu/raw"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def fetch(item):
    path = OUT / Path(item["path"]).name
    expected = item["lfs"]["oid"]
    if path.exists() and path.stat().st_size == item["size"] and sha256(path) == expected:
        return path.name, "present"
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{item['path']}"
    tmp = path.with_suffix(".partial")
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", str(tmp), url], check=True)
    if tmp.stat().st_size != item["size"] or sha256(tmp) != expected:
        raise RuntimeError(f"{item['path']}: size or sha256 mismatch")
    tmp.rename(path)
    return path.name, "downloaded"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-files", type=int, default=52)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    listing = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/sample/100BT"))
    files = sorted((x for x in listing if x["path"].endswith(".parquet")), key=lambda x: x["path"])
    if len(files) != 140:
        raise RuntimeError(f"expected 140 files in sample/100BT, found {len(files)}")
    train, heldout = files[:args.train_files], files[-1]
    with ThreadPoolExecutor(args.jobs) as pool:
        for name, status in pool.map(fetch, train + [heldout]):
            print(name, status, flush=True)
    manifest = {"repo": REPO, "revision": REVISION, "subset": "sample/100BT",
                "train": [{"file": Path(x["path"]).name, "size": x["size"], "sha256": x["lfs"]["oid"]} for x in train],
                "heldout": {"file": Path(heldout["path"]).name, "size": heldout["size"], "sha256": heldout["lfs"]["oid"]}}
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("download complete:", len(train), "train files + held-out", manifest["heldout"]["file"], flush=True)


if __name__ == "__main__":
    main()
