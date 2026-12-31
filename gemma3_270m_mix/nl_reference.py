#!/usr/bin/env python3
"""Held-out FineWeb-Edu next-token loss / perplexity of reference models, with the mix trainer's own metric
(train.nl_metrics: the same 2,000 held-out windows, the same targets). Reads the held-out file's tokenizer record
directly, so it can run before the full NL audit exists.

    python gemma3_270m_mix/nl_reference.py --model base=models/gemma-3-270m --model e1=ckpt/gemma3-270m/e1_fen_move
Writes logs/g3_mix/nl_reference.json (appends/updates one entry per model name).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import train as T  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True, help="name=path")
    parser.add_argument("--windows", type=int, default=2000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(16)
    meta = json.loads((T.NL_DATA / "013_00009.json").read_text())
    if meta["split"] != "heldout":
        raise RuntimeError("expected the held-out file's record")
    held = T.NLWindows([meta])
    windows = [held.window(i) for i in range(args.windows)]
    out_path = ROOT / "logs/g3_mix/nl_reference.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    device = torch.device(args.device)
    for spec in args.model:
        name, path = spec.split("=", 1)
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(ROOT / path, dtype=torch.float32, attn_implementation="sdpa",
                                                     local_files_only=True).to(device).eval()
        r = T.nl_metrics(model, windows, device)
        r.update(model=str(path), vocab=model.config.vocab_size, windows=len(windows), heldout_bin_sha256=meta["bin_sha256"],
                 seconds=round(time.time() - t0))
        results[name] = r
        print(name, json.dumps(r), flush=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        del model


if __name__ == "__main__":
    main()
