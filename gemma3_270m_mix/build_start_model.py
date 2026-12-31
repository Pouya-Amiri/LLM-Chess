#!/usr/bin/env python3
"""Build e1's starting model once on CPU, for the KL run (train_kl.slurm): models/gemma-3-270m-e1init.

It is Gemma 3 270M with the embedding table extended to e1's tokenizer, after set_seed(42). INIT_SHA256.txt holds the
digest of the full fp32 state, which train.py verifies before training. The run used
    5e5a72928cee527b086717d087413cecbed2af65c28ab6bcb4fb3757f5f3a9c5

    python gemma3_270m_mix/build_start_model.py [--output DIR]
"""
import argparse
import sys
from pathlib import Path

from transformers import AutoTokenizer, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--output", type=Path, default=T.ROOT / "models/gemma-3-270m-e1init")
args = parser.parse_args()
if args.output.exists():
    sys.exit(f"{args.output} already exists")
tokenizer = AutoTokenizer.from_pretrained(T.ROOT / "data/gemma3_270m/tokenizer", local_files_only=True)
set_seed(42)
model = T.G3.build_model("e1_fen_move", T.ROOT / "models/gemma-3-270m", tokenizer, fresh=True)
digest = T.state_digest(model)
model.save_pretrained(args.output)
(args.output / "INIT_SHA256.txt").write_text(digest + "\n")
print(f"{args.output}: state sha256 {digest}")
