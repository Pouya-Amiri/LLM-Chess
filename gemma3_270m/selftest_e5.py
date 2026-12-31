#!/usr/bin/env python3
"""CPU self-test of experiment 5 (action values) before the 512-task build (selftest_e5.slurm).

On bucket 0 (the real builder code, e5_rows + encode):
  * e5's positions are e1-e4's: the keys equal the e4 store's keys of bucket 0, in order, per split
  * the sampled move's win probability equals an independent DuckDB-free Polars query of by_fen
    (max over duplicate rows) for 500 rows; its bucket follows the build_lookup.py formula
  * the sampling is uniform: mean of index/(n-1) ~ 0.5 and every index position is used
  * the ranking rows contain every legal move... of the recorded moves, with the best move among them
Model (CPU, the real pretrained 270M):
  * build_model(e5): vocabulary 2,076, tied embeddings, and its first 2,074 rows are bit-identical to
    build_model(e4)'s (same surgery, the two markers appended)
  * the selective loss equals the stock loss on a real e5 batch (train.dry_run) and move_metrics
    (here: the value token) runs; the loss is on <value>, the bucket and <eos> only
"""
import random
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_data as bd  # noqa: E402
import build_data_e5 as b5  # noqa: E402
import train as T  # noqa: E402
from chess_dataset import collate  # noqa: E402
from chess_vocab_av import ChessVocabAV, value_bucket  # noqa: E402

torch.set_num_threads(8)
FAIL = []


def check(ok, message):
    print(("ok   " if ok else "FAIL ") + message, flush=True)
    if not ok:
        FAIL.append(message)


rows = b5.e5_rows(0)
vocab = ChessVocabAV()
for split in ("train", "validation"):
    keys = np.load(bd.DATA_DIR / "e4_fen_move_chess_vocab" / f"{split}_tokens" / "bucket_0000_keys.npy")
    mine = np.array([r["key"] for r in rows if r["split"] == split], dtype="S32")
    check(np.array_equal(keys, mine), f"{split}: e5 positions = e4 positions of bucket 0 in order ({len(mine):,} rows)")

frame = pl.read_parquet(b5.BY_FEN / "bucket_0000.parquet", columns=["fen", "move_uci", "win_prob"])
sample = [rows[i] for i in np.linspace(0, len(rows) - 1, 500).astype(int)]
wanted = pl.DataFrame({"fen": [r["raw_fen"] for r in sample], "move_uci": [r["move"] for r in sample]})
truth = (frame.join(wanted, on=["fen", "move_uci"], how="inner").group_by(["fen", "move_uci"])
         .agg(pl.col("win_prob").max()))
truth = {(f, m): w for f, m, w in zip(truth["fen"], truth["move_uci"], truth["win_prob"])}
same = sum(abs(truth[(r["raw_fen"], r["move"])] - r["win_prob"]) < 1e-7 and r["bucket"] == value_bucket(r["win_prob"])
           for r in sample)
check(same == len(sample), f"sampled move's win probability and bucket = independent by_fen query in {same}/{len(sample)}")
fractions = [r["index"] / (r["n_moves"] - 1) for r in rows if r["n_moves"] > 1]
check(abs(np.mean(fractions) - 0.5) < 0.01, f"uniform sampling: mean index/(n-1) = {np.mean(fractions):.4f} (~0.5)")
best_share = np.mean([r["move"] == r["best"] for r in rows])
check(best_share < 0.2, f"sampled move = best move in {best_share:.3f} of rows (uniform, not best-biased)")
validation = [r for r in rows if r["split"] == "validation"][:b5.RANKING_PER_BUCKET]
check(all(r["best"] in r["all_moves"] and len(r["all_moves"]) == r["n_moves"] for r in validation),
      "ranking rows hold every recorded move, including the best one")
hist = np.bincount([r["bucket"] for r in rows], minlength=64)
print(f"     value buckets: 0: {hist[0] / len(rows):.3f}, 32: {hist[32] / len(rows):.3f}, 63: {hist[63] / len(rows):.3f}; "
      f"moves per position {np.mean([r['n_moves'] for r in rows]):.1f}", flush=True)

# ------------------------------------------------------------------ model
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(bd.TOKENIZER_DIR, local_files_only=True)
m5 = T.build_model("e5_fen_action_value", bd.MODEL_DIR, tok, fresh=True)
m4 = T.build_model("e4_fen_move_chess_vocab", bd.MODEL_DIR, tok, fresh=True)
e5w, e4w = m5.get_input_embeddings().weight, m4.get_input_embeddings().weight
check(e5w.shape[0] == len(vocab) == 2076 and m5.config.vocab_size == 2076, f"e5 vocabulary {e5w.shape[0]} = 2,076")
check(torch.equal(e5w[:2074], e4w), "e5's first 2,074 embedding rows are bit-identical to e4's")
check(e5w.data_ptr() == m5.lm_head.weight.data_ptr(), "e5 embeddings and lm_head are tied")
del m4

items = []
for r in [x for x in rows if x["split"] == "validation"][:16]:
    ids, context, start, end = vocab.encode_fen_action_value(r["fen"], r["move"], r["bucket"])
    ids_t = torch.tensor(ids)
    labels = ids_t.clone()
    labels[:context] = -100
    items.append({"input_ids": ids_t, "labels": labels, "move_start": start, "move_end": end})
batch = collate(items, pad_token_id=0)
check(int((batch["labels"] != -100).sum()) == 3 * len(items), "loss covers exactly <value>, the bucket and <eos>")
loss, reference = T.dry_run(m5, batch, torch.device("cpu"))
check(abs(loss - reference) < 0.02 * max(1.0, reference), f"selective loss {loss:.4f} = stock loss {reference:.4f}")
metrics = T.move_metrics(m5, [batch], torch.device("cpu"))
check(metrics["eval_move_rows"] == len(items), f"value-token metrics run: {metrics}")
print("E5 SELFTEST " + ("FAILED: " + "; ".join(FAIL) if FAIL else "PASSED"), flush=True)
sys.exit(1 if FAIL else 0)
