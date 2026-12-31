#!/usr/bin/env python3
"""Gate before the e5 benchmarks (check_bench_e5.slurm, CPU): bench.py's e5 mode vs the training data and an
independent implementation, with the e5 model (default: the final model, which must be TRAINING_COMPLETE).

  A format:  on --rows strided held-out rows of the e5 store, the board rebuilt from the stored FEN normalizes back
             to it, and bench's prompt for the stored move equals the stored tokens up to and including <value>
  B values:  on 20 positions, av_values (batched) equals an independent per-move computation from the stock forward
             (|diff| < 1e-4) and av_choose picks its arg-max
  C ranking: on the ranking_validation positions (all recorded moves with win probabilities), how often e5's move is
             the stored best move, next to e4's choose_legal on the same positions; e5 must reach --min-top1
  D nodraw:  choose_legal_nodraw runs and returns a legal move with its diagnostics
"""
import argparse
import glob
import json
import os
import sys
import tarfile
from pathlib import Path

import chess
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import bench as BM  # noqa: E402
from chess_dataset import ChessDataset  # noqa: E402

FAIL = []


def check(ok, message):
    print(("ok   " if ok else "FAIL ") + message, flush=True)
    if not ok:
        FAIL.append(message)


def to_board(norm):
    board, turn, castle, ep, half, full = norm.split("|")
    rows = []
    for r in range(8):
        row, empty = "", 0
        for ch in board[8 * r:8 * r + 8]:
            if ch == ".":
                empty += 1
            else:
                row += (str(empty) if empty else "") + ch
                empty = 0
        rows.append(row + (str(empty) if empty else ""))
    return chess.Board(f"{'/'.join(rows)} {turn} {castle.replace('-', '') or '-'} {'-' if ep == '--' else ep} "
                       f"{int(half)} {int(full)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(ROOT / "ckpt/gemma3-270m/e5_fen_action_value"))
    parser.add_argument("--allow-incomplete", action="store_true", help="testing only: accept an intermediate checkpoint")
    parser.add_argument("--rows", type=int, default=300)
    parser.add_argument("--ranking-positions", type=int, default=4096)
    parser.add_argument("--min-top1", type=float, default=0.25)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    if not args.allow_incomplete and not (Path(args.model_dir) / "TRAINING_COMPLETE").exists():
        raise SystemExit(f"FAIL: {args.model_dir} has no TRAINING_COMPLETE (e5 training not finished)")
    tok_dir = str(ROOT / "data/gemma3_270m/tokenizer")
    e5 = BM.Policy(BM.E5, args.model_dir, tok_dir, "cpu")
    vocab = e5.vocab

    # A. format against the stored training tokens
    ds = ChessDataset(ROOT / "data/gemma3_270m/e5_fen_action_value/validation_tokens")
    ok = fen_ok = 0
    for i in np.linspace(0, len(ds) - 1, args.rows).astype(int):
        item = ds[int(i)]
        ids = item["input_ids"].tolist()
        norm = "".join(vocab.tokens[t] for t in ids[2:2 + 86])
        move = vocab.tokens[ids[89]]
        board = to_board(norm)
        fen_ok += BM.normalize_fen(board.fen()) == norm
        ok += vocab.prompt(BM.normalize_fen(board.fen()), move) == ids[:item["move_start"]] and chess.Move.from_uci(move) in board.legal_moves
    check(fen_ok == args.rows, f"stored FEN -> board -> normalized FEN round trip {fen_ok}/{args.rows}")
    check(ok == args.rows, f"bench prompt for the stored move == stored tokens up to <value> {ok}/{args.rows}")

    # B. values vs an independent per-move computation
    worst, agree = 0.0, 0
    boards = [to_board("".join(vocab.tokens[t] for t in ds[int(i)]["input_ids"].tolist()[2:88]))
              for i in np.linspace(0, len(ds) - 1, 20).astype(int)]
    for board in boards:
        ucis = sorted(m.uci() for m in board.legal_moves)
        values, _ = e5.av_values(board, ucis)
        ind = []
        for u in ucis:
            with torch.no_grad():
                logits = e5.model(input_ids=torch.tensor([vocab.prompt(BM.normalize_fen(board.fen()), u)])).logits[0, -1].float()
            p = torch.softmax(logits, -1)[e5.bucket_ids].double()
            ind.append(float((p / p.sum() * e5.centres).sum()))
        worst = max(worst, float(np.max(np.abs(np.array(ind) - values.numpy()))))
        agree += e5.av_choose(board)[0] == ucis[int(np.argmax(ind))]
    check(worst < 1e-4 and agree == len(boards), f"av_values == independent per-move values (max |diff| {worst:.1e}); arg-max {agree}/{len(boards)}")

    # C. ranking on held-out positions with every recorded move
    tar = ROOT / "data/gemma3_270m/e5_fen_action_value/ranking_validation"
    rows = [json.loads(line) for f in sorted(glob.glob(str(tar / "bucket_*.jsonl"))) for line in open(f)][:args.ranking_positions]
    e4 = BM.Policy("e4_fen_move_chess_vocab", str(ROOT / "ckpt/gemma3-270m/e4_fen_move_chess_vocab"), tok_dir, "cpu")
    top5 = top4 = 0
    for r in rows:
        board = chess.Board(r["raw_fen"])
        top5 += e5.av_choose(board)[0] == r["best"]
        top4 += e4.choose_legal(board)[0] == r["best"]
    n = len(rows)
    print(f"     ranking positions {n}: e5 top-1 = stored best {top5 / n:.4f}; e4 choose_legal on the same {top4 / n:.4f}", flush=True)
    check(n > 0 and top5 / n >= args.min_top1, f"e5 top-1 {top5 / n:.4f} >= {args.min_top1} (a broken mode would be ~1/29)")

    # D. draw-avoiding decoding runs
    good = 0
    for board in boards:
        move, info = e5.choose_legal_nodraw(board)
        good += chess.Move.from_uci(move) in board.legal_moves and "nodraw_active" in info["diag"]
    check(good == len(boards), f"choose_legal_nodraw returns legal moves with diagnostics {good}/{len(boards)}")
    json.dump({"e5_top1": top5 / n, "e4_top1": top4 / n, "ranking_positions": n, "value_max_diff": worst},
              open(Path(args.model_dir) / "bench_gate_e5.json", "w"), indent=2)
    print("E5 BENCH CHECK " + ("FAILED: " + "; ".join(FAIL) if FAIL else "PASSED"), flush=True)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
