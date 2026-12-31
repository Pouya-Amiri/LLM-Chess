"""CPU check (Slurm, before the e4 benchmark) that gemma3_270m/bench.py's Policy works with the finished e4 model.

On N strided held-out validation rows: rebuild the board from the stored normalized FEN,
check bench's prompt == the stored training prompt, check every legal move is in the
vocabulary, check choose_legal == an independent arg-max over legal move logits at the
<best_move> position (with the <eos> term), and report legal/greedy agreement with the
stored best move.

    sbatch gemma3_270m/check_e4_bench.slurm

"""
import os
import random
import sys
import time

import chess
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/gemma3_270m")
import bench as BM  # noqa: E402
from chess_dataset import ChessDataset  # noqa: E402

torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", 4)))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
ds = ChessDataset(f"{ROOT}/data/gemma3_270m/e4_fen_move_chess_vocab/validation_tokens")
pol = BM.Policy("e4_fen_move_chess_vocab", f"{ROOT}/ckpt/gemma3-270m/e4_fen_move_chess_vocab", None, "cpu")
V = pol.vocab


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
    c = castle.replace("-", "") or "-"
    e = "-" if ep == "--" else ep
    return chess.Board(f"{'/'.join(rows)} {turn} {c} {e} {int(half)} {int(full)}")


stats = dict(rows=0, legal_hit=0, greedy_hit=0, greedy_fallback=0, independent_agree=0, prompt_ok=0, bestmove_legal=0)
t0 = time.time()
for i in np.linspace(0, len(ds) - 1, N).astype(int):
    item = ds[int(i)]
    ids = item["input_ids"].tolist()
    start = item["move_start"]
    norm = "".join(V.tokens[t] for t in ids[2:2 + 86])
    best = V.tokens[ids[start]]
    board = to_board(norm)
    if BM.normalize_fen(board.fen()) != norm:
        raise SystemExit(f"row {i}: FEN round trip differs\n{norm}\n{BM.normalize_fen(board.fen())}")
    ucis = sorted(m.uci() for m in board.legal_moves)
    missing = [u for u in ucis if u not in V.id]
    if missing:
        raise SystemExit(f"row {i}: legal moves not in vocabulary: {missing}")
    prompt, _ = pol.encode(board, ucis)
    stats["prompt_ok"] += prompt == ids[:start]
    stats["bestmove_legal"] += best in ucis
    move, info = pol.choose_legal(board)
    # independent: one forward pass of the prompt, log p(move) + log p(<eos> | prompt, move)
    with torch.no_grad():
        lp = torch.log_softmax(pol.model(torch.tensor([prompt])).logits[0, -1].float(), -1)
        cand = []
        for u in ucis:
            nxt = torch.log_softmax(pol.model(torch.tensor([prompt + [V.id[u]]])).logits[0, -1].float(), -1)
            cand.append((lp[V.id[u]] + nxt[V.eos_id]).item())
    ind = ucis[int(np.argmax(cand))]
    stats["independent_agree"] += ind == move
    g, ginfo = pol.choose_greedy(board, random.Random(0))
    stats["greedy_fallback"] += ginfo["source"] == "random_fallback"
    stats["legal_hit"] += move == best
    stats["greedy_hit"] += g == best
    stats["rows"] += 1
n = stats["rows"]
print({k: v for k, v in stats.items()})
print(f"legal decoding == stored best move: {stats['legal_hit'] / n:.3f}; greedy: {stats['greedy_hit'] / n:.3f}; "
      f"greedy fallbacks {stats['greedy_fallback']}; independent arg-max agrees {stats['independent_agree']}/{n}; "
      f"prompt == training prompt {stats['prompt_ok']}/{n}; {time.time() - t0:.0f} s")
ok = stats["prompt_ok"] == n and stats["independent_agree"] == n and stats["bestmove_legal"] == n
print("E4 BENCH CHECK", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
