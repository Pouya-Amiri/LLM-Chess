#!/usr/bin/env python3
"""Gate before the e0_pgn_continuation benchmarks (untrained models continuing a PGN record). CPU, fp32.

On --positions positions from seeded random games (4-80 plies), with the real model:
  A format: the record ends with '{n}.' when White is to move and with White's last move when Black is; every
    legal move's tokens follow the record's tokens exactly and spell ' ' + SAN (asserted in bench encode)
  B scoring: choose_legal == the arg-max of independently computed scores (unbatched, unpadded stock forward per
    move: log p(move tokens) + log p(next token starts a word)); near-ties < 1e-3 accepted and counted
  C free continuation: choose_greedy returns a legal move on every position; reports how often the continuation
    itself was a usable move
"""
import argparse
import random
import re
import sys
from pathlib import Path

import chess
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench as BM  # noqa: E402
from check_bench_instruct import positions  # noqa: E402

FAIL = []


def check(ok, message):
    print(("ok   " if ok else "FAIL ") + message, flush=True)
    if not ok:
        FAIL.append(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--positions", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()
    torch.set_num_threads(8)
    pol = BM.Policy(BM.E0P, args.model_dir, None, "cpu")
    boards = positions(args.positions, args.seed) + [chess.Board()]
    fmt = agree = near = legal = usable = 0
    for board in boards:
        text = BM.e0p_text(board)
        end = text.rsplit("\n", 1)[1]
        if board.turn == chess.WHITE:
            fmt += bool(re.fullmatch(rf"(.* )?{board.fullmove_number}\.", end))
        else:
            before = board.copy()
            last = before.pop()
            fmt += end.split()[-1] == before.san(last)  # ends with White's last move in SAN
        ucis = sorted(m.uci() for m in board.legal_moves)
        prompt, completions = pol.encode(board, ucis)
        independent = []
        for c in completions:
            with torch.no_grad():
                lp = torch.log_softmax(pol.model(input_ids=torch.tensor([prompt + c])).logits[0].float(), -1)
            move = sum(float(lp[len(prompt) + k - 1, t]) for k, t in enumerate(c))
            independent.append(move + float(torch.logsumexp(lp[len(prompt) + len(c) - 1, pol.word_start], 0)))
        best = ucis[int(np.argmax(independent))]
        chosen = pol.choose_legal(board)[0]
        if chosen == best:
            agree += 1
        elif abs(independent[ucis.index(best)] - independent[ucis.index(chosen)]) < 1e-3:
            near += 1
        else:
            print(f"     {board.fen()}: choose_legal {chosen} vs independent {best}", flush=True)
        g, info = pol.choose_greedy(board, random.Random(0))
        legal += chess.Move.from_uci(g) in board.legal_moves
        usable += info["source"] == "greedy"
    n = len(boards)
    check(fmt == n, f"record ends where the next move is written {fmt}/{n}")
    check(agree + near == n, f"choose_legal == independent arg-max {agree}/{n} (+{near} near-ties)")
    check(legal == n, f"choose_greedy returns a legal move {legal}/{n}")
    print(f"     free continuations that were a usable move: {usable}/{n}")
    print("E0P BENCH CHECK " + ("FAILED: " + "; ".join(FAIL) if FAIL else "PASSED"), flush=True)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
