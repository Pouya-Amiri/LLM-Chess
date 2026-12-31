#!/usr/bin/env python3
"""Checks of bench.py's "legalnodraw" decoding (gate before its benchmarks; check_nodraw.slurm).

A. drawish_moves (no model): constructed stalemate / repetition / fifty-move cases; mates are not excluded;
   the board (FEN and move stack) is unchanged afterwards; on every model position of --games real e4
   benchmark games it equals an independent implementation (board copies, repetitions counted on FEN keys).
B. with the real model (--experiment), on the model positions of real benchmark games of that model that
   ended in a draw by repetition or stalemate while the model was >= 3 ahead:
   * choose_legal reproduces the move played in the game (so the rule is what changes it);
   * choose_legal_nodraw == choose_legal wherever the rule is inactive or excludes nothing chosen;
   * where active, its move is not excluded (unless every move is) and equals an independent arg-max of
     unbatched move log-probs over the allowed moves;
   reports how many of the game's drawing moves the rule replaces.
"""
import argparse
import glob
import json
import os
import random
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import bench as BM  # noqa: E402

FAIL = []


def check(ok, message):
    print(("ok   " if ok else "FAIL ") + message, flush=True)
    if not ok:
        FAIL.append(message)


def key(board):
    return " ".join(board.fen().split()[:4])  # placement, turn, castling, legal ep square


def independent_drawish(board):
    replay = board.root()
    history = [key(replay)]
    for move in board.move_stack:
        replay.push(move)
        history.append(key(replay))
    out = set()
    for move in board.legal_moves:
        after = board.copy(stack=False)
        after.push(move)
        repeated = history.count(key(after)) >= 1
        if after.is_stalemate() or after.is_insufficient_material() or after.halfmove_clock >= 100 or repeated:
            out.add(move.uci())
    return out


def model_positions(pgn_path, decisive_only):
    """(board with history, move played, game) for every model move of matching games."""
    with open(pgn_path, encoding="utf-8") as handle:
        while (game := chess.pgn.read_game(handle)) is not None:
            h = game.headers
            if decisive_only and not (h["Result"] == "1/2-1/2" and h.get("Termination") in ("THREEFOLD_REPETITION", "STALEMATE")):
                continue
            model_white = not h["White"].startswith("Stockfish")
            board = game.board()
            out = []
            for move in game.mainline_moves():
                if board.turn == (chess.WHITE if model_white else chess.BLACK):
                    out.append((board.copy(), move.uci()))
                board.push(move)
            if decisive_only and BM.material_balance(board, chess.WHITE if model_white else chess.BLACK) < BM.NODRAW_MATERIAL:
                continue
            yield h, out


def part_a(games):
    b = chess.Board("7k/5K2/8/6Q1/8/8/8/8 w - - 0 1")
    d = BM.drawish_moves(b)
    stale = {m.uci() for m in b.legal_moves if (b.push(m) or b.is_stalemate(), b.pop())[0]}
    check("g5g6" in d and stale <= d, f"stalemating moves excluded ({sorted(stale)})")
    check("g5g7" not in d, "the mate g5g7 is not excluded")
    b = chess.Board()
    for m in ("g1f3", "g8f6", "f3g1", "f6g8"):
        b.push_uci(m)
    fen, stack = b.fen(), list(b.move_stack)
    d = BM.drawish_moves(b)
    check("g1f3" in d and "e2e4" not in d, "a move back into an earlier position is excluded, a new one is not")
    check(b.fen() == fen and list(b.move_stack) == stack, "board and move stack unchanged")
    b = chess.Board("4k3/8/8/8/8/8/4P3/R3K3 w - - 99 120")
    d = BM.drawish_moves(b)
    check("a1a2" in d and "e2e4" not in d, "a quiet move reaching the fifty-move count is excluded, a pawn move not")
    n = same = 0
    for path in sorted(glob.glob(str(ROOT / "logs/g3_270m/bench/e4_fen_move_chess_vocab_legal_*/pgn/*.pgn")))[:6]:
        for _, positions in model_positions(path, False):
            for board, _ in positions[::3]:
                n += 1
                same += BM.drawish_moves(board) == independent_drawish(board)
            if n > games * 15:
                break
    check(n > 0 and same == n, f"drawish_moves == independent implementation on {same}/{n} real positions")


def part_b(experiment, max_games):
    model_dir = ROOT / "ckpt/gemma3-270m" / experiment
    policy = BM.Policy(experiment, str(model_dir), str(ROOT / "data/gemma3_270m/tokenizer"), "cpu")
    run = sorted(glob.glob(str(ROOT / f"logs/g3_270m/bench/{experiment}_legal_*")))[0]
    games = active = replaced = played_drawish = all_excluded = reproduced = total = indep_ok = indep_n = 0
    for path in sorted(glob.glob(f"{run}/pgn/*.pgn")):
        for h, positions in model_positions(path, True):
            games += 1
            for board, played in positions[-12:]:  # the end of the game, where the draw is made
                total += 1
                plain, _ = policy.choose_legal(board)
                reproduced += plain == played
                move, info = policy.choose_legal_nodraw(board)
                d = info["diag"]
                excluded = BM.drawish_moves(board) if d["nodraw_active"] else set()
                active += d["nodraw_active"]
                if played in excluded:
                    played_drawish += 1
                    if d["nodraw_all_excluded"]:
                        all_excluded += 1
                    else:
                        replaced += move != played
                if not d["nodraw_active"] or plain not in excluded:
                    if move != plain:
                        check(False, f"rule changed a move it should not have: {board.fen()}")
                    continue
                ucis = sorted(m.uci() for m in board.legal_moves)
                allowed = [u for u in ucis if u not in excluded] or ucis
                prompt, comps = policy.encode(board, ucis)
                with torch.no_grad():
                    lp = [float(torch.log_softmax(policy.model(input_ids=torch.tensor([prompt + c])).logits[0].float(), -1)
                                [torch.arange(len(prompt) - 1, len(prompt) + len(c) - 1), torch.tensor(c)].sum())
                          for c in comps]
                best = max((lp[ucis.index(u)], u) for u in allowed)
                indep_n += 1
                indep_ok += move == best[1] or abs(lp[ucis.index(move)] - best[0]) < 1e-3
            if games >= max_games:
                break
        if games >= max_games:
            break
    check(total > 0 and reproduced >= 0.97 * total,  # CPU vs GPU fp32 can flip exact near-ties
          f"{experiment}: choose_legal (CPU) reproduces the game's move (GPU) in {reproduced}/{total} positions")
    check(indep_n > 0 and indep_ok == indep_n,
          f"{experiment}: rule's choice == independent arg-max over allowed moves in {indep_ok}/{indep_n} positions")
    print(f"     {experiment}: {games} drawn games (repetition/stalemate while >= 3 ahead), last 12 model moves each: "
          f"rule active at {active}/{total}; the game's move was drawish {played_drawish} times, replaced {replaced}, "
          f"no alternative {all_excluded}", flush=True)
    check(played_drawish > 0 and replaced == played_drawish - all_excluded,
          f"{experiment}: every drawish game move with an alternative is replaced")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default="e4_fen_move_chess_vocab,e1_fen_move")
    parser.add_argument("--games", type=int, default=40)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    random.seed(0)
    part_a(args.games)
    for experiment in args.experiments.split(","):
        part_b(experiment, args.games)
    print("NODRAW CHECK " + ("FAILED: " + "; ".join(FAIL) if FAIL else "PASSED"), flush=True)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
