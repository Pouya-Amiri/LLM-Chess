#!/usr/bin/env python3
"""CPU self-test of bench.py (login-node safe, a few minutes; uses the finished e1 model on CPU).

    chess_env/bin/python gemma3_270m/bench_selftest.py
"""
import json
import math
import random
import sys
import tempfile
import types
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench as BM  # noqa: E402
from chess_vocab import ChessVocab  # noqa: E402

ROOT = HERE.parent
DATA = ROOT / "data" / "gemma3_270m"
torch.set_num_threads(4)


def check(condition, message):
    if not condition:
        raise SystemExit(f"FAIL: {message}")
    print(f"ok   {message}", flush=True)


# ------------------------------------------------------------------ A. exact training format
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(DATA / "tokenizer")


def encoder(experiment):
    """Policy with the encoding parts only (no model) for format checks."""
    p = BM.Policy.__new__(BM.Policy)
    p.experiment, p.chess_vocab, p.bos, p.eos, p.pad = experiment, experiment == "e4_fen_move_chess_vocab", 2, 1, 0
    if p.chess_vocab:
        p.vocab = ChessVocab()
    else:
        p.tok, p.newline = tok, tok("\n", add_special_tokens=False)["input_ids"]
    return p


g3 = BM._load("g3_prep", ROOT / "shared" / "prepare_data.py")
for bucket in (0, 1):
    source = pl.read_parquet(ROOT / f"buckets/lookup/bucket_{bucket:04d}.parquet", columns=["fen", "best_move"])
    norm = g3.normalize_fens(source.with_columns(pl.lit(5).alias("k")))["normalized_fen"].to_list()
    rows = [(f, b) for f, b, n in zip(source["fen"], source["best_move"], norm) if g3.split_for(g3.digest(n)) == "validation"][:1500]
    fen_same = sum(BM.normalize_fen(chess.Board(f).fen()) == BM.normalize_fen(f) for f, _ in rows)
    check(fen_same == len(rows), f"bucket {bucket}: python-chess FEN normalizes like the source FEN in {fen_same}/{len(rows)} validation positions")
    for experiment in [e for e in BM.EXPERIMENTS if e not in (BM.E2, BM.E5, BM.E0, BM.E0P, BM.G4E1)]:  # e2's prompt depends on its own list: check_bench_model.py
        d = DATA / experiment / "validation_tokens"
        t = np.load(d / f"bucket_{bucket:04d}_tokens.npy", mmap_mode="r")
        o = np.load(d / f"bucket_{bucket:04d}_offsets.npy", mmap_mode="r")
        enc, ok = encoder(experiment), 0
        for i, (fen, best) in enumerate(rows):
            stored = t[int(o[i]):int(o[i + 1])].tolist()
            prompt, (completion,) = enc.encode(chess.Board(fen), [best])
            sequence = prompt + completion
            ok += stored[:len(sequence)] == sequence and (experiment == "e3_fen_move_next_fen" or stored == sequence)
        check(ok == len(rows), f"bucket {bucket} {experiment}: benchmark prompt + best-move completion == stored training tokens in {ok}/{len(rows)}")

# ------------------------------------------------------------------ B. scoring
policy = BM.Policy("e1_fen_move", ROOT / "ckpt/gemma3-270m/e1_fen_move", DATA / "tokenizer", "cpu")
boards = [chess.Board(f) for f, _ in rows[:4]] + [chess.Board()]
worst = 0.0
for board in boards:
    ucis = sorted(m.uci() for m in board.legal_moves)
    prompt, completions = policy.encode(board, ucis)
    batched = policy.score(prompt, completions)
    for uci, completion, value in zip(ucis[:8], completions[:8], batched[:8]):
        ids = torch.tensor([prompt + completion])
        with torch.no_grad():
            logp = torch.log_softmax(policy.model(input_ids=ids).logits[0].float(), -1)  # stock forward, no padding
        single = sum(float(logp[len(prompt) + k - 1, tokid]) for k, tokid in enumerate(completion))
        worst = max(worst, abs(single - value))
    chosen, info = policy.choose_legal(board)
    check(chosen == ucis[int(np.argmax(batched))] and info["legal_mass"] <= 1.0 + 1e-6,
          f"choose_legal plays the arg-max legal move ({chosen}); legal probability mass {info['legal_mass']:.3f} <= 1")
check(worst < 1e-4, f"batched padded scoring == unpadded stock-forward scoring (max |Δ log p| {worst:.1e})")

# ------------------------------------------------------------------ C. game-end rules
def play(board, moves):
    for m in moves:
        board.push_uci(m)
    return board

b = play(chess.Board(), ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"])
check(BM.BE.game_outcome(b) is None and b.is_game_over(claim_draw=True),
      "a repetition that could merely be claimed does NOT end the game")
b.push_uci("f6g8")
check(BM.BE.game_outcome(b).termination == chess.Termination.THREEFOLD_REPETITION, "an actual threefold repetition is a draw")
b = play(chess.Board(), ["g1f3", "g8f6", "f3g1", "f6g8"] * 4)
check(BM.BE.game_outcome(b).termination in (chess.Termination.FIVEFOLD_REPETITION, chess.Termination.THREEFOLD_REPETITION),
      "fivefold repetition ends the game")
fifty = chess.Board("8/8/4k3/8/8/4K3/4R3/8 w - - 99 80")
check(BM.BE.game_outcome(fifty) is None and fifty.can_claim_fifty_moves(), "a fifty-move draw that is only claimable does not end the game")
fifty.push_uci("e2e1")
check(BM.BE.game_outcome(fifty).termination == chess.Termination.FIFTY_MOVES, "an actual fifty-move count is a draw")
check(BM.BE.game_outcome(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")).termination == chess.Termination.STALEMATE, "stalemate is a draw")
mate = BM.BE.game_outcome(play(chess.Board(), ["f2f3", "e7e5", "g2g4", "d8h4"]))
check(mate.termination == chess.Termination.CHECKMATE and mate.winner == chess.BLACK, "checkmate gives the right winner")
check(BM.skill_pick_depth(1320) == 1 and BM.skill_pick_depth(3190) == 19, "Stockfish pick depth: UCI_Elo 1320 -> 1, 3190 -> 19")

# ------------------------------------------------------------------ D. two real games vs Stockfish (short clock)
args = types.SimpleNamespace(seed=42, experiment="e1_fen_move", sf_clock=20.0, sf_inc=0.2, max_plies=600)
openings, _ = BM.BE.load_opening_suite(ROOT / "benchmarks/openings_v1.tsv")
schedule = BM.BE.build_game_schedule(2, 2, openings)
engine = BM.BE.create_stockfish(str(ROOT / "Stockfish/src/stockfish"), BM.BE.OpponentSpec("elo", 1320), threads=1, hash_mb=16)
try:
    for case in (schedule[0], schedule[3]):
        record, game = BM.play_game(policy, engine, 1320, case, "legal", args, "test")
        replay, checked, mismatches = game.board(), 0, 0
        for move in game.mainline_moves():
            if replay.ply() >= len(case.opening.moves if case.opening else ()) and \
                    (replay.turn == chess.WHITE) == case.gemma_is_white:
                checked += 1
                mismatches += policy.choose_legal(replay)[0] != move.uci()
            replay.push(move)
        check(mismatches == 0 and checked == record["model_moves"] and record["termination"] is not None,
              f"game {case.case_id}: {record['termination']} after {record['plies']} plies, score {record['score']}; "
              f"all {checked} model moves re-derived from the PGN; Stockfish moves below pick depth: {record['sf_shallow']}")
finally:
    engine.quit()

# ------------------------------------------------------------------ E. Elo fit recovers known ratings
rng = random.Random(0)
for true in (1000.0, 1500.0, 1800.0, 2200.0, 2600.0, 3000.0):  # bench_eval's Newton fit gives NaN from ~1800 up
    levels = {}
    for elo in BM.ELOS:
        p_win = 1 / (1 + 10 ** ((elo - true) / 400))
        levels[elo] = [{"score": 1.0 if rng.random() < p_win else 0.0, "termination": "CHECKMATE"} for _ in range(100)]
    estimate, ci = BM.joint(levels)
    check(abs(estimate - true) < 3 * ci, f"joint Elo fit recovers a simulated {true:.0f}-rated player: {estimate:.0f} ± {ci:.0f}")
    if true == 1500.0:
        results = [{"mode": "elo", "target_value": e, **dict(zip(("wins", "draws", "losses"), BM.level_counts(r)))}
                   for e, r in levels.items()]
        newton = BM.BE.estimate_joint_elo(results)
        check(abs(newton[0] - estimate) < 1e-6 and abs(newton[1] - ci) < 1e-6,
              f"bisection fit == bench_eval's Newton fit where Newton converges ({estimate:.3f} vs {newton[0]:.3f})")
print("ALL BENCH CHECKS PASSED")
