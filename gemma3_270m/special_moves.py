#!/usr/bin/env python3
"""Castling, promotion and en passant: how often they are in the training data, and how well the models play them.

  data --bucket N   one lookup bucket (buckets/lookup/bucket_N.parquet, the per-FEN best moves every SFT model was
                    trained on): exact counts of best moves that are castling / promotion (by piece) / en passant, per
                    split (the SHA-256 FEN split of every experiment); on every --sample-every-th row, how often each
                    kind is LEGAL and how often it is the best move then; and the first --keep validation positions
                    per kind whose best move is of that kind (the held-out evaluation set)
  merge             all buckets -> logs/g3_270m/special_moves/data_summary.json + eval_positions.jsonl
  eval --model M    one model on the held-out evaluation set with bench.py's own legal decoding (and greedy, where
                    defined): top-1 per kind, probability the model gives the best move, how often it plays a special
                    move of the same kind at all
  games             every benchmark run (logs/g3_270m/bench/<run>/pgn): per run, for the model's moves, how often each
                    kind was legal and how often the model played it; the same for Stockfish as a reference
Detection (python-chess): castling = Board.is_castling, promotion = move.promotion, en passant = Board.is_en_passant.
"""
import argparse
import glob
import gzip
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import chess
import chess.pgn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "logs/g3_270m/special_moves"
KINDS = ("castling_short", "castling_long", "promotion_q", "promotion_n", "promotion_r", "promotion_b", "en_passant")


def kind_of(board, move):
    if board.is_castling(move):
        return "castling_short" if chess.square_file(move.to_square) == 6 else "castling_long"
    if move.promotion:
        return "promotion_" + chess.piece_symbol(move.promotion)
    if board.is_en_passant(move):
        return "en_passant"
    return None


def legal_kinds(board):
    return {k for m in board.legal_moves if (k := kind_of(board, m))}


# ----------------------------------------------------------------------------- data
def data(args):
    import polars as pl
    sys.path.insert(0, str(ROOT / "shared"))
    import prepare_data as g3
    frame = g3.normalize_fens(pl.read_parquet(ROOT / f"buckets/lookup/bucket_{args.bucket:04d}.parquet",
                                              columns=["fen", "best_move"]))
    best = {s: Counter() for s in ("train", "validation")}
    rows = {s: 0 for s in best}
    avail, avail_best, sampled = Counter(), Counter(), 0
    keep = defaultdict(list)
    for i, (fen, mv, norm) in enumerate(zip(frame["fen"], frame["best_move"], frame["normalized_fen"])):
        split = g3.split_for(g3.digest(norm))
        rows[split] += 1
        cheap = len(mv) == 5 or mv in ("e1g1", "e1c1", "e8g8", "e8c8") or fen.split()[3] != "-"
        sample = i % args.sample_every == 0
        if not (cheap or sample):
            continue
        board = chess.Board(fen)
        move = chess.Move.from_uci(mv)
        k = kind_of(board, move)
        if k:
            best[split][k] += 1
            if split == "validation" and len(keep[k.split("_")[0] if k.startswith("castling") else k]) < args.keep:
                keep[k.split("_")[0] if k.startswith("castling") else k].append({"fen": fen, "best": mv, "kind": k})
        if sample:
            sampled += 1
            lk = legal_kinds(board)
            for x in lk:
                avail[x] += 1
                if k == x:
                    avail_best[x] += 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"bucket_{args.bucket:04d}.json").write_text(json.dumps({
        "bucket": args.bucket, "rows": rows, "best": best, "sampled": sampled, "sample_every": args.sample_every,
        "legal_in_sample": avail, "legal_and_best_in_sample": avail_best, "keep": keep}) + "\n")
    print(f"bucket {args.bucket}: {rows} rows, best {dict(best['train'])}", flush=True)


def merge(args):
    files = sorted(OUT.glob("bucket_*.json"))
    if len(files) != 512:
        raise SystemExit(f"only {len(files)} of 512 buckets done")
    tot = {"rows": Counter(), "best_train": Counter(), "best_validation": Counter(), "sampled": 0,
           "legal_in_sample": Counter(), "legal_and_best_in_sample": Counter()}
    keep = defaultdict(list)
    for f in files:
        d = json.loads(f.read_text())
        tot["rows"].update(d["rows"])
        tot["best_train"].update(d["best"]["train"])
        tot["best_validation"].update(d["best"]["validation"])
        tot["sampled"] += d["sampled"]
        tot["legal_in_sample"].update(d["legal_in_sample"])
        tot["legal_and_best_in_sample"].update(d["legal_and_best_in_sample"])
        for k, v in d["keep"].items():
            keep[k] += v
    rng = random.Random(20261221)
    positions = []
    for k, v in sorted(keep.items()):
        rng.shuffle(v)
        positions += v[:args.keep_total]
    (OUT / "eval_positions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in positions))
    summary = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in tot.items()}
    summary["eval_positions"] = dict(Counter(p["kind"].split("_")[0] if p["kind"].startswith("castling") else p["kind"]
                                             for p in positions))
    (OUT / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


# ----------------------------------------------------------------------------- eval
MODELS = {
    "e1": ("e1_fen_move", "ckpt/gemma3-270m/e1_fen_move"), "e2": ("e2_fen_k_moves", "ckpt/gemma3-270m/e2_fen_k_moves"),
    "e3": ("e3_fen_move_next_fen", "ckpt/gemma3-270m/e3_fen_move_next_fen"),
    "e4": ("e4_fen_move_chess_vocab", "ckpt/gemma3-270m/e4_fen_move_chess_vocab"),
    "e5": ("e5_fen_action_value", "ckpt/gemma3-270m/e5_fen_action_value"),
    "e4mate": ("e4_fen_move_chess_vocab", "ckpt/gemma3-270m-rl/e4_mate_r1/final"),
    "e6mix": ("e1_fen_move", "ckpt/gemma3-270m/e6_e1_nl_mix"),
}


def evaluate(args):
    import numpy as np
    import torch
    sys.path.insert(0, str(HERE))
    import bench as BM
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    exp, mdir = MODELS[args.model]
    pol = BM.Policy(exp, str(ROOT / mdir), str(ROOT / "data/gemma3_270m/tokenizer"), "cpu")
    positions = [json.loads(l) for l in (OUT / "eval_positions.jsonl").open()]
    res = defaultdict(Counter)
    records = []
    for p in positions:
        board = chess.Board(p["fen"])
        group = "castling" if p["kind"].startswith("castling") else p["kind"]
        ucis = sorted(m.uci() for m in board.legal_moves)
        move, info = pol.choose_legal(board)
        played_kind = kind_of(board, chess.Move.from_uci(move))
        rec = {"fen": p["fen"], "kind": p["kind"], "best": p["best"], "legal": move,
               "legal_top1": move == p["best"], "legal_same_kind": bool(played_kind) and
               (played_kind.startswith("castling") if group == "castling" else played_kind == p["kind"])}
        if exp not in (BM.E5, BM.E2):  # probability of the best move among the legal moves
            scores = np.array(pol.move_scores(board, ucis))
            pr = np.exp(scores - scores.max())
            pr /= pr.sum()
            rec["p_best"] = float(pr[ucis.index(p["best"])])
        if exp != BM.E5:
            g, ginfo = pol.choose_greedy(board, random.Random(0))
            rec.update(greedy=g, greedy_top1=g == p["best"], greedy_fallback=ginfo["source"] == "random_fallback")
        records.append(rec)
        r = res[group]
        r["n"] += 1
        r["legal_top1"] += rec["legal_top1"]
        r["legal_same_kind"] += rec["legal_same_kind"]
        r["p_best_sum"] += rec.get("p_best", 0.0)
        r["greedy_top1"] += rec.get("greedy_top1", False)
        r["greedy_fallback"] += rec.get("greedy_fallback", False)
    out = {"model": args.model, "experiment": exp, "model_dir": mdir,
           "by_kind": {k: {"n": v["n"], "legal_top1": v["legal_top1"] / v["n"], "legal_same_kind": v["legal_same_kind"] / v["n"],
                           "p_best": v["p_best_sum"] / v["n"] if exp not in (BM.E5, BM.E2) else None,
                           "greedy_top1": v["greedy_top1"] / v["n"] if exp != BM.E5 else None,
                           "greedy_fallback": v["greedy_fallback"] / v["n"] if exp != BM.E5 else None}
                       for k, v in res.items()}}
    (OUT / f"eval_{args.model}.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / f"eval_{args.model}_records.jsonl.gz").write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in records).encode()))
    print(json.dumps(out, indent=1), flush=True)


# ----------------------------------------------------------------------------- games
def one_run(run_dir):
    stats = {"model": defaultdict(Counter), "stockfish": defaultdict(Counter), "games": 0}
    for pgn in sorted(glob.glob(f"{run_dir}/pgn/*.pgn")):
        with open(pgn) as h:
            while (game := chess.pgn.read_game(h)) is not None:
                stats["games"] += 1
                model_white = "Stockfish" not in game.headers.get("White", "")
                board = game.board()
                for move in game.mainline_moves():
                    side = "model" if (board.turn == chess.WHITE) == model_white else "stockfish"
                    lk = legal_kinds(board)
                    k = kind_of(board, move)
                    groups = {("castling" if x.startswith("castling") else "promotion" if x.startswith("promotion") else x) for x in lk}
                    for g in groups:
                        stats[side][g]["legal"] += 1
                    if k:
                        g = "castling" if k.startswith("castling") else "promotion" if k.startswith("promotion") else k
                        stats[side][g]["played"] += 1
                        stats[side][g]["played_when_legal"] += g in groups
                        if k.startswith("promotion"):
                            stats[side]["promotion_piece"][k] += 1
                    board.push(move)
    return {"run": Path(run_dir).name, "games": stats["games"],
            **{side: {g: dict(c) for g, c in stats[side].items()} for side in ("model", "stockfish")}}


def games(args):
    from multiprocessing import Pool
    runs = sorted(d for d in glob.glob(str(ROOT / "logs/g3_270m/bench/*_[0-9]*")) if os.path.exists(f"{d}/summary.json"))
    with Pool(args.workers) as pool:
        out = pool.map(one_run, runs)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "games_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in out:
        m = r["model"]
        print(r["run"], {g: (v.get("played", 0), v.get("legal", 0)) for g, v in m.items() if g != "promotion_piece"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("data", "merge", "eval", "games"))
    parser.add_argument("--bucket", type=int)
    parser.add_argument("--model", choices=sorted(MODELS))
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--keep", type=int, default=20, help="data: validation positions kept per kind and bucket")
    parser.add_argument("--keep-total", type=int, default=500, help="merge: evaluation positions per kind")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    {"data": data, "merge": merge, "eval": evaluate, "games": games}[args.command](args)


if __name__ == "__main__":
    main()
