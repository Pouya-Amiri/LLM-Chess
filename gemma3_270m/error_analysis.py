#!/usr/bin/env python3
"""Move-quality (error) analysis of a finished benchmark run: Stockfish scores every model move.

    sbatch --export=ALL,RUN=logs/g3_270m/bench/<run> gemma3_270m/error_analysis.slurm

For every game in <run>/pgn, every position from the end of the frozen opening onwards is evaluated
once by an unrestricted Stockfish (dev-20260208, 1 thread, 64 MB hash, a fixed node budget, new hash
state per game), from the side to move. A model move's quality is the change of the model's winning
chance between the position before it and the position after it (the evaluation of the position
after, negated). This is the convention of Lichess's game analysis, and the definitions are Lichess's:

  win%(cp)       = 50 + 50 * (2 / (1 + exp(-0.00368208 * cp)) - 1), cp clamped to [-1000, 1000],
                   mate for the side = +1000, mate against = -1000
  win% loss      = max(0, win%_before - win%_after)
  inaccuracy / mistake / blunder:  win% loss >= 10 / 20 / 30
  move accuracy  = clamp(103.1668 * exp(-0.04354 * win% loss) - 3.1669, 0, 100)
  centipawn loss = max(0, cp_before - cp_after), both clamped to [-1000, 1000]

Also recorded per move: game phase (opening = before ply 20 unless already an endgame; endgame =
non-pawn material of both sides <= 26 pawns' worth (N, B = 3, R = 5, Q = 9); otherwise middlegame),
missed forced mate (mate for the model before, no longer after), allowed mate (no mate against before,
mate against after), and the Stockfish level. Opening moves (from benchmarks/openings_v1.tsv) are
not the model's and are skipped. Writes <out>/moves.jsonl.gz (one record per model move) and
<out>/summary.json (overall, by phase, by level, conversion of won positions).
"""
import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import bench as BM  # noqa: E402  (BE = bench_eval: opening suite loader)

VERSION = "gemma3-270m-error-analysis-v1"
PIECE = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
ENGINE = None


def win_pct(cp):
    cp = max(-1000, min(1000, cp))
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


def accuracy(loss):
    return max(0.0, min(100.0, 103.1668 * math.exp(-0.04354 * loss) - 3.1669))


def score_cp(score):
    """PovScore -> (cp clamped to +-1000, mate in n or None) from the side to move."""
    pov = score.relative
    mate = pov.mate()
    if mate is not None:
        return (1000 if mate > 0 else -1000), mate
    return max(-1000, min(1000, pov.score())), None


DRAWN = {"THREEFOLD_REPETITION", "FIVEFOLD_REPETITION", "FIFTY_MOVES", "SEVENTYFIVE_MOVES", "STALEMATE",
         "INSUFFICIENT_MATERIAL"}


def terminal_cp(board, termination):
    """Evaluation of the final position from the side to move, from how the game actually ended (the
    harness ends games on an occurred threefold/fifty-move count, which is_game_over() does not see)."""
    if termination == "CHECKMATE" or board.is_checkmate():
        return -1000, 0
    if termination in DRAWN:
        return 0, None
    return None


def phase(board, ply):
    material = sum(v * len(board.pieces(p, c)) for p, v in PIECE.items() for c in (chess.WHITE, chess.BLACK))
    if material <= 26:
        return "endgame"
    return "opening" if ply < 20 else "middlegame"


def init_worker(stockfish, nodes):
    global ENGINE, NODES
    ENGINE = chess.engine.SimpleEngine.popen_uci(stockfish)
    ENGINE.configure({"Threads": 1, "Hash": 64})
    NODES = nodes


def analyse_game(task):
    """task = (game index, PGN text, opening length). Returns per-move records."""
    index, text, opening_plies = task
    game = chess.pgn.read_game(__import__("io").StringIO(text))
    headers = game.headers
    model_white = not headers["White"].startswith("Stockfish")
    elo = int(re.search(r"UCI_Elo (\d+)", headers["White"] + headers["Black"]).group(1))
    moves = list(game.mainline_moves())
    board = game.board()
    for move in moves[:opening_plies]:
        board.push(move)
    token = object()  # one engine "game" per benchmark game: new hash state
    evals = []  # (cp, mate) from the side to move, for positions opening_plies .. end
    positions = []
    for ply in range(opening_plies, len(moves) + 1):
        final = terminal_cp(board, headers.get("Termination")) if ply == len(moves) else None
        if final is not None:
            evals.append(final)
        else:
            info = ENGINE.analyse(board, chess.engine.Limit(nodes=NODES), game=token)
            evals.append(score_cp(info["score"]))
        positions.append((board.copy(stack=False), ply))
        if ply < len(moves):
            board.push(moves[ply])
    records = []
    for k in range(len(moves) - opening_plies):
        before_board, ply = positions[k]
        if (before_board.turn == chess.WHITE) != model_white:
            continue
        cp_before, mate_before = evals[k]
        cp_after_opp, mate_after_opp = evals[k + 1]
        cp_after = -cp_after_opp
        mate_after = -mate_after_opp if mate_after_opp is not None else None
        if positions[k + 1][0].is_checkmate():
            cp_after, mate_after = 1000, 0  # the model delivered mate
        w_before, w_after = win_pct(cp_before), win_pct(cp_after)
        loss = max(0.0, w_before - w_after)
        records.append({
            "game": index, "case": headers["BenchmarkCase"], "elo": elo, "ply": ply,
            "fullmove": before_board.fullmove_number, "phase": phase(before_board, ply),
            "move": moves[ply].uci(), "cp_before": cp_before, "cp_after": cp_after,
            "mate_before": mate_before, "mate_after": mate_after,
            "win_before": w_before, "win_after": w_after, "win_loss": loss, "accuracy": accuracy(loss),
            "cp_loss": max(0, cp_before - cp_after),
            "missed_mate": bool(mate_before is not None and mate_before > 0 and not (mate_after is not None and mate_after >= 0)),
            "allowed_mate": bool(not (mate_before is not None and mate_before < 0) and mate_after is not None and mate_after < 0),
            "result": headers["Result"], "termination": headers.get("Termination"),
            "model_white": model_white,
        })
    return records


def summarise(records, games):
    def block(rows):
        n = len(rows)
        if not n:
            return {"moves": 0}
        cls = lambda t: sum(r["win_loss"] >= t for r in rows)  # noqa: E731
        return {"moves": n, "acpl": sum(r["cp_loss"] for r in rows) / n,
                "mean_win_loss": sum(r["win_loss"] for r in rows) / n,
                "accuracy": sum(r["accuracy"] for r in rows) / n,
                "inaccuracies_per_100": 100 * (cls(10) - cls(20)) / n,
                "mistakes_per_100": 100 * (cls(20) - cls(30)) / n,
                "blunders_per_100": 100 * cls(30) / n,
                "missed_mates": sum(r["missed_mate"] for r in rows),
                "allowed_mates": sum(r["allowed_mate"] for r in rows)}
    out = {"overall": block(records),
           "by_phase": {p: block([r for r in records if r["phase"] == p]) for p in ("opening", "middlegame", "endgame")},
           "by_level": {e: block([r for r in records if r["elo"] == e]) for e in sorted({r["elo"] for r in records})}}
    # conversion: games in which the model at some point stood at win% >= 90 (about +6.3 pawns or better)
    by_game = {}
    for r in records:
        by_game.setdefault(r["game"], []).append(r)
    won, first_blunder = {"games": 0, "won": 0, "drawn": 0, "lost": 0}, []
    for g, rows in by_game.items():
        rows.sort(key=lambda r: r["ply"])
        score = {"1-0": 1.0, "0-1": 0.0}.get(rows[0]["result"], 0.5)
        model_score = score if rows[0]["model_white"] else 1 - score
        if any(r["win_before"] >= 90 for r in rows):
            won["games"] += 1
            won["won" if model_score == 1 else "drawn" if model_score == 0.5 else "lost"] += 1
        fb = next((r["fullmove"] for r in rows if r["win_loss"] >= 30), None)
        if fb is not None:
            first_blunder.append(fb)
    first_blunder.sort()
    out["conversion_from_win90"] = won
    out["first_blunder_fullmove"] = {"games_with_blunder": len(first_blunder), "games": len(by_game),
                                     "median": first_blunder[len(first_blunder) // 2] if first_blunder else None}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="benchmark run directory (with pgn/ and meta.json)")
    parser.add_argument("--out", type=Path, default=None, help="default: logs/g3_270m/error_analysis/<run name>")
    parser.add_argument("--nodes", type=int, default=200_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-games", type=int, default=0, help="smoke tests only")
    parser.add_argument("--stockfish", default=str(ROOT / "Stockfish/src/stockfish"))
    args = parser.parse_args()
    out = args.out or ROOT / "logs/g3_270m/error_analysis" / args.run.name
    out.mkdir(parents=True, exist_ok=True)
    openings, suite_hash = BM.BE.load_opening_suite(ROOT / "benchmarks/openings_v1.tsv")
    plies = {o.opening_id: len(o.moves) for o in openings}
    plies["startpos"] = 0
    tasks = []
    for pgn in sorted((args.run / "pgn").glob("elo_*.pgn")):
        with open(pgn, encoding="utf-8") as handle:
            while (game := chess.pgn.read_game(handle)) is not None:
                tasks.append((len(tasks), str(game) + "\n", plies[game.headers["OpeningID"]]))
    if args.max_games:
        tasks = tasks[:args.max_games]
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, initializer=init_worker, initargs=(args.stockfish, args.nodes)) as pool:
        results = pool.map(analyse_game, tasks, chunksize=1)
    records = [r for rows in results for r in rows]
    with gzip.open(out / "moves.jsonl.gz", "wt") as handle:
        for r in records:
            handle.write(json.dumps(r) + "\n")
    meta = json.loads((args.run / "meta.json").read_text())
    summary = {"version": VERSION, "run": args.run.name, "experiment": meta["experiment"], "decoding": meta["decoding"],
               "model_dir": meta["model_dir"], "games": len(tasks), "nodes": args.nodes,
               "stockfish_sha256": hashlib.sha256(Path(args.stockfish).read_bytes()).hexdigest(),
               "opening_suite_sha256": suite_hash, "seconds": round(time.time() - t0, 1), **summarise(records, len(tasks))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("run", "games", "overall", "by_phase", "conversion_from_win90")}, indent=1))


if __name__ == "__main__":
    main()
