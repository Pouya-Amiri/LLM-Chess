#!/usr/bin/env python3
"""RL pool for mate-aware RL (rl_train_mate.py): the model's own game positions + elementary mating endgames.

Sources:
  games      distinct positions where the model was to move in its training games (play_games_rl.py), after the
             random opening plies (prepare_rl_pool.GameSampler: refuses benchmark PGNs, drops benchmark positions);
             a seeded random subset of --game-positions of them;
  synthetic  random legal K+Q vs K and K+R vs K positions, the strong side to move (not in check, not terminal),
             --synthetic-per-kind of each: the elementary conversions the models fail.
             Labelled EXACTLY from the 3-piece Syzygy tables (syzygy3/, Lichess mirror; sha256 in the config), not by
             Stockfish (at 2k-20k nodes and without tablebases it scores K+Q/K+R vs K at only +5-6 pawns):
             a move that mates -> [1, 10000]; a winning move -> [1, 10000 - d] with d = ceil((|DTZ after| + 1) / 2)
             moves (in KQK/KRK no pawn move or capture precedes mate, so DTZ = distance to mate); a drawing move
             (stalemate, losing the piece) -> [0.5, 0]. Same encoding as Stockfish's mate scores in the rest of the pool.
Every legal move of every position is scored by prepare_rl_pool.score_position, unchanged (forced-root Stockfish,
--eval-nodes, WDL expectation + centipawns with mate_score 10000, terminal moves scored exactly); scoring resumes
after a crash. Every position of every benchmark game is excluded, ignoring move counters. The split
is the SHA-256 FEN split of every other run. Output format = prepare_rl_pool's (train/validation.jsonl + manifest),
so rl_train_e1.load_pool reads it with all its checks.
"""
import argparse
import glob
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import chess
import chess.syzygy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.append(str(ROOT / "shared"))
import prepare_rl_pool as P  # noqa: E402
from fen_format import FORMAT_VERSION, normalize_fen  # noqa: E402

KINDS = {"KQK": chess.QUEEN, "KRK": chess.ROOK}
SYZYGY = ROOT / "syzygy3"


def tablebase_moves(board, tb):
    """Exact per-move labels for a K+Q/K+R vs K position, strong side to move."""
    moves = {}
    for move in sorted(board.legal_moves, key=chess.Move.uci):
        after = board.copy(stack=False)
        after.push(move)
        if after.is_checkmate():
            moves[move.uci()] = [1.0, 10000]
        elif after.is_stalemate() or after.is_insufficient_material():
            moves[move.uci()] = [0.5, 0]
        else:
            wdl, dtz = tb.probe_wdl(after), tb.probe_dtz(after)  # from the defender's (side to move's) view
            if wdl < 0:
                moves[move.uci()] = [1.0, 10000 - (abs(dtz) + 2) // 2]  # ceil((|dtz| + 1) / 2)
            elif wdl == 0:
                moves[move.uci()] = [0.5, 0]
            else:
                raise RuntimeError(f"defender wins after {move} in {board.fen()}?")
    return moves


def synthetic_positions(kind, count, rng, excluded, seen):
    piece, out, tries = KINDS[kind], [], 0
    while len(out) < count:
        tries += 1
        if tries > count * 200:
            raise RuntimeError(f"could not generate {count} {kind} positions")
        strong = rng.choice([chess.WHITE, chess.BLACK])
        squares = rng.sample(chess.SQUARES, 3)
        board = chess.Board(None)
        board.set_piece_at(squares[0], chess.Piece(chess.KING, strong))
        board.set_piece_at(squares[1], chess.Piece(piece, strong))
        board.set_piece_at(squares[2], chess.Piece(chess.KING, not strong))
        board.turn = strong
        board.fullmove_number = rng.randint(30, 80)
        if (not board.is_valid() or board.is_check() or board.is_game_over(claim_draw=True)
                or board.legal_moves.count() < 2 or board.epd() in excluded):
            continue
        key = normalize_fen(board.fen())
        if key in seen:
            continue
        seen.add(key)
        out.append(board.fen())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games-glob", required=True)
    parser.add_argument("--games-player", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--game-positions", type=int, default=100_000)
    parser.add_argument("--synthetic-per-kind", type=int, default=6_000)
    parser.add_argument("--eval-nodes", type=int, default=20_000)
    parser.add_argument("--stockfish-path", type=Path, default=ROOT / "Stockfish/src/stockfish")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--seed", type=int, default=20261105)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise RuntimeError(f"pool already complete: {out}")
    pgns = P.benchmark_pgns(ROOT)
    config = {"pool_version": P.POOL_VERSION, "format_version": FORMAT_VERSION, "builder": "build_pool_mate.py",
              "games_glob": args.games_glob, "games_player": args.games_player, "game_positions": args.game_positions,
              "synthetic_per_kind": args.synthetic_per_kind, "eval_nodes": args.eval_nodes, "seed": args.seed,
              "stockfish_sha256": P.sha256_file(args.stockfish_path),
              "syzygy_sha256": {p.name: P.sha256_file(p) for p in sorted(SYZYGY.glob("*.rtb*"))},
              "excluded_benchmark_pgns": {str(p.relative_to(ROOT)): P.sha256_file(p) for p in pgns}}
    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("partial pool was made with different settings; use a new output directory")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    excluded = P.benchmark_positions(pgns)
    print(f"Excluding {len(excluded)} positions from {len(pgns)} benchmark PGNs", flush=True)

    candidates_path = out / "candidates.jsonl"
    if not candidates_path.exists():
        rng = random.Random(args.seed)
        games = P.GameSampler(args.games_glob, args.games_player, excluded)
        print(f"{len(games.fens)} distinct game positions from {games.games} games ({games.excluded} benchmark positions dropped)",
              flush=True)
        rows, seen, rejected = [], set(), Counter()
        order = list(range(len(games.fens)))
        rng.shuffle(order)
        for i in order:
            board = chess.Board(chess.Board(games.fens[i]).fen())  # a FEN carries no history
            if not board.is_valid() or board.is_game_over(claim_draw=True) or board.legal_moves.count() < 2:
                rejected["terminal_or_forced"] += 1
                continue
            key = normalize_fen(board.fen())
            if key in seen:
                rejected["duplicate"] += 1
                continue
            seen.add(key)
            rows.append({"fen": board.fen(), "normalized_fen": key, "source": "games", "split": P.split_of(key)})
            if len(rows) == args.game_positions:
                break
        if len(rows) < args.game_positions:
            raise RuntimeError(f"only {len(rows)} usable game positions, wanted {args.game_positions}")
        for kind in KINDS:
            for fen in synthetic_positions(kind, args.synthetic_per_kind, rng, excluded, seen):
                key = normalize_fen(fen)
                rows.append({"fen": fen, "normalized_fen": key, "source": f"synthetic_{kind}", "split": P.split_of(key)})
        tmp = candidates_path.with_suffix(".partial")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        os.replace(tmp, candidates_path)
        print(f"Wrote {len(rows)} candidates ({dict(Counter(r['source'] for r in rows))}); rejected {dict(rejected)}", flush=True)

    scored_path = out / "scored.jsonl"
    P.score_candidates(args, candidates_path, scored_path)

    counts = {"train": Counter(), "validation": Counter()}
    paths = {s: out / f"{s}.jsonl" for s in counts}
    handles = {s: p.with_suffix(".partial").open("w") for s, p in paths.items()}
    seen = set()
    n_candidates = sum(1 for _ in candidates_path.open())
    tb = chess.syzygy.open_tablebase(str(SYZYGY))
    with scored_path.open() as source:
        for line in source:
            row = json.loads(line)
            board = chess.Board(row["fen"])
            if row["source"].startswith("synthetic_"):
                row["stockfish_moves"] = row["moves"]
                row["moves"] = tablebase_moves(board, tb)
                row["best_move"] = max(row["moves"], key=lambda u: (row["moves"][u][0], row["moves"][u][1]))
                row["label"] = "syzygy"
                if row["moves"][row["best_move"]][1] < 9000:
                    raise RuntimeError(f"tablebase finds no win in {row['fen']}")
                line = json.dumps(row) + "\n"
            if (row["normalized_fen"] in seen or P.split_of(row["normalized_fen"]) != row["split"]
                    or normalize_fen(board.fen()) != row["normalized_fen"] or not board.is_valid()
                    or board.epd() in excluded or set(row["moves"]) != {m.uci() for m in board.legal_moves}):
                raise RuntimeError(f"invalid scored row for {row['fen']}")
            seen.add(row["normalized_fen"])
            counts[row["split"]][row["source"]] += 1
            handles[row["split"]].write(line)
    for s, h in handles.items():
        h.close()
        os.replace(paths[s].with_suffix(".partial"), paths[s])
    if sum(sum(c.values()) for c in counts.values()) != n_candidates:
        raise RuntimeError("scored pool does not cover every candidate")
    manifest = {**config, "counts": {s: dict(c) for s, c in counts.items()},
                "sha256": {s: P.sha256_file(p) for s, p in paths.items()}, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Pool ready: {manifest['counts']}", flush=True)


if __name__ == "__main__":
    main()
