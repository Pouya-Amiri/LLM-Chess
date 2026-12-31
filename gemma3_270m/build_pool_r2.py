#!/usr/bin/env python3
"""RL pool for round 2 (rl_train_r2.py): where the model went wrong in its own games, labelled by a much deeper
search, plus exact tablebase labels for every position with at most 5 pieces.

Stages (each writes its file once, so a crashed job resumes at the stage it was in):
  1 extract   every position after the random opening plies where the model (player name contains --games-player)
              was to move in its training games (play_games_rl.py), with the move it played; distinct positions,
              every benchmark position excluded (ignoring move counters), as in prepare_rl_pool.GameSampler.
  2 screen    Stockfish at --screen-nodes on the root, and on the played move if it differs from Stockfish's best:
              the played move's win% loss (Lichess win%, as error_analysis.py). Positions with <= 5 pieces and no
              castling rights skip this: they are labelled exactly in stage 4.
  3 select    "mistake" = loss >= --mistake-threshold (all of them, up to --max-mistakes); "ordinary" = a seeded sample
              of the rest (--ordinary); "endings" = every <= 5-piece game position + synthetic tablebase positions
              (--synthetic, by material, side to move random, only positions whose best result is a win or a draw and
              where some legal move changes that result or is slower to win). A seeded held-out set (--heldout-*) is
              taken from the TRAIN split before training and never trained on (the SHA-256 validation split is only 1%).
  4 label     Stockfish rows: every legal move by forced-root search at --shallow-nodes, then the --deep-top best moves
              and the played move again at --deep-nodes (1M), and repeatedly any shallow-scored move that still beats
              every deep-scored one, so the best move's label is always deep. Same POV / WDL / mate encoding as
              prepare_rl_pool.score_position (mate_score 10000; terminal moves exact).
              Tablebase rows (syzygy345/, Lichess mirror, sha256 in the config): reward_r2's [wdl, d] per move, with the
              fifty-move counter applied, and "moves" = [1, 10000 - d] / [0.5, 0] / [0, -10000 + d] for compatibility.
Output: train.jsonl, validation.jsonl (prepare_rl_pool format + "stratum", "label", "tb", "screen"), heldout.jsonl,
manifest.json (counts, sha256). rl_train_e1.load_pool reads train/validation with all its checks.
"""
import argparse
import glob
import json
import math
import multiprocessing
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import chess.syzygy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.append(str(ROOT / "shared"))
import prepare_rl_pool as P  # noqa: E402
import reward_r2 as RW  # noqa: E402
from fen_format import FORMAT_VERSION, normalize_fen  # noqa: E402

SYZYGY = ROOT / "syzygy345"
BUILDER_VERSION = "gemma3-270m-rl-pool-r2-v1"
SYNTHETIC = {  # strong side's pieces (besides the king) vs the weak side's
    "KQvK": ("Q", ""), "KRvK": ("R", ""), "KPvK": ("P", ""), "KQvKP": ("Q", "P"), "KRvKP": ("R", "P"),
    "KRPvKR": ("RP", "R"), "KBNvK": ("BN", ""), "KQvKR": ("Q", "R"), "KPvKP": ("P", "P"), "KRvKB": ("R", "B"),
    "KRvKN": ("R", "N"), "KBPvK": ("BP", ""),
}
PIECES = {"P": chess.PAWN, "N": chess.KNIGHT, "B": chess.BISHOP, "R": chess.ROOK, "Q": chess.QUEEN}


def win_pct(cp):
    cp = max(-1000, min(1000, cp))
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


def tb_eligible(board):
    return chess.popcount(board.occupied) <= 5 and not board.castling_rights


# ----------------------------------------------------------------------------- tablebase labels
def tablebase_moves(board, tb):
    """{uci: [wdl, d]} from the mover's view (reward_r2 docstring), and the prepare_rl_pool-style "moves"."""
    out, moves = {}, {}
    for move in sorted(board.legal_moves, key=chess.Move.uci):
        after = board.copy(stack=False)
        after.push(move)
        if after.is_checkmate():
            wdl, d = 2, 0
        elif after.is_stalemate() or after.is_insufficient_material():
            wdl, d = 0, 0
        else:
            wdl_o, dtz_o = tb.probe_wdl(after), tb.probe_dtz(after)
            wdl = -wdl_o
            zeroing = board.is_zeroing(move)
            d = 1 if zeroing else abs(dtz_o) + 1
            clock = 0 if zeroing else board.halfmove_clock + 1
            if wdl == 2 and clock + abs(dtz_o) > 100:
                wdl = 1  # the win needs more plies than the fifty-move counter leaves: a draw in our games
            if wdl == -2 and clock + abs(dtz_o) > 100:
                wdl = -1
        out[move.uci()] = [wdl, d]
        res = RW.result(wdl)
        moves[move.uci()] = [1.0, 10000 - d] if res == RW.WIN else [0.0, -10000 + d] if res == RW.LOSS else [0.5, 0]
    return out, moves


def informative(tbm, pawns):
    """The position teaches something: its best result is a win or draw, and some move is worse than the best."""
    r = RW.tb_rewards(tbm, sorted(tbm), pawns)
    best = max(RW.result(w) for w, _ in tbm.values())
    return best != RW.LOSS and min(r) < 1.0


def synthetic_positions(kind, count, rng, tb, excluded, seen):
    strong_pieces, weak_pieces = SYNTHETIC[kind]
    out, tries = [], 0
    while len(out) < count:
        tries += 1
        if tries > count * 400:
            raise RuntimeError(f"could not generate {count} {kind} positions")
        strong = rng.choice([chess.WHITE, chess.BLACK])
        board = chess.Board(None)
        placed = [(chess.KING, strong), (chess.KING, not strong)] + \
                 [(PIECES[c], strong) for c in strong_pieces] + [(PIECES[c], not strong) for c in weak_pieces]
        squares = rng.sample(chess.SQUARES, len(placed))
        if any(p == chess.PAWN and chess.square_rank(s) in (0, 7) for (p, _), s in zip(placed, squares)):
            continue
        for (piece, color), square in zip(placed, squares):
            board.set_piece_at(square, chess.Piece(piece, color))
        board.turn = rng.choice([chess.WHITE, chess.BLACK])
        board.halfmove_clock = 0
        board.fullmove_number = rng.randint(30, 80)
        if (not board.is_valid() or board.is_game_over(claim_draw=True) or board.legal_moves.count() < 2
                or board.epd() in excluded):
            continue
        key = normalize_fen(board.fen())
        if key in seen:
            continue
        tbm, _ = tablebase_moves(board, tb)
        if not informative(tbm, "P" in strong_pieces + weak_pieces):
            continue
        seen.add(key)
        out.append(board.fen())
    return out


# ----------------------------------------------------------------------------- Stockfish workers
_ENGINE = None
_ARGS = None


def _init(stockfish, args):
    global _ENGINE, _ARGS
    _ENGINE = chess.engine.SimpleEngine.popen_uci(stockfish, timeout=P.ENGINE_TIMEOUT)
    P.configure_engine(_ENGINE)
    _ARGS = args


def _cp(info, board):
    return int(info["score"].pov(board.turn).score(mate_score=10000))


def screen(row):
    board = chess.Board(row["fen"])
    limit = chess.engine.Limit(nodes=_ARGS["screen_nodes"])
    info = _ENGINE.analyse(board, limit, game=row["normalized_fen"] + ":screen")
    best_move, best_cp = info["pv"][0].uci(), _cp(info, board)
    played = row["played"]
    if played == best_move:
        played_cp = best_cp
    else:
        after = board.copy(stack=False)
        after.push(chess.Move.from_uci(played))
        if after.is_game_over(claim_draw=True):
            played_cp = P._terminal_score(after, board.turn)[1]
        else:
            info = _ENGINE.analyse(board, limit, root_moves=[chess.Move.from_uci(played)], game=row["normalized_fen"] + ":played")
            played_cp = _cp(info, board)
    return {**row, "screen": {"best": best_move, "best_cp": best_cp, "played_cp": played_cp,
                              "loss": max(0.0, win_pct(max(best_cp, played_cp)) - win_pct(played_cp))}}


def _search(board, move, nodes, key):
    after = board.copy(stack=False)
    after.push(move)
    if after.is_game_over(claim_draw=True):
        return list(P._terminal_score(after, board.turn))
    info = _ENGINE.analyse(board, chess.engine.Limit(nodes=nodes), root_moves=[move], game=key)
    if not info.get("pv") or info["pv"][0] != move:
        raise RuntimeError(f"Stockfish did not search forced move {move.uci()} in {board.fen()}")
    pov = info["score"].pov(board.turn)
    wdl = info["wdl"].pov(board.turn) if "wdl" in info else pov.wdl(model="sf", ply=board.ply())
    return [round(float(wdl.expectation()), 6), int(pov.score(mate_score=10000))]


def label_stockfish(row):
    board = chess.Board(row["fen"])
    legal = sorted(board.legal_moves, key=chess.Move.uci)
    moves = {m.uci(): _search(board, m, _ARGS["shallow_nodes"], row["normalized_fen"]) for m in legal}
    order = sorted(moves, key=lambda u: (moves[u][0], moves[u][1]), reverse=True)
    deep = set(order[:_ARGS["deep_top"]]) | ({row["played"]} if row.get("played") in moves else set())
    for u in sorted(deep):
        moves[u] = _search(board, chess.Move.from_uci(u), _ARGS["deep_nodes"], row["normalized_fen"] + ":deep")
    while True:  # the best label must come from the deep search
        best_deep = max((moves[u][0], moves[u][1]) for u in deep)
        better = sorted(u for u in moves if u not in deep and (moves[u][0], moves[u][1]) > best_deep)
        if not better:
            break
        for u in better:
            moves[u] = _search(board, chess.Move.from_uci(u), _ARGS["deep_nodes"], row["normalized_fen"] + ":deep")
            deep.add(u)
    best = max(moves, key=lambda u: (moves[u][0], moves[u][1]))
    return {**row, "label": "stockfish", "moves": moves, "best_move": best, "deep_moves": sorted(deep)}


def run_pool(fn, rows, out_path, args, what):
    """imap over rows in order with resume; out_path gets one JSON line per row, in input order."""
    done = 0
    if out_path.exists():
        data = out_path.read_bytes()
        if data and not data.endswith(b"\n"):
            with out_path.open("r+b") as handle:
                handle.truncate(data.rfind(b"\n") + 1)
        with out_path.open() as handle:
            for done, line in enumerate(handle, start=1):
                if json.loads(line)["normalized_fen"] != rows[done - 1]["normalized_fen"]:
                    raise RuntimeError(f"{out_path} does not follow its input")
    remaining = rows[done:]
    print(f"{what}: {len(remaining)} of {len(rows)} positions with {args.workers} workers", flush=True)
    if not remaining:
        return
    started = time.time()
    settings = {k: getattr(args, k) for k in ("screen_nodes", "shallow_nodes", "deep_nodes", "deep_top")}
    with multiprocessing.get_context("spawn").Pool(args.workers, initializer=_init,
                                                   initargs=(str(args.stockfish_path), settings)) as pool, \
            out_path.open("a") as out:
        for count, row in enumerate(pool.imap(fn, remaining, chunksize=1), start=1):
            out.write(json.dumps(row) + "\n")
            if count % 500 == 0 or count == len(remaining):
                out.flush()
                rate = count / (time.time() - started)
                print(f"{what} {done + count}/{len(rows)} ({rate:.2f}/s, ETA {(len(remaining) - count) / rate / 60:.0f} min)",
                      flush=True)


def read_jsonl(path):
    return [json.loads(line) for line in path.open()]


def write_jsonl(path, rows):
    tmp = path.with_suffix(".partial")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games-glob", required=True)
    parser.add_argument("--games-player", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--screen-nodes", type=int, default=100_000)
    parser.add_argument("--shallow-nodes", type=int, default=20_000)
    parser.add_argument("--deep-nodes", type=int, default=1_000_000)
    parser.add_argument("--deep-top", type=int, default=5)
    parser.add_argument("--mistake-threshold", type=float, default=6.0, help="win%% loss of the played move")
    parser.add_argument("--max-mistakes", type=int, default=30_000)
    parser.add_argument("--ordinary", type=int, default=30_000)
    parser.add_argument("--synthetic-per-kind", type=int, default=1_500)
    parser.add_argument("--max-game-endings", type=int, default=20_000)
    parser.add_argument("--heldout-mistakes", type=int, default=1_500)
    parser.add_argument("--heldout-ordinary", type=int, default=1_500)
    parser.add_argument("--heldout-endings", type=int, default=1_000)
    parser.add_argument("--max-positions", type=int, default=0, help="smoke tests only: use the first N extracted positions")
    parser.add_argument("--stockfish-path", type=Path, default=ROOT / "Stockfish/src/stockfish")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--seed", type=int, default=20261107)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise RuntimeError(f"pool already complete: {out}")
    pgns = P.benchmark_pgns(ROOT)
    config = {"pool_version": P.POOL_VERSION, "builder": BUILDER_VERSION, "format_version": FORMAT_VERSION,
              **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k not in ("workers", "output_dir")},
              "stockfish_sha256": P.sha256_file(args.stockfish_path),
              "syzygy_sha256": {p.name: P.sha256_file(p) for p in sorted(SYZYGY.glob("*.rtb*"))},
              "excluded_benchmark_pgns": {str(p.relative_to(ROOT)): P.sha256_file(p) for p in pgns}}
    if len(config["syzygy_sha256"]) != 290:
        raise RuntimeError(f"expected the 290 files of the 3-4-5-piece Syzygy tables in {SYZYGY}")
    cpath = out / "config.json"
    if cpath.exists() and json.loads(cpath.read_text()) != config:
        raise RuntimeError("partial pool was made with different settings; use a new output directory")
    cpath.write_text(json.dumps(config, indent=2) + "\n")
    excluded = P.benchmark_positions(pgns)
    tb = chess.syzygy.open_tablebase(str(SYZYGY))
    print(f"Excluding {len(excluded)} positions from {len(pgns)} benchmark PGNs", flush=True)

    # 1 extract
    extract_path = out / "extracted.jsonl"
    if not extract_path.exists():
        rows, seen, stats = [], set(), Counter()
        for path in sorted(glob.glob(args.games_glob)):
            with open(path) as handle:
                while (game := chess.pgn.read_game(handle)) is not None:
                    if "BenchmarkCase" in game.headers:
                        raise RuntimeError(f"{path} is a benchmark PGN")
                    stats["games"] += 1
                    colors = {c for c, n in ((chess.WHITE, game.headers["White"]), (chess.BLACK, game.headers["Black"]))
                              if args.games_player in n}
                    if len(colors) != 1:
                        raise RuntimeError(f"{path}: the model must play exactly one side")
                    skip = int(game.headers.get("OpeningPly", "0") or 0)
                    board = game.board()
                    for ply, move in enumerate(game.mainline_moves()):
                        if ply >= skip and board.turn in colors:
                            pos = chess.Board(board.fen())  # a FEN carries no history, as the model sees it
                            key = normalize_fen(pos.fen())
                            if board.epd() in excluded:
                                stats["benchmark_dropped"] += 1
                            elif key in seen:
                                stats["duplicate"] += 1
                            elif pos.legal_moves.count() < 2:
                                stats["forced"] += 1
                            else:
                                seen.add(key)
                                rows.append({"fen": pos.fen(), "normalized_fen": key, "played": move.uci(),
                                             "split": P.split_of(key), "tb_eligible": tb_eligible(pos),
                                             "game": f"{Path(path).parent.name}:{game.headers.get('TrainingGame')}", "ply": ply})
                        board.push(move)
        write_jsonl(extract_path, rows)
        print(f"Extracted {len(rows)} positions; {dict(stats)}", flush=True)
    rows = read_jsonl(extract_path)
    if args.max_positions:
        rows = rows[:args.max_positions]

    # 2 screen
    screen_path = out / "screened.jsonl"
    to_screen = [r for r in rows if not r["tb_eligible"]]
    run_pool(screen, to_screen, screen_path, args, "screen")
    screened = read_jsonl(screen_path)

    # 3 select (seeded); held-out sets from the train split only
    rng = random.Random(args.seed)
    selected_path = out / "selected.jsonl"
    if not selected_path.exists():
        mistakes = [r for r in screened if r["screen"]["loss"] >= args.mistake_threshold]
        ordinary = [r for r in screened if r["screen"]["loss"] < args.mistake_threshold]
        rng.shuffle(mistakes)
        rng.shuffle(ordinary)
        endings = [r for r in rows if r["tb_eligible"]]
        n_endings = len(endings)
        rng.shuffle(endings)
        endings = endings[:args.max_game_endings]
        chosen = []
        for rs, stratum, n_train, n_held in ((mistakes, "mistake", args.max_mistakes, args.heldout_mistakes),
                                             (ordinary, "ordinary", args.ordinary, args.heldout_ordinary)):
            held = [r for r in rs if r["split"] == "train"][:n_held]
            held_keys = {r["normalized_fen"] for r in held}
            train = [r for r in rs if r["normalized_fen"] not in held_keys][:n_train]
            chosen += [{**r, "stratum": stratum, "set": "heldout"} for r in held]
            chosen += [{**r, "stratum": stratum, "set": r["split"]} for r in train]
        seen = {r["normalized_fen"] for r in rows}
        synth = []
        for kind in SYNTHETIC:
            for fen in synthetic_positions(kind, args.synthetic_per_kind, rng, tb, excluded, seen):
                key = normalize_fen(fen)
                synth.append({"fen": fen, "normalized_fen": key, "split": P.split_of(key), "tb_eligible": True,
                              "source": f"synthetic_{kind}"})
        ends = [{**r, "source": "games"} for r in endings] + synth
        rng.shuffle(ends)
        held = [r for r in ends if r["split"] == "train"][:args.heldout_endings]
        held_keys = {r["normalized_fen"] for r in held}
        chosen += [{**r, "stratum": "endings", "set": "heldout"} for r in held]
        chosen += [{**r, "stratum": "endings", "set": r["split"]} for r in ends if r["normalized_fen"] not in held_keys]
        for r in chosen:
            r.setdefault("source", "games")
        write_jsonl(selected_path, chosen)
        print(f"Selected {dict(Counter((r['stratum'], r['set']) for r in chosen))} "
              f"(mistakes available {len(mistakes)}, ordinary {len(ordinary)}, game endings {n_endings})",
              flush=True)
    chosen = read_jsonl(selected_path)

    # 4 label
    sf_path = out / "labelled_stockfish.jsonl"
    run_pool(label_stockfish, [r for r in chosen if not r["tb_eligible"]], sf_path, args, "label")
    labelled = {r["normalized_fen"]: r for r in read_jsonl(sf_path)}
    final = {"train": [], "validation": [], "heldout": []}
    for r in chosen:
        board = chess.Board(r["fen"])
        if r["tb_eligible"]:
            tbm, moves = tablebase_moves(board, tb)
            row = {**r, "label": "syzygy", "tb": tbm, "moves": moves,
                   "best_move": max(moves, key=lambda u: (moves[u][0], moves[u][1]))}
        else:
            row = labelled[r["normalized_fen"]]
        if (set(row["moves"]) != {m.uci() for m in board.legal_moves} or normalize_fen(board.fen()) != row["normalized_fen"]
                or P.split_of(row["normalized_fen"]) != row["split"] or board.epd() in excluded or not board.is_valid()):
            raise RuntimeError(f"invalid row for {row['fen']}")
        final[row["set"]].append(row)
    keys = [r["normalized_fen"] for rs in final.values() for r in rs]
    if len(keys) != len(set(keys)):
        raise RuntimeError("a position appears twice in the pool")
    for s, rs in final.items():
        write_jsonl(out / f"{s}.jsonl", rs)
    counts = {s: dict(Counter(f"{r['stratum']}:{r['source']}" for r in rs)) for s, rs in final.items()}
    manifest = {**config, "counts": {s: counts[s] for s in ("train", "validation")}, "heldout_counts": counts["heldout"],
                "sha256": {s: P.sha256_file(out / f"{s}.jsonl") for s in final}, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Pool ready: {json.dumps(counts)}", flush=True)


if __name__ == "__main__":
    main()
