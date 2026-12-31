#!/usr/bin/env python3
"""Prepare a Stockfish-scored FEN pool for the RL trainers. CPU only.

Every legal move of every position gets a forced-root Stockfish search with the
same node budget, so the GPU job needs no engine and optimizes the exact
expected reward over all moves instead of sampled ones.

Three resumable phases:
1. candidates.jsonl: choose positions (one process, deterministic from --seed)
2. scored.jsonl: score all legal moves with --workers engines (ordered output)
3. train.jsonl, validation.jsonl, manifest.json
"""
import argparse
import glob
import hashlib
import json
import multiprocessing
import os
import random
import time
from collections import Counter
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import pyarrow.parquet as pq

from fen_format import FORMAT_VERSION, normalize_fen


ROOT = Path(__file__).resolve().parent.parent
POOL_VERSION = "gemma3-fen-rl-pool-v3"
SOURCES = ("searchless", "stockfish", "perturbed", "games")
ENGINE_TIMEOUT = 120  # busy nodes can take >10 s (python-chess default) to start an engine


def allocate_quotas(total, fractions):
    exact = {source: total * fractions[source] for source in SOURCES}
    quotas = {source: int(exact[source]) for source in SOURCES}
    remaining = total - sum(quotas.values())
    order = sorted(SOURCES, key=lambda source: (-(exact[source] - quotas[source]), SOURCES.index(source)))
    for source in order[:remaining]:
        quotas[source] += 1
    return quotas


def split_of(normalized):
    """Same SHA-256 split as prepare_data.py, so SFT validation stays held out."""
    key = hashlib.sha256(normalized.encode("ascii")).digest()
    return "validation" if int.from_bytes(key[:8], "big") % 1000 < 10 else "train"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_engine(engine):
    settings = {"Threads": 1, "Hash": 16}
    if "UCI_ShowWDL" in engine.options:
        settings["UCI_ShowWDL"] = True
    engine.configure(settings)


class SearchlessSampler:
    """Sample uniformly from bounded Parquet row groups of random hash buckets.

    These are the SFT data: train-split FENs here were already seen once with
    their best-move label. Keep this share small; the full move table is the
    only new information they add.
    """

    def __init__(self, directory, rng, bucket_count):
        paths = sorted(directory.glob("bucket_*.parquet"))
        if len(paths) < bucket_count:
            raise RuntimeError(f"need {bucket_count} lookup buckets, found {len(paths)}")
        self.groups = []
        for path in rng.sample(paths, bucket_count):
            parquet = pq.ParquetFile(path)
            group = rng.randrange(parquet.num_row_groups)
            fens = parquet.read_row_group(group, columns=["fen"]).column("fen").to_pylist()
            if fens:
                self.groups.append(fens)
        if not self.groups:
            raise RuntimeError("selected lookup buckets contain no FENs")

    def next(self, rng):
        return chess.Board(rng.choice(rng.choice(self.groups)))


class StochasticStockfish:
    def __init__(self, engine, rng, nodes):
        self.engine, self.rng, self.nodes = engine, rng, nodes
        self.board = chess.Board()

    def next(self):
        while True:
            if self.board.is_game_over(claim_draw=True) or self.board.ply() >= 90:
                self.board.reset()
            for _ in range(self.rng.randint(1, 3)):
                if self.board.is_game_over(claim_draw=True):
                    self.board.reset()
                lines = self.engine.analyse(
                    self.board, chess.engine.Limit(nodes=self.nodes),
                    multipv=min(3, self.board.legal_moves.count()))
                if isinstance(lines, dict):
                    lines = [lines]
                moves = [line["pv"][0] for line in lines if line.get("pv")]
                if not moves:
                    raise RuntimeError("Stockfish returned no self-play move")
                self.board.push(self.rng.choice(moves))
            if self.board.ply() >= 8 and not self.board.is_game_over(claim_draw=True):
                return self.board.copy()


def benchmark_pgns(root):
    """PGNs of every benchmark run (gemma3_270m/bench.py) under logs/."""
    return sorted((root / "logs/g3_270m/bench").glob("*/pgn/*.pgn"))


def benchmark_positions(paths):
    """Every position (both sides, opening plies included) in the given games.

    Keyed by EPD, i.e. ignoring move counters: the same board at a different
    move number is still the benchmark's decision.
    """
    positions = set()
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            while (game := chess.pgn.read_game(handle)) is not None:
                board = game.board()
                positions.add(board.epd())
                for move in game.mainline_moves():
                    board.push(move)
                    positions.add(board.epd())
    return positions


class GameSampler:
    """Positions the model actually faced in its own games (DAgger-style).

    Keeps distinct positions after the forced opening plies where a player
    whose name contains --games-player is to move, and hands them out without
    replacement. The PGNs must come from training games
    (play_games_*.py), never from bench.py: benchmark games reuse
    fixed openings and seeds, so their positions recur in later benchmark runs
    (12% of the model's benchmark decisions are repeated positions) and
    training on them would leak the test set into the model.
    """

    def __init__(self, pattern, player, excluded):
        paths = sorted(glob.glob(pattern, recursive=True))
        if not paths:
            raise RuntimeError(f"--games-glob matched no PGN files: {pattern}")
        fens, seen, self.games, self.excluded = [], set(), 0, 0
        for path in paths:
            with open(path, encoding="utf-8") as handle:
                while (game := chess.pgn.read_game(handle)) is not None:
                    if "BenchmarkCase" in game.headers:
                        raise RuntimeError(f"{path} is a benchmark PGN; training on "
                                           "benchmark games would leak the test set")
                    self.games += 1
                    model_colors = {color for color, name in
                                    ((chess.WHITE, game.headers.get("White", "")),
                                     (chess.BLACK, game.headers.get("Black", "")))
                                    if player in name}
                    skip = int(game.headers.get("OpeningPly", "0") or 0)
                    board = game.board()
                    for ply, move in enumerate(game.mainline_moves()):
                        if ply >= skip and board.turn in model_colors:
                            key = normalize_fen(board.fen())
                            if board.epd() in excluded:
                                self.excluded += 1
                            elif key not in seen:
                                seen.add(key)
                                fens.append(board.fen())
                        board.push(move)
        if not fens:
            raise RuntimeError(f"no usable positions with player {player!r} to move in {pattern}")
        self.paths, self.fens, self.order = paths, fens, None

    def next(self, rng):
        if self.order is None:
            self.order = list(range(len(self.fens)))
            rng.shuffle(self.order)
        if not self.order:
            raise RuntimeError(f"games source exhausted after {len(self.fens)} distinct positions; "
                               "play more training games or lower --mix-games")
        return chess.Board(self.fens[self.order.pop()])


def perturb(board, rng):
    for _ in range(rng.randint(1, 3)):
        if board.is_game_over(claim_draw=True):
            return board
        board.push(rng.choice(list(board.legal_moves)))
    return board


def write_candidates(args, config, quotas, path, excluded):
    rng = random.Random(args.seed)
    fractions = config["fractions"]
    searchless = (SearchlessSampler(args.lookup_dir, rng, args.lookup_buckets)
                  if fractions["searchless"] + fractions["perturbed"] > 0 else None)
    games = GameSampler(args.games_glob, args.games_player, excluded) if fractions["games"] > 0 else None
    if games:
        print(f"Loaded {len(games.fens)} distinct game positions from {games.games} games in "
              f"{len(games.paths)} PGN files ({games.excluded} benchmark positions dropped)", flush=True)
    train_counts, validation_count, seen, rows = Counter(), 0, set(), []
    failures, rejected = 0, Counter()
    started = time.time()
    with chess.engine.SimpleEngine.popen_uci(str(args.stockfish_path), timeout=ENGINE_TIMEOUT) as engine:
        configure_engine(engine)
        trajectory = StochasticStockfish(engine, rng, args.position_nodes)
        while (any(train_counts[s] < quotas[s] for s in SOURCES) or
               validation_count < args.validation_count):
            if failures > 200_000:
                raise RuntimeError(f"could not fill pool quotas: train={dict(train_counts)} "
                                   f"validation={validation_count}; add more positions or change the mix")
            # Draw only from sources that can still contribute, so a finished
            # source (notably the finite games source) is not consumed for nothing.
            open_sources = [s for s in SOURCES if fractions[s] > 0 and
                            (train_counts[s] < quotas[s] or validation_count < args.validation_count)]
            source = rng.choices(open_sources, weights=[fractions[s] for s in open_sources])[0]
            try:
                if source == "searchless":
                    board = searchless.next(rng)
                elif source == "stockfish":
                    board = trajectory.next()
                elif source == "perturbed":
                    board = perturb(searchless.next(rng), rng)
                else:
                    board = games.next(rng)
            except (ValueError, chess.InvalidMoveError):
                failures += 1
                rejected["invalid"] += 1
                continue
            # The model sees only a FEN, so drop history a FEN cannot represent.
            board = chess.Board(board.fen())
            if (not board.is_valid() or board.is_game_over(claim_draw=True) or
                    board.legal_moves.count() < 2):
                failures += 1
                rejected["terminal_or_forced"] += 1
                continue
            if board.epd() in excluded:
                failures += 1
                rejected["benchmark"] += 1
                continue
            normalized = normalize_fen(board.fen())
            split = split_of(normalized)
            if normalized in seen:
                failures += 1
                rejected["duplicate"] += 1
                continue
            if ((split == "train" and train_counts[source] >= quotas[source]) or
                    (split == "validation" and validation_count >= args.validation_count)):
                failures += 1
                rejected["quota_full"] += 1
                continue
            failures = 0
            seen.add(normalized)
            rows.append({"fen": board.fen(), "normalized_fen": normalized,
                         "source": source, "split": split})
            if split == "train":
                train_counts[source] += 1
            else:
                validation_count += 1
            if len(rows) % 20000 == 0:
                print(f"candidates {len(rows)}: train={dict(train_counts)} validation={validation_count} "
                      f"rejected={dict(rejected)} ({time.time() - started:.0f}s)", flush=True)
    temporary = path.with_suffix(".partial")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    os.replace(temporary, path)
    print(f"Wrote {len(rows)} candidates: train={dict(train_counts)} validation={validation_count} "
          f"rejected={dict(rejected)}", flush=True)


_ENGINE = None
_NODES = None


def _init_worker(stockfish_path, nodes):
    global _ENGINE, _NODES
    _ENGINE = chess.engine.SimpleEngine.popen_uci(stockfish_path, timeout=ENGINE_TIMEOUT)
    configure_engine(_ENGINE)
    _NODES = nodes


def _terminal_score(after, mover):
    outcome = after.outcome(claim_draw=True)
    if outcome.winner is None:
        return 0.5, 0
    return (1.0, 10000) if outcome.winner == mover else (0.0, -10000)


def score_position(candidate):
    """Forced-root search of every legal move from the same root and POV."""
    board = chess.Board(candidate["fen"])
    limit = chess.engine.Limit(nodes=_NODES)
    moves = {}
    for move in sorted(board.legal_moves, key=chess.Move.uci):
        after = board.copy(stack=False)
        after.push(move)
        if after.is_game_over(claim_draw=True):
            score, cp = _terminal_score(after, board.turn)
        else:
            # A new game key per position clears the hash, so results do not
            # depend on which worker scored which position. Moves of one
            # position share the hash in a fixed (sorted) order; measured on 30
            # pool positions, that shifts late vs early moves by ~3 cp, far
            # below the ~20 cp run-to-run noise of a 20k-node search either way.
            info = _ENGINE.analyse(board, limit, root_moves=[move], game=candidate["normalized_fen"])
            if not info.get("pv") or info["pv"][0] != move:
                raise RuntimeError(f"Stockfish did not search forced move {move.uci()} in {candidate['fen']}")
            pov = info["score"].pov(board.turn)
            wdl = info["wdl"].pov(board.turn) if "wdl" in info else pov.wdl(model="sf", ply=board.ply())
            score, cp = float(wdl.expectation()), int(pov.score(mate_score=10000))
        moves[move.uci()] = [round(score, 6), cp]
    best = max(moves, key=lambda uci: (moves[uci][0], moves[uci][1]))
    return {**candidate, "best_move": best, "moves": moves}


def score_candidates(args, candidates_path, scored_path):
    candidates = [json.loads(line) for line in candidates_path.open(encoding="utf-8")]
    done = 0
    if scored_path.exists():
        # Drop a trailing line cut off by a killed job.
        data = scored_path.read_bytes()
        if data and not data.endswith(b"\n"):
            with scored_path.open("r+b") as handle:
                handle.truncate(data.rfind(b"\n") + 1)
        with scored_path.open(encoding="utf-8") as handle:
            for done, line in enumerate(handle, start=1):
                if json.loads(line)["normalized_fen"] != candidates[done - 1]["normalized_fen"]:
                    raise RuntimeError(f"{scored_path} does not follow {candidates_path}")
    remaining = candidates[done:]
    print(f"Scoring {len(remaining)} of {len(candidates)} positions with {args.workers} workers", flush=True)
    if not remaining:
        return
    started = time.time()
    context = multiprocessing.get_context("spawn")
    with context.Pool(args.workers, initializer=_init_worker,
                      initargs=(str(args.stockfish_path), args.eval_nodes)) as pool, \
            scored_path.open("a", encoding="utf-8") as output:
        for count, row in enumerate(pool.imap(score_position, remaining, chunksize=1), start=1):
            output.write(json.dumps(row) + "\n")
            if count % 500 == 0 or count == len(remaining):
                output.flush()
                rate = count / (time.time() - started)
                print(f"scored {done + count}/{len(candidates)} "
                      f"({rate:.1f}/s, ETA {(len(remaining) - count) / rate / 60:.0f} min)", flush=True)


def finalize(args, config, quotas, scored_path, output, excluded):
    counts = {"train": Counter(), "validation": Counter()}
    paths = {split: output / f"{split}.jsonl" for split in counts}
    handles = {split: path.with_suffix(".partial").open("w", encoding="utf-8")
               for split, path in paths.items()}
    seen = set()
    with scored_path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            board = chess.Board(row["fen"])
            if (row["normalized_fen"] in seen or split_of(row["normalized_fen"]) != row["split"] or
                    normalize_fen(board.fen()) != row["normalized_fen"] or not board.is_valid() or
                    board.epd() in excluded or
                    set(row["moves"]) != {move.uci() for move in board.legal_moves}):
                raise RuntimeError(f"invalid scored row for {row['fen']}")
            seen.add(row["normalized_fen"])
            counts[row["split"]][row["source"]] += 1
            handles[row["split"]].write(line)
    for split, handle in handles.items():
        handle.close()
        os.replace(paths[split].with_suffix(".partial"), paths[split])
    if (any(counts["train"][s] != quotas[s] for s in SOURCES) or
            sum(counts["validation"].values()) != args.validation_count):
        raise RuntimeError(f"scored pool is incomplete: {counts}")
    with chess.engine.SimpleEngine.popen_uci(str(args.stockfish_path), timeout=ENGINE_TIMEOUT) as engine:
        stockfish_id = engine.id
    manifest = {**config, "stockfish_id": stockfish_id,
                "counts": {split: dict(value) for split, value in counts.items()},
                "sha256": {split: sha256_file(path) for split, path in paths.items()}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Pool ready: {output / 'manifest.json'} {manifest['counts']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lookup-dir", type=Path, default=ROOT / "buckets/lookup")
    parser.add_argument("--stockfish-path", type=Path, default=ROOT / "Stockfish/src/stockfish")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/gemma3_270m_rl/pool_e1_games_r1")
    parser.add_argument("--train-count", type=int, default=120000)
    parser.add_argument("--validation-count", type=int, default=1000)
    parser.add_argument("--lookup-buckets", type=int, default=16)
    parser.add_argument("--position-nodes", type=int, default=1500)
    parser.add_argument("--eval-nodes", type=int, default=20000)
    parser.add_argument("--mix-searchless", type=float, default=0.0)
    parser.add_argument("--mix-stockfish", type=float, default=0.0)
    parser.add_argument("--mix-perturbed", type=float, default=0.0)
    parser.add_argument("--mix-games", type=float, default=1.0)
    parser.add_argument("--games-glob", default=str(ROOT / "data/gemma3_270m_rl/e1_games_r1/task_*/games.pgn"),
                        help="PGNs of the model's own training games (never benchmark output; "
                             "benchmark PGNs are refused because they would leak the test set)")
    parser.add_argument("--games-player", default="Gemma",
                        help="Keep positions where a player whose name contains this is to move")
    parser.add_argument("--exclude-benchmarks", action=argparse.BooleanOptionalAction, default=True,
                        help="Drop every position (any move number) that occurs in a "
                             "benchmark run under logs/, from every source")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.train_count, args.validation_count, args.lookup_buckets,
           args.position_nodes, args.eval_nodes, args.workers) <= 0:
        parser.error("counts, node limits and workers must be positive")
    fractions = {"searchless": args.mix_searchless, "stockfish": args.mix_stockfish,
                 "perturbed": args.mix_perturbed, "games": args.mix_games}
    if any(not 0 <= weight <= 1 for weight in fractions.values()) or abs(sum(fractions.values()) - 1) > 1e-9:
        parser.error("source mix fractions must be in [0, 1] and sum to 1")
    if fractions["games"] > 0 and not args.games_glob:
        parser.error("--mix-games needs --games-glob")
    quotas = allocate_quotas(args.train_count, fractions)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise RuntimeError(f"pool already complete: {output / 'manifest.json'}")
    config = {
        "format_version": FORMAT_VERSION, "pool_version": POOL_VERSION, "seed": args.seed,
        "train_count": args.train_count, "validation_count": args.validation_count,
        "lookup_dir": str(args.lookup_dir.resolve()),
        "stockfish_path": str(args.stockfish_path.resolve()),
        "stockfish_sha256": sha256_file(args.stockfish_path),
        "lookup_buckets": args.lookup_buckets,
        "position_nodes": args.position_nodes, "eval_nodes": args.eval_nodes,
        "fractions": fractions, "quotas": quotas,
        "games_glob": args.games_glob, "games_player": args.games_player,
    }
    config_path = output / "config.json"
    # The benchmark list is frozen at the first run, so a benchmark finishing
    # while the pool is being built cannot change a resumed pool's exclusions.
    if config_path.exists():
        excluded_pgns = json.loads(config_path.read_text()).get("excluded_benchmark_pgns", {})
    elif args.exclude_benchmarks:
        excluded_pgns = {str(path.relative_to(ROOT)): sha256_file(path) for path in benchmark_pgns(ROOT)}
    else:
        excluded_pgns = {}
    if any(sha256_file(ROOT / path) != digest for path, digest in excluded_pgns.items()):
        raise RuntimeError("an excluded benchmark PGN changed since this pool was started")
    config["excluded_benchmark_pgns"] = excluded_pgns
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise RuntimeError("partial pool was made with different settings; use a new output directory")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    excluded = benchmark_positions([ROOT / path for path in excluded_pgns])
    print(f"Excluding {len(excluded)} positions from {len(excluded_pgns)} benchmark PGN files", flush=True)
    candidates_path = output / "candidates.jsonl"
    if not candidates_path.exists():
        write_candidates(args, config, quotas, candidates_path, excluded)
    scored_path = output / "scored.jsonl"
    score_candidates(args, candidates_path, scored_path)
    finalize(args, config, quotas, scored_path, output, excluded)


if __name__ == "__main__":
    main()
