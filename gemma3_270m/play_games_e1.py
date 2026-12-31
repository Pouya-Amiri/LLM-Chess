#!/usr/bin/env python3
"""e1 plays training games against limited-strength Stockfish, to collect its own positions for on-policy RL.

    sbatch gemma3_270m/play_games_e1.slurm          (CPU array; task i plays game ids [i*G, (i+1)*G))

The engine pool, opening generator, per-game seeds and crash-safe PGN appending come from
shared/play_training_games.py. Specific to this script:
* the model is e1 (or any model of e1's format, --model-dir), choosing the legal move with the highest
  probability of its complete completion: bench.py's legal decoding, with the same encoding (rl_train_e1.FastEncoder)
  and scoring (move_scoring.position_logprobs), on CPU;
* games end by the rules as in the benchmark (bench_eval.game_outcome: only an occurred threefold or
  fifty-move count, never a merely claimable one), plus a ply cap;
* openings (random 4-10 plies from full-strength Stockfish's top 5) avoid every position of every
  benchmark game, and the PGNs carry TrainingGame / OpeningPly headers and
  never BenchmarkCase, so prepare_rl_pool.py accepts them and refuses benchmark PGNs;
* the model's player name contains "Gemma" (prepare_rl_pool --games-player).
"""
import argparse
import json
import sys
import time
from collections import Counter, deque
from pathlib import Path

import chess
import chess.pgn
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.append(str(ROOT / "shared"))
import bench as BM  # noqa: E402
import play_training_games as PT  # noqa: E402  EnginePool, make_opening, stockfish_move, game_rng, finished_ids
import rl_train_e1 as R  # noqa: E402  FastEncoder
from move_scoring import chunk_positions, position_logprobs  # noqa: E402
from prepare_rl_pool import benchmark_pgns, benchmark_positions, sha256_file  # noqa: E402

MODEL_NAME = "Gemma 3 270M e1"


class Game(PT.Game):
    def finished(self, max_plies):
        return BM.BE.game_outcome(self.board) is not None or self.board.ply() >= max_plies

    def termination(self):
        outcome = BM.BE.game_outcome(self.board)
        return outcome.termination.name if outcome else "PLY_CAP"

    def pgn(self, seed):
        game = chess.pgn.Game.from_board(self.board)
        outcome = BM.BE.game_outcome(self.board)
        opponent = f"Stockfish UCI_Elo {self.elo}"
        game.headers.update({"Event": "Gemma 3 270M training game vs Stockfish",
                             "White": MODEL_NAME if self.model_color == chess.WHITE else opponent,
                             "Black": MODEL_NAME if self.model_color == chess.BLACK else opponent,
                             "Result": outcome.result() if outcome else "*", "TrainingGame": str(self.id),
                             "TrainingSeed": str(seed), "OpponentElo": str(self.elo),
                             "OpeningPly": str(self.opening_plies), "Termination": self.termination()})
        return str(game) + "\n\n"


def legal_chooser(model, encoder, max_sequences):
    def choose(boards):
        legal = [sorted(board.legal_moves, key=chess.Move.uci) for board in boards]
        encoded = [encoder.encode(board, [m.uci() for m in moves]) for board, moves in zip(boards, legal)]
        chosen = [None] * len(boards)
        with torch.inference_mode():
            for chunk in chunk_positions([len(m) for m in legal], max_sequences):
                scores = position_logprobs(model, [encoded[i][0] for i in chunk], [encoded[i][1] for i in chunk],
                                           encoder.policy.pad)
                for i, value in zip(chunk, scores):
                    chosen[i] = legal[i][int(value.argmax())]
        return chosen
    return choose


def play(choose, engines, args, ids, excluded, output):
    pgn_path = output / "games.pgn"
    done = PT.finished_ids(pgn_path)
    pending = deque(i for i in ids if i not in done)
    print(f"{len(done)} games already played; playing {len(pending)}", flush=True)
    active, stats, started, completed = [], Counter(), time.time(), 0
    with pgn_path.open("a", encoding="utf-8") as handle:
        while pending or active:
            starting = []
            while pending and len(active) + len(starting) < args.concurrent:
                game_id = pending.popleft()
                rng = PT.game_rng(args.seed, game_id)
                starting.append((game_id, rng.random() < 0.5, rng.randint(args.elo_min, args.elo_max), rng))
            if starting:
                openings = engines.map(lambda engine, rng: PT.make_opening(engine, rng, excluded, args.opening_nodes,
                                                                          args.opening_min_plies, args.opening_max_plies),
                                       [item[3] for item in starting])
                active.extend(Game(game_id, white, elo, opening)
                              for (game_id, white, elo, _), opening in zip(starting, openings))
            for phase in ("model", "stockfish"):
                movers = [g for g in active if not g.finished(args.max_plies) and g.model_to_move() == (phase == "model")]
                if not movers:
                    continue
                moves = (choose([g.board for g in movers]) if phase == "model" else
                         engines.map(lambda engine, g: PT.stockfish_move(engine, g.board, args.sf_nodes, g.elo), movers))
                for game, move in zip(movers, moves):
                    if move not in game.board.legal_moves:
                        raise RuntimeError(f"illegal {phase} move {move} in {game.board.fen()}")
                    game.board.push(move)
            for game in [g for g in active if g.finished(args.max_plies)]:
                active.remove(game)
                handle.write(game.pgn(args.seed))
                handle.flush()
                completed += 1
                stats[game.termination()] += 1
                stats["plies"] += game.board.ply()
        elapsed = time.time() - started
        print(json.dumps({"games": completed, "minutes": round(elapsed / 60, 1),
                          "mean_plies": stats["plies"] / max(1, completed),
                          "terminations": {k: v for k, v in stats.items() if k.isupper()}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=str(ROOT / "ckpt/gemma3-270m/e1_fen_move"))
    parser.add_argument("--tokenizer-dir", default=str(ROOT / "data/gemma3_270m/tokenizer"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--games-per-task", type=int, default=125)
    parser.add_argument("--concurrent", type=int, default=32)
    parser.add_argument("--sf-workers", type=int, default=6)
    parser.add_argument("--sf-nodes", type=int, default=50000)
    parser.add_argument("--elo-min", type=int, default=1320)
    parser.add_argument("--elo-max", type=int, default=2200)
    parser.add_argument("--opening-nodes", type=int, default=2000)
    parser.add_argument("--opening-min-plies", type=int, default=4)
    parser.add_argument("--opening-max-plies", type=int, default=10)
    parser.add_argument("--max-plies", type=int, default=400)
    parser.add_argument("--max-sequences", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261028)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    output = args.output_dir / f"task_{args.task:03d}"
    output.mkdir(parents=True, exist_ok=True)
    pgns = benchmark_pgns(ROOT)
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ("threads", "concurrent", "sf_workers", "max_sequences")},
              "model": str(Path(args.model_dir).resolve()), "stockfish_sha256": sha256_file(ROOT / "Stockfish/src/stockfish"),
              "excluded_pgns": len(pgns)}
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("games in this directory were played with different settings")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    excluded = benchmark_positions(pgns)
    print(f"Openings avoid {len(excluded)} positions from {len(pgns)} benchmark PGNs", flush=True)
    policy = BM.Policy("e1_fen_move", args.model_dir, args.tokenizer_dir, "cpu")
    encoder = R.FastEncoder(policy)
    engines = PT.EnginePool(str(ROOT / "Stockfish/src/stockfish"), args.sf_workers, hash_mb=16)
    ids = range(args.task * args.games_per_task, (args.task + 1) * args.games_per_task)
    try:
        play(legal_chooser(policy.model, encoder, args.max_sequences), engines, args, ids, excluded, output)
    finally:
        engines.close()


if __name__ == "__main__":
    main()
