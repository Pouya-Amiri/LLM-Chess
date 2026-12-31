#!/usr/bin/env python3
"""A 270M model plays training games against limited-strength Stockfish, to collect its own positions for RL.

Generalizes play_games_e1.py (unchanged there: engine pool, openings avoiding every benchmark position, per-game
seeds, crash-safe PGN appending, rule-based game ends). Here the model may be e1 or e4 (--experiment), and it plays
with the decoding it is deployed with (--decoding legal | legalnodraw), using bench.py's own Policy methods
(choose_legal / choose_legal_nodraw, which assert the training tokenization), so the positions collected are the
ones that decoding actually reaches. One position at a time on CPU (e4 is small; 32 games run concurrently).
"""
import argparse
import json
import sys
from pathlib import Path

import chess
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.append(str(ROOT / "shared"))
import bench as BM  # noqa: E402
import play_games_e1 as PG  # noqa: E402  Game (rule-based ends, PGN headers), play(), PT helpers
from prepare_rl_pool import benchmark_pgns, benchmark_positions, sha256_file  # noqa: E402


def chooser(policy, decoding):
    choose = policy.choose_legal_nodraw if decoding == "legalnodraw" else policy.choose_legal

    def run(boards):
        with torch.inference_mode():
            return [chess.Move.from_uci(choose(board)[0]) for board in boards]
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", required=True, choices=("e1_fen_move", "e4_fen_move_chess_vocab"))
    parser.add_argument("--decoding", required=True, choices=("legal", "legalnodraw"))
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--player-name", required=True, help="PGN name of the model; must contain the pool's --games-player")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--games-per-task", type=int, default=125)
    parser.add_argument("--concurrent", type=int, default=32)
    parser.add_argument("--sf-workers", type=int, default=8)
    parser.add_argument("--sf-nodes", type=int, default=50000)
    parser.add_argument("--elo-min", type=int, default=1320)
    parser.add_argument("--elo-max", type=int, default=2200)
    parser.add_argument("--opening-nodes", type=int, default=2000)
    parser.add_argument("--opening-min-plies", type=int, default=4)
    parser.add_argument("--opening-max-plies", type=int, default=10)
    parser.add_argument("--max-plies", type=int, default=400)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261105)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.model_dir = args.model_dir or str(ROOT / "ckpt" / "gemma3-270m" / args.experiment)
    PG.MODEL_NAME = args.player_name  # used by PG.Game.pgn
    output = args.output_dir / f"task_{args.task:03d}"
    output.mkdir(parents=True, exist_ok=True)
    pgns = benchmark_pgns(ROOT)
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                 if k not in ("threads", "concurrent", "sf_workers")},
              "model": str(Path(args.model_dir).resolve()), "stockfish_sha256": sha256_file(ROOT / "Stockfish/src/stockfish"),
              "excluded_pgns": len(pgns)}
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("games in this directory were played with different settings")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    excluded = benchmark_positions(pgns)
    print(f"Openings avoid {len(excluded)} positions from {len(pgns)} benchmark PGNs", flush=True)
    policy = BM.Policy(args.experiment, args.model_dir, str(ROOT / "data/gemma3_270m/tokenizer"), "cpu")
    engines = PG.PT.EnginePool(str(ROOT / "Stockfish/src/stockfish"), args.sf_workers, hash_mb=16)
    ids = range(args.task * args.games_per_task, (args.task + 1) * args.games_per_task)
    try:
        PG.play(chooser(policy, args.decoding), engines, args, ids, excluded, output)
    finally:
        engines.close()


if __name__ == "__main__":
    main()
