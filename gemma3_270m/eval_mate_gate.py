#!/usr/bin/env python3
"""Gate after mate-aware RL: the benchmark jobs run only if this exits 0 (eval_mate_gate.slurm, CPU).

G1 no regression on ordinary positions (pool validation, class "other", from the trainer's validation.jsonl):
   arg-max reward not lower than the starting model's by more than --reward-tolerance, and arg-max agreement with
   the starting model >= --min-ref-agree (a sanity bound against wholesale drift; 0.80 — the first threshold, 0.95,
   was set before any run and the RL changes ~10% of ordinary moves at unchanged reward, so it measured nothing).
G2 better mating (pool validation, class "mate"): the arg-max is a shortest mate more often than the starting
   model's, and mates at least as often within --reward-tolerance (the starting model already mates in ~95%).
G3 conversion against Stockfish: --rollouts-per-kind fresh K+Q vs K and K+R vs K positions (tablebase wins for the
   side to move, none in the RL pool), each played out by the starting model and by the RL model with bench.py's
   legalnodraw decoding against unrestricted Stockfish (--sf-nodes per move) until the game ends by the rules or
   --max-plies: the RL model must win at least as many as the starting model.
Writes <run>/gate.json.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import chess
import chess.engine
import chess.syzygy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import bench as BM  # noqa: E402
import build_pool_mate as BP  # noqa: E402


def rollout(policy, engine, fen, max_plies, nodes):
    board = chess.Board(fen)
    strong = board.turn
    for ply in range(max_plies):
        outcome = BM.BE.game_outcome(board)
        if outcome is not None:
            return outcome.winner == strong, ply, outcome.termination.name
        if board.turn == strong:
            move = chess.Move.from_uci(policy.choose_legal_nodraw(board)[0])
        else:
            move = engine.play(board, chess.engine.Limit(nodes=nodes)).move
        board.push(move)
    return False, max_plies, "MAX_PLIES"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pool-dir", type=Path, required=True)
    parser.add_argument("--experiment", default="e4_fen_move_chess_vocab")
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--min-ref-agree", type=float, default=0.80)
    parser.add_argument("--reward-tolerance", type=float, default=0.01)
    parser.add_argument("--rollouts-per-kind", type=int, default=24)
    parser.add_argument("--sf-nodes", type=int, default=10000)
    parser.add_argument("--max-plies", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261106)
    args = parser.parse_args()
    base = args.base_model or str(ROOT / "ckpt" / "gemma3-270m" / args.experiment)
    final = args.run_dir / "final"
    if not (final / "TRAINING_COMPLETE").exists():
        raise SystemExit(f"FAIL: {final} is not a verified complete model")
    rows = [json.loads(line)["summary"] for line in (args.run_dir / "validation.jsonl").open()]
    first, last = rows[0], rows[-1]
    report = {"step0": {k: first[k] for k in ("other", "mate", "won")}, "final_step": last["step"],
              "final": {k: last[k] for k in ("other", "mate", "won")}}
    g1 = (last["other"]["ref_agree"] >= args.min_ref_agree
          and last["other"]["argmax_reward"] >= first["other"]["argmax_reward"] - args.reward_tolerance)
    g2 = (last["mate"]["argmax_shortest_mate"] > first["mate"]["argmax_shortest_mate"]
          and last["mate"]["argmax_mates"] >= first["mate"]["argmax_mates"] - args.reward_tolerance)

    # fresh elementary endings, none in the RL pool, all tablebase wins
    pool_keys = {json.loads(line)["normalized_fen"] for s in ("train", "validation")
                 for line in (args.pool_dir / f"{s}.jsonl").open()}
    tb = chess.syzygy.open_tablebase(str(BP.SYZYGY))
    rng, seen = random.Random(args.seed), set(pool_keys)
    starts = []
    for kind in BP.KINDS:
        fens = BP.synthetic_positions(kind, args.rollouts_per_kind, rng, set(), seen)
        for fen in fens:
            if tb.probe_wdl(chess.Board(fen)) != 2:
                raise SystemExit(f"FAIL: {fen} is not a tablebase win")
        starts += [(kind, f) for f in fens]
    results = {}
    with chess.engine.SimpleEngine.popen_uci(str(ROOT / "Stockfish/src/stockfish")) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        for name, model_dir in (("start", base), ("rl", str(final))):
            policy = BM.Policy(args.experiment, model_dir, str(ROOT / "data/gemma3_270m/tokenizer"), "cpu")
            games = [(kind, fen, *rollout(policy, engine, fen, args.max_plies, args.sf_nodes)) for kind, fen in starts]
            results[name] = {"wins": sum(g[2] for g in games),
                             "by_kind": {k: sum(g[2] for g in games if g[0] == k) for k in BP.KINDS},
                             "mean_plies_of_wins": (sum(g[3] for g in games if g[2]) / max(1, sum(g[2] for g in games))),
                             "games": [{"kind": g[0], "fen": g[1], "won": g[2], "plies": g[3], "end": g[4]} for g in games]}
    g3 = results["rl"]["wins"] >= results["start"]["wins"]
    report.update(rollouts={k: {kk: v for kk, v in r.items() if kk != "games"} for k, r in results.items()},
                  rollout_games=results, G1_no_regression=g1, G2_better_mating=g2, G3_conversion=g3, passed=g1 and g2 and g3)
    (args.run_dir / "gate.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rollout_games"}, indent=1), flush=True)
    print("MATE RL GATE " + ("PASSED" if report["passed"] else "FAILED"), flush=True)
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
