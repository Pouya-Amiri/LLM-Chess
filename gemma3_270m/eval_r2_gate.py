#!/usr/bin/env python3
"""Gate after RL round 2: the benchmark jobs run only if this exits 0 (eval_r2_gate.slurm, CPU).

Both the starting model (e4 + mate-aware RL, round 1) and the round-2 model choose moves with bench.py's own
Policy.choose_legal (what the benchmark plays), on positions neither was trained on:
  held-out   <pool>/heldout.jsonl: positions from the TRAIN split that build_pool_r2.py set aside before training
             (mistakes, ordinary, endings), with the pool's labels and reward_r2's rewards.
  ranking    the 2,048 ranking_validation positions of compare_sft.py (ChessBench labels for every legal move; an
             independent teacher: guards against fitting our own Stockfish labels).
  rollouts   fresh tablebase wins, none in the pool: 24 K+Q vs K and 24 K+R vs K (as round 1's gate) and 48 harder
             endings (8 each of KPvK, KRPvKR, KBNvK, KQvKR, KQvKP, KRvKP), played out with legal + draw-avoidance
             decoding against unrestricted Stockfish (--sf-nodes) until the game ends or --max-plies.
Criteria (fixed on 2026-11-07, before any round-2 result existed):
  G1 ordinary held-out: mean reward of the move played >= start - 0.005
  G2 mistake held-out:  mean reward >= start + 0.02 (it must improve where the model went wrong)
  G3 ranking:           mean regret <= start + 0.002 and top-1 >= start - 0.01
  G4 endings held-out:  share of moves that keep the best tablebase result >= start, mean reward >= start - 0.005
  G5 rollouts:          K+Q/K+R wins >= start - 2, harder-ending wins >= start
  G6 mating held-out:   if >= 30 positions of the mate class: shortest-mate share >= start - 0.03
Writes <run>/gate.json.
"""
import argparse
import glob
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import chess
import chess.engine
import chess.syzygy
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.append(str(ROOT / "shared"))
import bench as BM  # noqa: E402
import build_pool_mate as BPM  # noqa: E402
import build_pool_r2 as BP  # noqa: E402
import mate_reward as MR  # noqa: E402
import reward_r2 as RW  # noqa: E402
import rl_train as RL  # noqa: E402
from rl_train_r2 import stratum_of  # noqa: E402

HARD = ("KPvK", "KRPvKR", "KBNvK", "KQvKR", "KQvKP", "KRvKP")


def row_rewards(row, order, wdl_weight=0.5):
    rewards, kind = RW.rewards(row, order, wdl_weight)
    if kind == "other":
        best_score, best_cp = row["moves"][row["best_move"]]
        rewards = [RL.reward_for_move(best_score, row["moves"][u][0], best_cp, row["moves"][u][1], wdl_weight) for u in order]
    return dict(zip(order, rewards)), kind


def heldout_eval(policy, rows):
    groups = defaultdict(list)
    for row in rows:
        board = chess.Board(row["fen"])
        order = sorted(row["moves"])
        rewards, kind = row_rewards(row, order)
        move = policy.choose_legal(board)[0]
        cps = {u: row["moves"][u][1] for u in order}
        rec = {"reward": rewards[move], "keeps": float(rewards[move] > 0),
               "mates": float(kind != "tb" and cps[move] >= MR.MATE_CP),
               "shortest": float(kind != "tb" and cps[move] >= MR.MATE_CP and cps[move] == max(cps.values()))}
        for g in (f"stratum:{stratum_of(row, kind)}", f"class:{kind}", "all"):
            groups[g].append(rec)
    return {g: {"n": len(v), **{k: float(np.mean([r[k] for r in v])) for k in v[0]}} for g, v in groups.items()}


def ranking_eval(policy, rows):
    top, regret = [], []
    for r in rows:
        wp = dict(zip(r["moves"], r["win_probs"]))
        board = chess.Board(r["raw_fen"])
        if set(wp) != {m.uci() for m in board.legal_moves}:
            continue
        move = policy.choose_legal(board)[0]
        top.append(move == r["best"])
        regret.append(max(wp.values()) - wp[move])
    return {"n": len(top), "top1": float(np.mean(top)), "regret": float(np.mean(regret))}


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


def winning_starts(kind, n, rng, tb, seen):
    out = []
    while len(out) < n:
        for fen in BP.synthetic_positions(kind, 1, rng, tb, set(), seen):
            board = chess.Board(fen)
            if tb.probe_wdl(board) == 2:  # the side to move wins
                out.append(fen)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pool-dir", type=Path, required=True)
    parser.add_argument("--base-model", default=str(ROOT / "ckpt/gemma3-270m-rl/e4_mate_r1/final"))
    parser.add_argument("--ranking-positions", type=int, default=2048)
    parser.add_argument("--sf-nodes", type=int, default=10000)
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--quick", action="store_true", help="smoke test only: tiny sets, no pass/fail meaning")
    args = parser.parse_args()
    torch.set_num_threads(8)
    final = args.run_dir / "final"
    if not (final / "TRAINING_COMPLETE").exists():
        raise SystemExit(f"FAIL: {final} is not a verified complete model")
    heldout = [json.loads(line) for line in (args.pool_dir / "heldout.jsonl").open()]
    import compare_sft as CS  # noqa: E402  (same 2,048 positions as the SFT comparison)
    ranking = CS.load_positions(args.ranking_positions)[0]
    n_easy, n_hard = (24, 8) if not args.quick else (1, 1)
    if args.quick:
        heldout, ranking = heldout[:12], ranking[:8]
    pool_keys = {json.loads(line)["normalized_fen"] for s in ("train", "validation", "heldout")
                 for line in (args.pool_dir / f"{s}.jsonl").open()}
    tb = chess.syzygy.open_tablebase(str(BP.SYZYGY))
    rng, seen = random.Random(args.seed), set(pool_keys)
    starts = [(k, f) for k in BPM.KINDS for f in BPM.synthetic_positions(k, n_easy, rng, set(), seen)]
    starts += [(k, f) for k in HARD for f in winning_starts(k, n_hard, rng, tb, seen)]
    for _, fen in starts:
        if tb.probe_wdl(chess.Board(fen)) != 2:
            raise SystemExit(f"FAIL: rollout start {fen} is not a tablebase win")
    report = {}
    with chess.engine.SimpleEngine.popen_uci(str(ROOT / "Stockfish/src/stockfish")) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        for name, model_dir in (("start", args.base_model), ("rl", str(final))):
            policy = BM.Policy("e4_fen_move_chess_vocab", model_dir, str(ROOT / "data/gemma3_270m/tokenizer"), "cpu")
            games = [(k, f, *rollout(policy, engine, f, args.max_plies, args.sf_nodes)) for k, f in starts]
            report[name] = {"heldout": heldout_eval(policy, heldout), "ranking": ranking_eval(policy, ranking),
                            "rollouts": {"easy_wins": sum(g[2] for g in games if g[0] in BPM.KINDS),
                                         "hard_wins": sum(g[2] for g in games if g[0] in HARD),
                                         "by_kind": {k: sum(g[2] for g in games if g[0] == k) for k in list(BPM.KINDS) + list(HARD)},
                                         "games": [{"kind": g[0], "fen": g[1], "won": g[2], "plies": g[3], "end": g[4]} for g in games]}}
            print(name, json.dumps({k: v for k, v in report[name].items() if k != "rollouts"}), flush=True)
    s, r = report["start"], report["rl"]
    hs, hr = s["heldout"], r["heldout"]
    def get(h, g, k):  # a missing group compares False (fails its gate) instead of crashing
        v = h.get(g, {}).get(k)
        return float("nan") if v is None else v
    gates = {
        "G1_ordinary": get(hr, "stratum:ordinary", "reward") >= get(hs, "stratum:ordinary", "reward") - 0.005,
        "G2_mistakes": get(hr, "stratum:mistake", "reward") >= get(hs, "stratum:mistake", "reward") + 0.02,
        "G3_ranking": r["ranking"]["regret"] <= s["ranking"]["regret"] + 0.002 and r["ranking"]["top1"] >= s["ranking"]["top1"] - 0.01,
        "G4_endings": (get(hr, "stratum:endings", "keeps") >= get(hs, "stratum:endings", "keeps")
                       and get(hr, "stratum:endings", "reward") >= get(hs, "stratum:endings", "reward") - 0.005),
        "G5_rollouts": r["rollouts"]["easy_wins"] >= s["rollouts"]["easy_wins"] - 2 and r["rollouts"]["hard_wins"] >= s["rollouts"]["hard_wins"],
        "G6_mating": not get(hs, "class:mate", "n") >= 30 or get(hr, "class:mate", "shortest") >= get(hs, "class:mate", "shortest") - 0.03,
    }
    report.update(gates=gates, passed=all(gates.values()), quick=args.quick)
    (args.run_dir / ("gate_quick.json" if args.quick else "gate.json")).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"gates": gates, **{n: {"heldout": report[n]["heldout"], "ranking": report[n]["ranking"],
                                             "rollouts": {k: v for k, v in report[n]["rollouts"].items() if k != "games"}}
                                         for n in ("start", "rl")}}, indent=1), flush=True)
    print("RL R2 GATE " + ("PASSED" if report["passed"] else "FAILED"), flush=True)
    sys.exit(0 if report["passed"] or args.quick else 1)


if __name__ == "__main__":
    main()
