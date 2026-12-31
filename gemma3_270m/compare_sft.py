#!/usr/bin/env python3
"""Why are e1, e2 and e3 weaker than e4? Position-level and game-level comparison.

positions  one model on the same held-out positions (data/gemma3_270m/e5_fen_action_value/ranking_validation:
           validation split of every experiment, with the ChessBench win probability of EVERY legal move), with
           bench.py's own decodings, so the numbers explain the benchmark:
             legal   = bench choose_legal (asserted identical on the first --check positions); per position also the
                       probability the model gives the best move among the legal ones and the best move's rank;
             greedy  = bench choose_greedy (random fallback on an unusable output, as in the benchmark);
             e2      its self-written candidate list (legal mode): well-formed, best move listed, the list's top
                       value is the best move, recall of the true top 5, value-bucket error of the listed moves;
             e3      on the first --nextfen positions, its generated next FEN after its own greedy move, field by field.
           Regret = win probability of the best move - of the chosen move (ChessBench values, 0..1).
games      the benchmark games (logs/g3_270m/error_analysis/<run>/moves.jsonl.gz + bench records): where the points
           go (reached a won position or not, how it ended), paired by (level, opening case) with e1.
report     tables (logs/g3_270m/compare_sft/report/g3_270m_sft_*.md) and one JSON with everything.

    python gemma3_270m/compare_sft.py positions --model e2 --out-dir DIR      (compare_sft.slurm array)
    python gemma3_270m/compare_sft.py report --out-dir DIR                     (games + tables)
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
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import bench as BM  # noqa: E402
from chess_vocab_av import value_bucket  # noqa: E402

MODELS = {
    "e1": ("e1_fen_move", ROOT / "ckpt/gemma3-270m/e1_fen_move"),
    "e2": ("e2_fen_k_moves", ROOT / "ckpt/gemma3-270m/e2_fen_k_moves"),
    "e3": ("e3_fen_move_next_fen", ROOT / "ckpt/gemma3-270m/e3_fen_move_next_fen"),
    "e4": ("e4_fen_move_chess_vocab", ROOT / "ckpt/gemma3-270m/e4_fen_move_chess_vocab"),
    "e4mate": ("e4_fen_move_chess_vocab", ROOT / "ckpt/gemma3-270m-rl/e4_mate_r1/final"),
}
RANKING = ROOT / "data/gemma3_270m/e5_fen_action_value/ranking_validation"
TOKENIZER = ROOT / "data/gemma3_270m/tokenizer"
PIECE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
GAME_RUNS = {  # label -> benchmark run
    "e1 legal": "e1_fen_move_legal_20978341", "e1 greedy": "e1_fen_move_greedy_20978342",
    "e2 legal": "e2_fen_k_moves_legal_21197887", "e2 greedy": "e2_fen_k_moves_greedy_21197888",
    "e3 legal": "e3_fen_move_next_fen_legal_21197890", "e3 greedy": "e3_fen_move_next_fen_greedy_21197891",
    "e4 legal": "e4_fen_move_chess_vocab_legal_21064896", "e4 greedy": "e4_fen_move_chess_vocab_greedy_21064897",
}


def phase(board):
    """error_analysis.phase with the ply estimated from the move number (a FEN has no ply count)."""
    material = sum(v * len(board.pieces(p, c)) for p, v in PIECE.items() for c in (chess.WHITE, chess.BLACK))
    if material <= 26:
        return "endgame"
    return "opening" if board.fullmove_number <= 10 else "middlegame"


def load_positions(n):
    rows = [json.loads(line) for f in sorted(glob.glob(str(RANKING / "bucket_*.jsonl"))) for line in open(f)]
    step = max(1, len(rows) // n)
    return rows[::step][:n], len(rows)


def move_kind(board, uci):
    move = chess.Move.from_uci(uci)
    if board.is_castling(move):
        return "castle"
    if move.promotion:
        return "promotion"
    if board.is_capture(move):
        return "capture"
    if board.gives_check(move):
        return "check"
    return "quiet"


# ----------------------------------------------------------------------------- positions
def e2_legal(policy, board, ucis):
    """bench Policy.e2_choose_legal, returning the scores and the self-written list as well."""
    prompt, k = policy.e2_prompt(board)
    generated = policy.e2_generate(prompt, [policy.best_move_id, policy.eos])
    well_formed = bool(generated) and generated[-1] == policy.best_move_id
    list_ids = generated[:-1] if well_formed else [t for t in generated if t != policy.eos]
    context = prompt + list_ids + ([] if well_formed else policy.newline) + policy.marker
    scores = policy.score(context, [policy.e2_completion(u) for u in ucis])
    ids = list_ids[:-1] if list_ids and list_ids[-1] == policy.newline[0] else list_ids
    text = policy.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    items = [BM.E2_ITEM.match(x) for x in text.split(",")] if text else []
    ok = bool(items) and all(items) and bool(list_ids) and list_ids[-1] == policy.newline[0] and well_formed
    listed = [(m.group(1), int(m.group(2))) for m in items if m] if ok else []
    return scores, {"well_formed": ok, "k": k, "items": listed, "raw": text[:300]}


def e3_next_fen(policy, board):
    """Greedy continuation after e3's prompt: '{uci}\\n<next_fen>\\n{fen}<eos>' as trained."""
    torch = policy.torch
    prompt, _ = policy.encode(board, sorted(m.uci() for m in board.legal_moves))
    ids = torch.tensor([prompt])
    with torch.no_grad():
        out = policy.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                    max_new_tokens=160, eos_token_id=[policy.eos], pad_token_id=policy.pad)[0, len(prompt):].tolist()
    ended = bool(out) and out[-1] == policy.eos
    text = policy.tok.decode(out[:-1] if ended else out, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    rec = {"ended": ended, "raw": text[:300]}
    parts = text.split("\n")
    if len(parts) != 3 or parts[1] != "<next_fen>" or parts[0] not in {m.uci() for m in board.legal_moves}:
        rec["parsed"] = False
        return rec
    after = board.copy(stack=False)
    after.push(chess.Move.from_uci(parts[0]))
    truth, pred = BM.normalize_fen(after.fen()), parts[2]
    t, p = truth.split("|"), pred.split("|")
    rec.update(parsed=True, move=parts[0], exact=pred == truth, well_formed=len(p) == 6 and len(p[0]) == 64)
    if rec["well_formed"]:
        rec["squares_correct"] = sum(a == b for a, b in zip(t[0], p[0]))
        rec["changed_squares"] = sum(a != b for a, b in zip(BM.normalize_fen(board.fen()).split("|")[0], t[0]))
        rec["changed_squares_correct"] = sum(a == b for a, b, c in zip(t[0], p[0], BM.normalize_fen(board.fen()).split("|")[0])
                                             if a != c)
        rec["fields"] = {name: t[i] == p[i] for i, name in enumerate(("board", "turn", "castling", "ep", "halfmove", "fullmove"))}
    return rec


def positions(args):
    experiment, model_dir = MODELS[args.model]
    rows, total = load_positions(args.n)
    suffix = f".shard{args.shard}" if args.shards > 1 else ""
    out_path = args.out_dir / f"positions_{args.model}{suffix}.jsonl"
    done = set()  # positions already written by any run of this model (unsharded or any shard)
    for f in args.out_dir.glob(f"positions_{args.model}.*jsonl"):
        done |= {json.loads(line)["i"] for line in f.open()}
    for f in args.out_dir.glob(f"positions_{args.model}.jsonl"):
        done |= {json.loads(line)["i"] for line in f.open()}
    done |= {i for i in range(len(rows)) if i % args.shards != args.shard}
    policy = BM.Policy(experiment, str(model_dir), str(TOKENIZER), "cpu")
    bpe = not policy.chess_vocab
    t0, written = time.time(), 0
    with out_path.open("a") as out:
        for i, r in enumerate(rows):
            if i in done:
                continue
            board = chess.Board(r["raw_fen"])
            ucis = sorted(m.uci() for m in board.legal_moves)
            if BM.normalize_fen(board.fen()) != r["fen"]:
                raise RuntimeError(f"row {i}: stored FEN does not normalize back")
            wp = dict(zip(r["moves"], r["win_probs"]))
            rec = {"i": i, "fen": r["raw_fen"], "phase": phase(board), "n_legal": len(ucis),
                   "complete_values": set(wp) == set(ucis), "best": r["best"]}
            if not rec["complete_values"]:
                out.write(json.dumps(rec) + "\n")
                continue
            best_wp = max(wp.values())
            if abs(wp[r["best"]] - best_wp) > 1e-9:
                raise RuntimeError(f"row {i}: stored best move does not have the maximal win probability")
            rec.update(best_wp=best_wp, best_kind=move_kind(board, r["best"]), in_check=board.is_check(),
                       near_best=sum(v >= best_wp - 0.02 for v in wp.values()),
                       material=sum(v * len(board.pieces(p, c)) for p, v in PIECE.items() for c in (chess.WHITE, chess.BLACK)))
            # legal decoding, with the whole score vector
            if experiment == BM.E2:
                scores, e2 = e2_legal(policy, board, ucis)
                rec["e2"] = e2
            else:
                prompt, completions = policy.encode(board, ucis)
                scores = policy.score(prompt, completions)
                if bpe:
                    rec["prompt_tokens"] = len(prompt)
                    rec["best_move_tokens"] = len(completions[ucis.index(r["best"])]) - 1  # minus <eos> / newline
            s = np.array(scores)
            top = float(s.max())
            chosen = [u for u, x in zip(ucis, scores) if x == top][0]
            if i < args.check:
                ref = policy.choose_legal(board)[0]
                if ref != chosen:
                    raise RuntimeError(f"row {i}: legal choice {chosen} != bench choose_legal {ref}")
            p = np.exp(s - s.max())
            p /= p.sum()
            order = np.argsort(-s, kind="stable")
            rec["legal"] = {"move": chosen, "regret": best_wp - wp[chosen], "top1": chosen == r["best"],
                            "p_best": float(p[ucis.index(r["best"])]),
                            "rank_best": int(np.where(np.array(ucis)[order] == r["best"])[0][0]) + 1,
                            "legal_mass": float(np.exp(s).sum()), "kind": move_kind(board, chosen)}
            if bpe and experiment != BM.E2:
                rec["legal"]["chosen_move_tokens"] = len(completions[ucis.index(chosen)]) - 1
            move, info = policy.choose_greedy(board, random.Random(f"{args.seed}:{i}"))
            rec["greedy"] = {"move": move, "fallback": info["source"] == "random_fallback",
                             "regret": best_wp - wp[move], "top1": move == r["best"]}
            if experiment == "e3_fen_move_next_fen" and i < args.nextfen:
                rec["next_fen"] = e3_next_fen(policy, board)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            written += 1
            if written % 100 == 0:
                print(f"{args.model}: {len(done) + written}/{len(rows)} ({(time.time() - t0) / written:.2f} s/position)", flush=True)
    print(f"{args.model}: done, {len(rows)} of {total} ranking positions", flush=True)


# ----------------------------------------------------------------------------- games
def game_table(run):
    """Per game: outcome, highest/lowest model win%, first blunder; from the error-analysis move records."""
    games = defaultdict(list)
    with gzip.open(ROOT / "logs/g3_270m/error_analysis" / run / "moves.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            games[(r["elo"], r["case"])].append(r)
    out = {}
    for key, moves in games.items():
        m0 = moves[0]
        res = m0["result"]
        score = 0.5 if res == "1/2-1/2" else float((res == "1-0") == m0["model_white"])
        blunders = [m for m in moves if m["win_loss"] >= 30]
        out[key] = {"score": score, "termination": m0["termination"], "moves": len(moves),
                    "max_win": max(m["win_before"] for m in moves), "min_win": min(m["win_before"] for m in moves),
                    "first_blunder_phase": blunders[0]["phase"] if blunders else None,
                    "first_blunder_fullmove": blunders[0]["fullmove"] if blunders else None}
    return out


def category(g):
    if g["max_win"] >= 90:
        return "reached won (≥90)"
    if g["max_win"] >= 70:
        return "reached better (70–90)"
    return "never better than 70"


def games_report():
    tables = {label: game_table(run) for label, run in GAME_RUNS.items()}
    rep = {"runs": GAME_RUNS, "per_run": {}, "paired_vs_e1": {}}
    for label, t in tables.items():
        cats = defaultdict(Counter)
        for g in t.values():
            c = category(g)
            cats[c]["games"] += 1
            cats[c]["points"] += g["score"]
            cats[c][{1.0: "won", 0.5: "drawn", 0.0: "lost"}[g["score"]]] += 1
            if g["score"] == 0.5:
                cats[c]["draw_" + g["termination"]] += 1
        fb = Counter(g["first_blunder_phase"] for g in t.values())
        rep["per_run"][label] = {"games": len(t), "points": sum(g["score"] for g in t.values()),
                                 "categories": {c: dict(v) for c, v in cats.items()},
                                 "first_blunder_phase": dict(fb),
                                 "mean_model_moves": float(np.mean([g["moves"] for g in t.values()]))}
    for dec in ("legal", "greedy"):
        base = tables[f"e1 {dec}"]
        for m in ("e2", "e3", "e4"):
            other = tables[f"{m} {dec}"]
            common = sorted(set(base) & set(other))
            lost = Counter()  # where the other model scored less than e1 in the same (level, case)
            gained = Counter()
            for key in common:
                a, b = base[key], other[key]
                d = b["score"] - a["score"]
                if d < 0:
                    if b["max_win"] >= 90:
                        why = f"{m} reached won, then {'drew' if b['score'] == 0.5 else 'lost'}"
                    elif b["first_blunder_phase"]:
                        why = f"{m} blundered first in the {b['first_blunder_phase']}"
                    else:
                        why = f"{m} lost without a single blunder"
                    lost[why] -= d
                elif d > 0:
                    if a["max_win"] >= 90:
                        why = f"e1 reached won, then {'drew' if a['score'] == 0.5 else 'lost'}"
                    elif a["first_blunder_phase"]:
                        why = f"e1 blundered first in the {a['first_blunder_phase']}"
                    else:
                        why = "e1 lost without a single blunder"
                    gained[why] += d
            rep["paired_vs_e1"][f"{m} {dec}"] = {
                "paired_games": len(common), "points_e1": sum(base[k]["score"] for k in common),
                "points_other": sum(other[k]["score"] for k in common),
                "points_lost_vs_e1_by_reason": dict(lost.most_common()),
                "points_gained_vs_e1_by_reason": dict(gained.most_common())}
    # e2 in-game list diagnostics, summed over the benchmark records
    for dec in ("legal", "greedy"):
        tot = Counter()
        for f in glob.glob(str(ROOT / "logs/g3_270m/bench" / GAME_RUNS[f"e2 {dec}"] / "levels/elo_*.json")):
            for r in json.load(open(f))["records"]:
                for k, v in r.items():
                    if k.startswith("e2_"):
                        tot[k] += int(float(v))
        rep[f"e2_ingame_list_{dec}"] = dict(tot)
    return rep


# ----------------------------------------------------------------------------- report
def bootstrap_diff(a, b, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng.integers(0, len(a), (reps, len(a)))
    d = b[idx].mean(1) - a[idx].mean(1)
    return float(b.mean() - a.mean()), np.percentile(d, [2.5, 97.5]).tolist()


def md(path, header, rows):
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    path.write_text("\n".join(lines) + "\n")
    print("table", path.name, flush=True)


def pct(x):
    return f"{100 * x:.1f}%"


def report(args):
    tab = ROOT / "logs/g3_270m/compare_sft/report"
    tab.mkdir(parents=True, exist_ok=True)
    recs = {}
    for m in MODELS:
        files = sorted(args.out_dir.glob(f"positions_{m}.jsonl")) + sorted(args.out_dir.glob(f"positions_{m}.shard*.jsonl"))
        if files:
            recs[m] = {r["i"]: r for f in files for r in map(json.loads, f.open())}
    short = {m: len(v) for m, v in recs.items() if len(v) != args.n}
    missing = [m for m in MODELS if m not in recs]
    if (short or missing) and args.min_positions >= 100:
        raise SystemExit(f"incomplete position runs: {short}, missing models {missing}")
    ids = sorted(set.intersection(*[set(i for i, r in v.items() if r["complete_values"]) for v in recs.values()]))
    if len(ids) < args.min_positions:
        raise SystemExit(f"only {len(ids)} positions common to all models")
    models = list(recs)
    R = {m: [recs[m][i] for i in ids] for m in models}
    out = {"positions": len(ids), "models": models,
           "incomplete_values_skipped": sum(not r["complete_values"] for r in recs[models[0]].values())}

    def stats(rs):
        lg = [r["legal"] for r in rs]
        gr = [r["greedy"] for r in rs]
        return {"n": len(rs), "top1": np.mean([x["top1"] for x in lg]), "regret": np.mean([x["regret"] for x in lg]),
                "r10": np.mean([x["regret"] >= 0.10 for x in lg]), "r30": np.mean([x["regret"] >= 0.30 for x in lg]),
                "p_best": np.mean([x["p_best"] for x in lg]), "rank_best": np.mean([x["rank_best"] for x in lg]),
                "greedy_fallback": np.mean([x["fallback"] for x in gr]), "greedy_top1": np.mean([x["top1"] for x in gr]),
                "greedy_regret": np.mean([x["regret"] for x in gr]),
                "greedy_eq_legal": np.mean([g["move"] == l["move"] for g, l in zip(gr, lg)])}
    S = {m: stats(R[m]) for m in models}
    out["overall"] = S
    rows = []
    for m in models:
        s = S[m]
        d_top, ci_top = bootstrap_diff([r["legal"]["top1"] for r in R["e1"]], [r["legal"]["top1"] for r in R[m]], seed=1)
        d_reg, ci_reg = bootstrap_diff([r["legal"]["regret"] for r in R["e1"]], [r["legal"]["regret"] for r in R[m]], seed=2)
        out.setdefault("paired_vs_e1", {})[m] = {"top1": [d_top, ci_top], "regret": [d_reg, ci_reg]}
        rows.append([m, s["n"], pct(s["top1"]), f"{100 * s['regret']:.2f}", pct(s["r10"]), pct(s["r30"]),
                     f"{s['p_best']:.3f}", f"{s['rank_best']:.2f}",
                     "—" if m == "e1" else f"{100 * d_top:+.1f} ({100 * ci_top[0]:+.1f}…{100 * ci_top[1]:+.1f})",
                     "—" if m == "e1" else f"{100 * d_reg:+.2f} ({100 * ci_reg[0]:+.2f}…{100 * ci_reg[1]:+.2f})",
                     pct(s["greedy_fallback"]), pct(s["greedy_top1"]), f"{100 * s['greedy_regret']:.2f}", pct(s["greedy_eq_legal"])])
    md(tab / "g3_270m_sft_positions_overall.md",
       ["Model", "Positions", "Legal: top-1", "mean regret (win-prob points)", "regret ≥ 10", "regret ≥ 30",
        "P(best) among legal", "mean rank of best", "Δ top-1 vs e1 (95% CI)", "Δ regret vs e1 (95% CI)",
        "Greedy: fallback", "greedy top-1", "greedy regret", "greedy = legal"], rows)

    def breakdown(name, key, order=None):
        groups = defaultdict(list)
        for j, i in enumerate(ids):
            groups[key(R["e1"][j])].append(j)
        keys = order or sorted(groups)
        rows = []
        for g in keys:
            if g not in groups:
                continue
            js = groups[g]
            rows.append([g, len(js)] + [f"{pct(np.mean([R[m][j]['legal']['top1'] for j in js]))} / "
                                         f"{100 * np.mean([R[m][j]['legal']['regret'] for j in js]):.2f}" for m in models])
            out.setdefault("breakdown", {}).setdefault(name, {})[str(g)] = {
                m: {"n": len(js), "top1": float(np.mean([R[m][j]['legal']['top1'] for j in js])),
                    "regret": float(np.mean([R[m][j]['legal']['regret'] for j in js]))} for m in models}
        md(tab / f"g3_270m_sft_positions_by_{name}.md", [name.replace("_", " "), "positions"] +
           [f"{m}: top-1 / regret" for m in models], rows)

    breakdown("phase", lambda r: r["phase"], ["opening", "middlegame", "endgame"])
    breakdown("best_move_kind", lambda r: r["best_kind"], ["quiet", "capture", "check", "castle", "promotion"])
    breakdown("outlook", lambda r: "winning (best ≥ 0.9)" if r["best_wp"] >= 0.9 else
              "losing (best ≤ 0.1)" if r["best_wp"] <= 0.1 else "in between",
              ["winning (best ≥ 0.9)", "in between", "losing (best ≤ 0.1)"])
    breakdown("legal_moves", lambda r: "≤ 20" if r["n_legal"] <= 20 else "21–35" if r["n_legal"] <= 35 else "> 35",
              ["≤ 20", "21–35", "> 35"])
    breakdown("near_best_moves", lambda r: "1 (a single best move)" if r["near_best"] == 1 else
              "2–3" if r["near_best"] <= 3 else "≥ 4", ["1 (a single best move)", "2–3", "≥ 4"])
    breakdown("in_check", lambda r: "in check" if r["in_check"] else "not in check", ["not in check", "in check"])
    if "best_move_tokens" in R["e1"][0]:
        breakdown("best_move_bpe_tokens", lambda r: str(min(r["best_move_tokens"], 4)) + ("+" if r["best_move_tokens"] >= 4 else ""))

    # who is right where: e1 vs e4 and the oracle over all models
    both = Counter()
    for a, b in zip(R["e1"], R["e4"]):
        both[(a["legal"]["top1"], b["legal"]["top1"])] += 1
    out["e1_e4_top1_contingency"] = {f"e1 {'right' if k[0] else 'wrong'}, e4 {'right' if k[1] else 'wrong'}": v
                                     for k, v in both.items()}
    sft = [m for m in ("e1", "e2", "e3", "e4") if m in models]
    out["oracle_any_sft_top1"] = float(np.mean([any(R[m][j]["legal"]["top1"] for m in sft) for j in range(len(ids))]))
    # phase switch (the "LoRA per stage" question): best model per phase by mean regret, against the best single model
    per_phase = out["breakdown"]["phase"]
    switch = {ph: min(models, key=lambda m: per_phase[ph][m]["regret"]) for ph in per_phase}
    out["phase_switch"] = {"choice": switch,
                           "regret": float(np.mean([R[switch[R["e1"][j]["phase"]]][j]["legal"]["regret"] for j in range(len(ids))])),
                           "best_single": min(models, key=lambda m: S[m]["regret"]),
                           "best_single_regret": float(min(S[m]["regret"] for m in models)),
                           "oracle_per_position_regret": float(np.mean([min(R[m][j]["legal"]["regret"] for m in models)
                                                                        for j in range(len(ids))]))}

    if "e2" in models:
        e2 = R["e2"]
        wf = [r for r in e2 if r["e2"]["well_formed"]]
        rows_e2 = {"positions": len(e2), "well_formed": len(wf) / len(e2)}
        listed_best, list_top_best, recall, bucket_err, chosen_in_list, chosen_is_top, wrong_k, illegal = [], [], [], [], [], [], [], []
        top_tied, top_unique_best = [], []
        why = Counter()
        raw = load_positions(args.n)[0]
        for r in wf:
            src = raw[r["i"]]
            wp = dict(zip(src["moves"], src["win_probs"]))
            items = r["e2"]["items"]
            moves = [u for u, _ in items]
            legal = set(wp)
            illegal.append(sum(u not in legal for u in moves))
            wrong_k.append(len(items) != r["e2"]["k"])
            true5 = set(sorted(wp, key=lambda u: -wp[u])[:r["e2"]["k"]])
            recall.append(len(true5 & set(moves)) / r["e2"]["k"])
            listed_best.append(r["best"] in moves)
            top_val = max(c for _, c in items)
            list_top = [u for u, c in items if c == top_val]
            list_top_best.append(r["best"] in list_top)
            top_tied.append(len(list_top) > 1)
            top_unique_best.append(list_top == [r["best"]])
            bucket_err += [abs(c - value_bucket(wp[u])) for u, c in items if u in wp]
            chosen_in_list.append(r["legal"]["move"] in moves)
            chosen_is_top.append(r["legal"]["move"] in list_top)
            if not r["legal"]["top1"]:
                why["best move not in its list" if r["best"] not in moves else
                    "best move listed, but not valued highest" if r["best"] not in list_top else
                    "best move tied for the highest value, another tied move played"] += 1
        rows_e2.update(best_listed=np.mean(listed_best), list_top_is_best=np.mean(list_top_best), recall_top_k=np.mean(recall),
                       bucket_abs_error=np.mean(bucket_err), chosen_in_list=np.mean(chosen_in_list),
                       chosen_is_list_top=np.mean(chosen_is_top), wrong_k=np.mean(wrong_k), illegal_items_per_list=np.mean(illegal),
                       top_tied=np.mean(top_tied), top_unique_best=np.mean(top_unique_best),
                       errors_by_cause=dict(why.most_common()))
        out["e2_list"] = rows_e2
        md(tab / "g3_270m_sft_e2_list.md", ["Measure", "Value"],
           [["positions / well-formed lists", f"{len(e2)} / {pct(rows_e2['well_formed'])}"],
            ["list has the wrong number of moves", pct(rows_e2["wrong_k"])],
            ["illegal moves per list", f"{rows_e2['illegal_items_per_list']:.3f}"],
            ["best move is in the list", pct(rows_e2["best_listed"])],
            ["recall of the true top-k moves", pct(rows_e2["recall_top_k"])],
            ["the best move has the list's highest value (alone or tied)", pct(rows_e2["list_top_is_best"])],
            ["the best move alone has the list's highest value", pct(rows_e2["top_unique_best"])],
            ["the list's highest value is shared by two or more moves", pct(rows_e2["top_tied"])],
            ["value-bucket error of listed moves (mean absolute, of 64 buckets)", f"{rows_e2['bucket_abs_error']:.2f}"],
            ["played move is in the list", pct(rows_e2["chosen_in_list"])],
            ["played move has the list's highest value (alone or tied)", pct(rows_e2["chosen_is_list_top"])]] +
           [[f"wrong move: {k}", f"{v} ({pct(v / sum(why.values()))})"] for k, v in why.most_common()])

    if "e3" in models:
        nf = [r for r in recs["e3"].values() if "next_fen" in r]
        parsed = [r for r in nf if r["next_fen"].get("parsed")]
        wf = [r for r in parsed if r["next_fen"]["well_formed"]]
        e3 = {"positions": len(nf), "parsed": len(parsed) / max(1, len(nf)),
              "exact": np.mean([r["next_fen"]["exact"] for r in parsed]) if parsed else None,
              "square_accuracy": np.mean([r["next_fen"]["squares_correct"] / 64 for r in wf]) if wf else None,
              "changed_square_accuracy": (sum(r["next_fen"]["changed_squares_correct"] for r in wf) /
                                          max(1, sum(r["next_fen"]["changed_squares"] for r in wf))),
              "fields": {f: float(np.mean([r["next_fen"]["fields"][f] for r in wf]))
                         for f in ("board", "turn", "castling", "ep", "halfmove", "fullmove")} if wf else {},
              "top1_if_exact": float(np.mean([r["greedy"]["top1"] for r in parsed if r["next_fen"]["exact"]] or [np.nan])),
              "top1_if_not_exact": float(np.mean([r["greedy"]["top1"] for r in parsed if not r["next_fen"]["exact"]] or [np.nan]))}
        out["e3_next_fen"] = e3
        md(tab / "g3_270m_sft_e3_next_fen.md", ["Measure", "Value"],
           [["positions (greedy move + next FEN generated)", e3["positions"]],
            ["output parsed (legal move, then next FEN)", pct(e3["parsed"])],
            ["next FEN exactly right", pct(e3["exact"])],
            ["board squares right (of 64)", pct(e3["square_accuracy"])],
            ["squares the move changes, right", pct(e3["changed_square_accuracy"])]] +
           [[f"field right: {k}", pct(v)] for k, v in e3["fields"].items()] +
           [["greedy top-1 when the next FEN is exact", pct(e3["top1_if_exact"])],
            ["greedy top-1 when it is not", pct(e3["top1_if_not_exact"])]])

    out["games"] = games_report()
    g = out["games"]
    rows = []
    for label, v in g["per_run"].items():
        for c in ("reached won (≥90)", "reached better (70–90)", "never better than 70"):
            x = v["categories"].get(c, {})
            draws = {k[5:]: n for k, n in x.items() if k.startswith("draw_")}
            rows.append([label, c, x.get("games", 0), f"{x.get('points', 0):.1f}", x.get("won", 0), x.get("drawn", 0),
                         x.get("lost", 0), ", ".join(f"{k.lower()} {n}" for k, n in sorted(draws.items(), key=lambda t: -t[1])) or "—"])
    md(tab / "g3_270m_sft_games_categories.md",
       ["Run", "Games where the model's best win%", "Games", "Points", "Won", "Drawn", "Lost", "Draws by"], rows)
    rows = []
    for label, v in g["paired_vs_e1"].items():
        rows.append([label, v["paired_games"], f"{v['points_e1']:.1f}", f"{v['points_other']:.1f}",
                     "; ".join(f"{k}: {p:.1f}" for k, p in v["points_lost_vs_e1_by_reason"].items()),
                     "; ".join(f"{k}: {p:.1f}" for k, p in v["points_gained_vs_e1_by_reason"].items())])
    md(tab / "g3_270m_sft_games_paired.md",
       ["Model, decoding", "Paired games", "e1 points", "Its points", "Points it lost against e1, by how", "Points it won back, by how e1 failed"], rows)
    dest = tab
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for m in models:
        rows = [recs[m][i] for i in sorted(recs[m])]
        (dest / f"positions_{m}.jsonl.gz").write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
    print(json.dumps({k: v for k, v in out.items() if k not in ("breakdown", "games")}, indent=1, default=float), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("positions", "report"))
    parser.add_argument("--model", choices=sorted(MODELS))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--nextfen", type=int, default=1024)
    parser.add_argument("--check", type=int, default=16)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1, help="positions: process only i %% shards == shard")
    parser.add_argument("--min-positions", type=int, default=100, help="report: fewer common positions is an error")
    parser.add_argument("--seed", type=int, default=20261106)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    positions(args) if args.command == "positions" else report(args)


if __name__ == "__main__":
    main()
