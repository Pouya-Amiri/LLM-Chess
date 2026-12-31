#!/usr/bin/env python3
"""Gate before an e1-format (e.g. the chess + NL mix model, --model-dir) or e2/e3 benchmark: bench.py's Policy vs an independent implementation, with the real model.

    sbatch --export=ALL,EXP=e2_fen_k_moves gemma3_270m/check_bench_model.slurm

On N strided held-out validation rows (CPU, fp32):
  all     the board rebuilt from the stored FEN normalizes back to it; the best move is legal
  e3      bench prompt + best-move completion (move + newline) == the stored training tokens
  e2      bench prompt ('... <k>\\n{k}\\n<moves>\\n') == the stored tokens; with the TRUE list,
          prompt + list + '<best_move>\\n' + move + <eos> == the whole stored row (the scoring context
          is built exactly as in training); generate() == a hand-written greedy loop of full forwards;
          the longest generation stays well below E2_MAX_NEW_TOKENS
  all     choose_legal == arg-max of independently computed log p(completion) (unbatched stock
          forwards); a disagreement is accepted only as a near-tie (< 1e-3 nats) and counted
Reports how often legal / greedy decoding reproduce the stored best move, plus e2 list diagnostics.
Exits non-zero on any failed check.
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

import chess
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import bench as BM  # noqa: E402
from chess_dataset import ChessDataset  # noqa: E402

NEAR_TIE = 1e-3
FAILURES = []


def check(condition, message):
    print(("ok   " if condition else "FAIL ") + message, flush=True)
    if not condition:
        FAILURES.append(message)


def to_board(norm):
    board, turn, castle, ep, half, full = norm.split("|")
    rows = []
    for r in range(8):
        row, empty = "", 0
        for ch in board[8 * r:8 * r + 8]:
            if ch == ".":
                empty += 1
            else:
                row += (str(empty) if empty else "") + ch
                empty = 0
        rows.append(row + (str(empty) if empty else ""))
    return chess.Board(f"{'/'.join(rows)} {turn} {castle.replace('-', '') or '-'} {'-' if ep == '--' else ep} "
                       f"{int(half)} {int(full)}")


def logp_of(model, context, completion):
    """Summed log p of completion given context: one unbatched, unpadded stock forward."""
    with torch.no_grad():
        lp = torch.log_softmax(model(input_ids=torch.tensor([context + completion])).logits[0].float(), -1)
    return sum(float(lp[len(context) + i - 1, t]) for i, t in enumerate(completion))


def manual_greedy(model, prompt, stops, max_new):
    """Greedy decoding with full forwards (no KV cache); returns tokens and the arg-max margin per step."""
    ids, margins = list(prompt), []
    for _ in range(max_new):
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids])).logits[0, -1].float()
        top = torch.topk(logits, 2)
        margins.append(float(top.values[0] - top.values[1]))
        ids.append(int(top.indices[0]))
        if ids[-1] in stops:
            break
    return ids[len(prompt):], margins


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, choices=("e1_fen_move", "e2_fen_k_moves", "e3_fen_move_next_fen"))
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--rows", type=int, default=100)
    parser.add_argument("--manual-greedy-rows", type=int, default=30, help="e2: rows compared with the hand-written loop")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    exp = args.experiment
    model_dir = args.model_dir or str(ROOT / "ckpt" / "gemma3-270m" / exp)
    print(f"{exp}: model {model_dir}", flush=True)
    pol = BM.Policy(exp, model_dir, str(ROOT / "data" / "gemma3_270m" / "tokenizer"), "cpu")
    tok, model = pol.tok, pol.model
    ds = ChessDataset(ROOT / "data" / "gemma3_270m" / exp / "validation_tokens")
    rng = random.Random(0)
    n = dict(rows=0, fen_ok=0, best_legal=0, format_ok=0, true_list_ok=0, k_differs=0, gen_same=0, gen_near_tie=0,
             gen_checked=0, legal_agree=0, legal_near_tie=0, legal_hit=0, greedy_hit=0, greedy_fallback=0,
             true_list_hit=0)
    diag_legal, diag_greedy, longest = {}, {}, 0
    t0 = time.time()
    for row_number, i in enumerate(np.linspace(0, len(ds) - 1, args.rows).astype(int)):
        item = ds[int(i)]
        ids = item["input_ids"].tolist()
        text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        norm = text.split("<fen>\n", 1)[1].split("\n", 1)[0]
        best = "".join(tok.convert_ids_to_tokens(ids[item["move_start"]:item["move_end"]]))
        board = to_board(norm)
        ucis = sorted(m.uci() for m in board.legal_moves)
        n["rows"] += 1
        n["fen_ok"] += BM.normalize_fen(board.fen()) == norm
        n["best_legal"] += best in ucis

        if exp in ("e1_fen_move", "e3_fen_move_next_fen"):  # e1: move + <eos>; e3: move + newline
            prompt, completions = pol.encode(board, ucis)
            completion = completions[ucis.index(best)]
            n["format_ok"] += ids[:len(prompt) + len(completion)] == prompt + completion
            context = prompt
        else:
            bench_prompt, k = pol.e2_prompt(board)
            stored_k = int(text.split("<k>\n", 1)[1].split("\n", 1)[0])
            train_prompt = bench_prompt
            if k != stored_k:  # training k = min(5, moves recorded); the benchmark uses min(5, legal moves)
                n["k_differs"] += 1
                train_prompt = [pol.bos] + tok(f"<fen>\n{norm}\n<k>\n{stored_k}\n<moves>\n", add_special_tokens=False)["input_ids"]
            n["format_ok"] += ids[:len(train_prompt)] == train_prompt
            at = ids.index(pol.best_move_id)
            true_context = train_prompt + ids[len(train_prompt):at] + pol.marker
            n["true_list_ok"] += true_context + pol.e2_completion(best) == ids
            # decision given the TRUE list (what eval_move_exact measures, restricted to legal moves)
            true_scores = pol.score(true_context, [pol.e2_completion(u) for u in ucis])
            n["true_list_hit"] += ucis[int(np.argmax(true_scores))] == best
            # the model's own list (from the benchmark's prompt): generate() vs a hand-written loop
            prompt = bench_prompt
            generated = pol.e2_generate(prompt, [pol.best_move_id, pol.eos])
            longest = max(longest, len(generated))
            if row_number < args.manual_greedy_rows:
                manual, margins = manual_greedy(model, prompt, [pol.best_move_id, pol.eos], BM.E2_MAX_NEW_TOKENS)
                n["gen_checked"] += 1
                if manual == generated:
                    n["gen_same"] += 1
                else:
                    first = next(j for j in range(min(len(manual), len(generated)) + 1)
                                 if j == min(len(manual), len(generated)) or manual[j] != generated[j])
                    if first < len(margins) and margins[first] < NEAR_TIE:
                        n["gen_near_tie"] += 1
                    else:
                        print(f"     row {i}: generate() and the manual loop differ at token {first}", flush=True)
            well_formed = bool(generated) and generated[-1] == pol.best_move_id
            list_ids = generated[:-1] if well_formed else [t for t in generated if t != pol.eos]
            context = prompt + list_ids + ([] if well_formed else pol.newline) + pol.marker
            completions = [pol.e2_completion(u) for u in ucis]

        # choose_legal vs independent unbatched scoring (for e2 in the model's own list context)
        move, info = pol.choose_legal(board)
        independent = [logp_of(model, context, c) for c in completions]
        ind = ucis[int(np.argmax(independent))]
        if ind == move:
            n["legal_agree"] += 1
        elif abs(independent[ucis.index(ind)] - independent[ucis.index(move)]) < NEAR_TIE:
            n["legal_near_tie"] += 1
        else:
            print(f"     row {i}: choose_legal {move} vs independent {ind} "
                  f"({independent[ucis.index(move)]:.4f} vs {independent[ucis.index(ind)]:.4f})", flush=True)
        n["legal_hit"] += move == best
        g, ginfo = pol.choose_greedy(board, random.Random(0))
        n["greedy_fallback"] += ginfo["source"] == "random_fallback"
        n["greedy_hit"] += g == best
        for target, d in ((diag_legal, info.get("diag", {})), (diag_greedy, ginfo.get("diag", {}))):
            for key, value in d.items():
                target[key] = target.get(key, 0) + value

    rows = n["rows"]
    print(n, flush=True)
    check(n["fen_ok"] == rows, f"stored FEN -> board -> normalized FEN round trip {n['fen_ok']}/{rows}")
    check(n["best_legal"] == rows, f"stored best move is legal {n['best_legal']}/{rows}")
    if exp in ("e1_fen_move", "e3_fen_move_next_fen"):
        check(n["format_ok"] == rows, f"bench prompt + best-move completion == stored training tokens {n['format_ok']}/{rows}")
    else:
        check(n["format_ok"] == rows, f"bench prompt == stored training tokens {n['format_ok']}/{rows} "
                                      f"(k from min(5, legal) differs from the stored k in {n['k_differs']} rows)")
        check(n["true_list_ok"] == rows, f"prompt + true list + '<best_move>\\n' + move + <eos> == stored row {n['true_list_ok']}/{rows}")
        check(n["gen_same"] + n["gen_near_tie"] == n["gen_checked"],
              f"generate() == hand-written greedy loop {n['gen_same']}/{n['gen_checked']} (+{n['gen_near_tie']} near-ties)")
        check(longest <= BM.E2_MAX_NEW_TOKENS - 28, f"longest list generation {longest} tokens (limit {BM.E2_MAX_NEW_TOKENS})")
        print(f"     decision given the TRUE list == stored best move: {n['true_list_hit'] / rows:.3f}")
        print(f"     list diagnostics (legal pass): {diag_legal}")
        print(f"     list diagnostics (greedy pass): {diag_greedy}")
    check(n["legal_agree"] + n["legal_near_tie"] == rows,
          f"choose_legal == independent arg-max {n['legal_agree']}/{rows} (+{n['legal_near_tie']} near-ties)")
    print(f"legal decoding == stored best move: {n['legal_hit'] / rows:.3f}; greedy: {n['greedy_hit'] / rows:.3f}; "
          f"greedy fallbacks {n['greedy_fallback']}; {time.time() - t0:.0f} s", flush=True)
    print(f"BENCH MODEL CHECK {exp}", "FAILED: " + "; ".join(FAILURES) if FAILURES else "PASSED", flush=True)
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
