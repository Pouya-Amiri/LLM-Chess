#!/usr/bin/env python3
"""Gate before the e0 benchmark (Gemma 3 270M instruct, prompted, no chess training).
CPU, fp32, the real instruct model (default models/gemma-3-270m-it). Exits non-zero on any failed check.

Positions: --positions positions from seeded random games (4-80 plies from the start), so the prompt's PGN varies.
  A chat format: the instruct tokenizer's own apply_chat_template(user turn, add_generation_prompt) equals "<bos>" +
    bench.e0_chat_text(board), as text and as token ids (the benchmark builds the prompt explicitly)
  B scoring: choose_legal == the arg-max of independently computed log p(move + <end_of_turn>) from unbatched, unpadded
    stock forwards (near-ties < 1e-3 nats accepted and counted); every reply spells its move (asserted in encode)
  C free replies: choose_greedy returns a legal move on every position; reports how often the reply itself was a
    usable move (UCI or SAN) instead of a random fallback
"""
import argparse
import random
import sys
from pathlib import Path

import chess
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import bench as BM  # noqa: E402

FAIL = []


def check(ok, message):
    print(("ok   " if ok else "FAIL ") + message, flush=True)
    if not ok:
        FAIL.append(message)


def positions(n, seed):
    rng, out = random.Random(seed), []
    while len(out) < n:
        board = chess.Board()
        for _ in range(rng.randint(4, 80)):
            if board.is_game_over():
                break
            board.push(rng.choice(sorted(board.legal_moves, key=chess.Move.uci)))
        if not board.is_game_over() and board.legal_moves.count() > 1:
            out.append(board)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(ROOT / "models/gemma-3-270m-it"))
    parser.add_argument("--positions", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    torch.set_num_threads(8)
    pol = BM.Policy(BM.E0, args.model_dir, None, "cpu")
    tok, model = pol.tok, pol.model
    if not getattr(tok, "chat_template", None):
        raise SystemExit("FAIL: the tokenizer in --model-dir has no chat template (is this the instruct model?)")
    boards = positions(args.positions, args.seed)
    text_ok = ids_ok = agree = near = greedy_legal = usable = 0
    lengths = []
    for board in boards:
        messages = [{"role": "user", "content": BM.e0_user_text(board)}]
        ref_text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        ref_ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        if hasattr(ref_ids, "keys"):  # a BatchEncoding (a UserDict, not a dict) in this transformers version
            ref_ids = ref_ids["input_ids"]
        text_ok += ref_text == "<bos>" + BM.e0_chat_text(board)
        ucis = sorted(m.uci() for m in board.legal_moves)
        prompt, completions = pol.encode(board, ucis)
        ids_ok += list(ref_ids) == prompt
        lengths.append(len(prompt))
        move = pol.choose_legal(board)[0]
        independent = []
        for c in completions:
            with torch.no_grad():
                lp = torch.log_softmax(model(input_ids=torch.tensor([prompt + c])).logits[0].float(), -1)
            independent.append(sum(float(lp[len(prompt) + i - 1, t]) for i, t in enumerate(c)))
        best = ucis[int(np.argmax(independent))]
        if best == move:
            agree += 1
        elif abs(independent[ucis.index(best)] - independent[ucis.index(move)]) < 1e-3:
            near += 1
        else:
            print(f"     {board.fen()}: choose_legal {move} vs independent {best}", flush=True)
        g, info = pol.choose_greedy(board, random.Random(0))
        greedy_legal += chess.Move.from_uci(g) in board.legal_moves
        usable += info["source"] == "greedy"
        if info["source"] != "greedy":
            print(f"     free reply not a legal move: {info.get('raw')!r}", flush=True)
    n = len(boards)
    check(text_ok == n, f"apply_chat_template text == '<bos>' + bench.e0_chat_text {text_ok}/{n}")
    check(ids_ok == n, f"apply_chat_template ids == bench prompt ids {ids_ok}/{n} (prompt {min(lengths)}-{max(lengths)} tokens)")
    check(agree + near == n, f"choose_legal == independent arg-max {agree}/{n} (+{near} near-ties)")
    check(greedy_legal == n, f"choose_greedy returns a legal move {greedy_legal}/{n}")
    print(f"     free replies that were a usable move: {usable}/{n} (the rest are random fallbacks in greedy decoding)")
    print("E0 BENCH CHECK " + ("FAILED: " + "; ".join(FAIL) if FAIL else "PASSED"), flush=True)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
