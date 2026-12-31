#!/usr/bin/env python3
"""Gate before the Gemma 4 E2B e1 benchmarks (bench.py experiment g4_e1_fen_move). CPU, fp32 (+ the bf16 table).

  A format:  on --rows strided held-out rows of data/gemma4_e1 (the audited store the model trained on), the board
             rebuilt from the stored FEN normalizes back to it and bench's prompt + best-move completion equal the
             stored tokens (and the tokenizer is the store's)
  B weights: the loaded model holds exactly the checkpoint's tensors (the per-layer table bit-identical in bf16, every
             other tensor fp32 and equal), and has no vision/audio tower
  C scoring: choose_legal == the arg-max of independently computed log p(completion) (unbatched, unpadded stock
             forwards) on --positions positions (near-ties < 1e-3 accepted and counted)
  D sanity:  legal decoding reproduces the stored best move on the --rows rows at least --min-top1 of the time
             (training's held-out best-move exact match is ~50%; a broken mode would be ~1/30)
  E greedy:  choose_greedy returns a legal move on the --positions positions; reports fallbacks
Requires TRAINING_COMPLETE unless --allow-incomplete (tests on an intermediate checkpoint).
"""
import argparse
import random
import sys
from pathlib import Path

import chess
import numpy as np
import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import bench as BM  # noqa: E402
from chess_dataset import ChessDataset  # noqa: E402
from check_bench_e5 import to_board  # noqa: E402

FAIL = []


def check(ok, message):
    print(("ok   " if ok else "FAIL ") + message, flush=True)
    if not ok:
        FAIL.append(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(ROOT / "ckpt/gemma4-e2b-e1"))
    parser.add_argument("--tokenizer-dir", default=str(ROOT / "data/gemma4_e1/tokenizer"))
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--rows", type=int, default=150)
    parser.add_argument("--positions", type=int, default=10)
    parser.add_argument("--min-top1", type=float, default=0.30)
    args = parser.parse_args()
    torch.set_num_threads(16)
    model_dir = Path(args.model_dir)
    if not args.allow_incomplete and not (model_dir / "TRAINING_COMPLETE").exists():
        raise SystemExit(f"FAIL: {model_dir} has no TRAINING_COMPLETE (Gemma 4 training not finished)")
    pol = BM.Policy(BM.G4E1, str(model_dir), args.tokenizer_dir, "cpu")
    tok, model = pol.tok, pol.model

    # B weights
    files = sorted(model_dir.glob("model*.safetensors"))
    stored, same, n = {}, 0, 0
    state = model.state_dict()
    for f in files:
        with safe_open(str(f), framework="pt") as h:
            for k in h.keys():
                t = h.get_tensor(k)
                key = k if k in state else None
                if key is None:
                    continue
                n += 1
                mine = state[key]
                dtype_ok = mine.dtype == torch.bfloat16 if "embed_tokens_per_layer" in k else mine.dtype == torch.float32
                same += dtype_ok and torch.equal(mine.cpu().to(t.dtype), t)
                stored[k] = str(t.dtype)
    ple_dtype = model.model.language_model.embed_tokens_per_layer.weight.dtype
    check(n > 100 and same == n, f"loaded tensors equal the checkpoint's {same}/{n}")
    check(ple_dtype == torch.bfloat16 and not any(hasattr(model.model, x) for x in BM.G4_MULTIMODAL),
          f"per-layer table kept in {ple_dtype}; vision/audio towers removed")

    # A format and D sanity
    ds = ChessDataset(ROOT / "data/gemma4_e1/e1_fen_move/validation_tokens")
    fmt = hit = 0
    rows = np.linspace(0, len(ds) - 1, args.rows).astype(int)
    for i in rows:
        item = ds[int(i)]
        ids = item["input_ids"].tolist()
        text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        norm = text.split("<fen>\n", 1)[1].split("\n", 1)[0]
        best = "".join(tok.convert_ids_to_tokens(ids[item["move_start"]:item["move_end"]]))
        board = to_board(norm)
        ucis = sorted(m.uci() for m in board.legal_moves)
        prompt, completions = pol.encode(board, ucis)
        fmt += BM.normalize_fen(board.fen()) == norm and best in ucis and prompt + completions[ucis.index(best)] == ids
        hit += pol.choose_legal(board)[0] == best
    check(fmt == len(rows), f"bench prompt + best-move completion == stored training tokens {fmt}/{len(rows)}")
    check(hit / len(rows) >= args.min_top1, f"legal decoding reproduces the stored best move {hit}/{len(rows)} "
                                            f"({hit / len(rows):.3f} >= {args.min_top1})")

    # C scoring and E greedy
    agree = near = legal = fallback = 0
    for i in rows[:args.positions]:
        ids = ds[int(i)]["input_ids"].tolist()
        board = to_board(tok.decode(ids, skip_special_tokens=False).split("<fen>\n", 1)[1].split("\n", 1)[0])
        ucis = sorted(m.uci() for m in board.legal_moves)
        prompt, completions = pol.encode(board, ucis)
        independent = []
        for c in completions:
            with torch.no_grad():
                lp = torch.log_softmax(model(input_ids=torch.tensor([prompt + c])).logits[0].float(), -1)
            independent.append(sum(float(lp[len(prompt) + k - 1, t]) for k, t in enumerate(c)))
        best = ucis[int(np.argmax(independent))]
        chosen = pol.choose_legal(board)[0]
        if chosen == best:
            agree += 1
        elif abs(independent[ucis.index(best)] - independent[ucis.index(chosen)]) < 1e-3:
            near += 1
        else:
            print(f"     {board.fen()}: choose_legal {chosen} vs independent {best}", flush=True)
        g, info = pol.choose_greedy(board, random.Random(0))
        legal += chess.Move.from_uci(g) in board.legal_moves
        fallback += info["source"] == "random_fallback"
    check(agree + near == args.positions, f"choose_legal == independent arg-max {agree}/{args.positions} (+{near} near-ties)")
    check(legal == args.positions, f"choose_greedy returns a legal move {legal}/{args.positions} ({fallback} random fallbacks)")
    print("G4 BENCH CHECK " + ("FAILED: " + "; ".join(FAIL) if FAIL else "PASSED"), flush=True)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
