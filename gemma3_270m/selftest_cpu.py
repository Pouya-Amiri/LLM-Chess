#!/usr/bin/env python3
"""CPU self-test of the four-experiment pipeline with real code on small inputs (login-node safe).

    chess_env/bin/python gemma3_270m/selftest_cpu.py SCRATCH_DIR

Data (build_data.py on 3,000-row slices of two real lookup buckets):
  * same positions in the same order as the audited base corpus;
  * e2 tokens = the audited base-corpus tokens + <bos>, with the <ctrl> ids shifted by
    the one extra marker (independent check of the whole e2 text and tokenization);
  * e1, e3, e4 decode to exactly the expected text, rebuilt here from the source
    parquet rows; e3's resulting FEN is re-derived by replaying the move with
    python-chess and normalizing with the vectorised implementation;
  * loss starts at <best_move> (e1, e3, e4) / <moves> (e2); move spans decode to the best move;
  * the ChessBench move table equals searchless_chess's.
Models:
  * real Gemma 3 270M: embeddings tied; e1 resize and e4 vocabulary surgery consistent;
    e4 rows copied from the right Gemma rows; selective loss = stock loss for both;
    e4 model survives save/reload with identical logits;
  * chunked cross-entropy = unchunked (loss and gradients);
  * the best-move exact-match metric = actual greedy generation, row by row;
  * training loop on tiny random Gemma 3 models (e2 Gemma vocabulary, e4 chess vocabulary):
    held-out eval at step 0 with move metrics, loss decreases, gradient accumulation,
    resume from a checkpoint reproduces the run, checkpoint reloads with identical loss.
"""
import importlib.util
import shutil
import sys
from pathlib import Path

import chess
import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_data as B  # noqa: E402
import train as T  # noqa: E402
from chess_dataset import ChessDataset, collate  # noqa: E402
from chess_vocab import MOVES, ChessVocab  # noqa: E402

REAL = HERE.parent
SCRATCH = Path(sys.argv[1]).resolve()
ROWS = 3000


def check(condition, message):
    if not condition:
        raise SystemExit(f"FAIL: {message}")
    print(f"ok   {message}", flush=True)


# ------------------------------------------------------------------ move table
spec = importlib.util.spec_from_file_location("sc_utils", REAL / "searchless_chess/src/utils.py")
sc_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc_utils)
check(MOVES == [sc_utils.ACTION_TO_MOVE[i] for i in range(sc_utils.NUM_ACTIONS)],
      f"move vocabulary = ChessBench action table ({len(MOVES)} moves, same order)")

# ------------------------------------------------------------------ data on slices
shutil.rmtree(SCRATCH, ignore_errors=True)
(SCRATCH / "lookup").mkdir(parents=True)
for b in range(2):
    pl.read_parquet(REAL / f"buckets/lookup/bucket_{b:04d}.parquet", n_rows=ROWS).write_parquet(
        SCRATCH / f"lookup/bucket_{b:04d}.parquet")
B.INPUT_DIR, B.DATA_DIR, B.N_BUCKETS, B.CHECK_CORPUS = SCRATCH / "lookup", SCRATCH / "data", 2, False
B.TOKENIZER_DIR = B.DATA_DIR / "tokenizer"
B.ROOT = T.ROOT = SCRATCH
B.prepare_tokenizer()
for b in range(2):
    B.build_bucket(b)
for e in B.EXPERIMENTS:
    B.build_index(e)
    B.audit(e)
B.verify("e3_fen_move_next_fen", samples=1)
B.verify("e4_fen_move_chess_vocab", samples=1)

from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(B.TOKENIZER_DIR)
tok_g3 = AutoTokenizer.from_pretrained(REAL / "data/base_corpus/tokenizer")
vocab = ChessVocab()
ctrl0_ours, ctrl0_g3 = tok.convert_tokens_to_ids("<ctrl0>"), tok_g3.convert_tokens_to_ids("<ctrl0>")
moves_g3 = {tok_g3.convert_tokens_to_ids(t): tok.convert_tokens_to_ids(t) for t in ("<fen>", "<k>", "<moves>", "<best_move>")}


def g3_to_ours(i):
    return moves_g3.get(i, i + (ctrl0_ours - ctrl0_g3) if i >= ctrl0_g3 else i)


def load_rows(e, split, b):
    d = B.DATA_DIR / e / f"{split}_tokens"
    a = {p: np.load(d / f"bucket_{b:04d}_{p}.npy") for p in B.PARTS}
    return [(a["tokens"][a["offsets"][r]:a["offsets"][r + 1]].tolist(), int(a["ctx_lens"][r]),
             int(a["move_start"][r]), int(a["move_end"][r]), a["keys"][r]) for r in range(len(a["keys"]))]


for b in range(2):
    source = pl.read_parquet(SCRATCH / f"lookup/bucket_{b:04d}.parquet")
    by_key = {}
    for fen, best in zip(source["fen"], source["best_move"]):
        norm_frame = B.g3.normalize_fens(pl.DataFrame({"fen": [fen], "best_move": [best]}))
        by_key[B.g3.digest(norm_frame["normalized_fen"][0])] = (fen, best, norm_frame["normalized_fen"][0])
    for split in ("train", "validation"):
        d3 = REAL / f"data/base_corpus/{split}_tokens"
        k3 = np.load(d3 / f"bucket_{b:04d}_keys.npy", mmap_mode="r")
        t3, o3 = np.load(d3 / f"bucket_{b:04d}_tokens.npy", mmap_mode="r"), np.load(d3 / f"bucket_{b:04d}_offsets.npy", mmap_mode="r")
        rows = {e: load_rows(e, split, b) for e in B.EXPERIMENTS}
        n = len(rows["e1_fen_move"])
        check(all(len(v) == n for v in rows.values()) and
              all(np.array_equal(np.array([r[4] for r in rows[e]]), k3[:n]) for e in B.EXPERIMENTS),
              f"bucket {b} {split}: all four stores hold the base corpus positions in order ({n} rows)")
        ok = {e: 0 for e in B.EXPERIMENTS}
        for i in range(n):
            fen, best, norm = by_key[bytes(rows["e1_fen_move"][i][4]).ljust(32, b"\0")]  # S32 drops trailing NULs
            board = chess.Board(fen)
            board.push(chess.Move.from_uci(best))
            next_norm = B.g3.normalize_fens(pl.DataFrame({"fen": [board.fen()], "best_move": [best]}))["normalized_fen"][0]
            expect = {"e1_fen_move": f"<bos><fen>\n{norm}\n<best_move>\n{best}<eos>",
                      "e3_fen_move_next_fen": f"<bos><fen>\n{norm}\n<best_move>\n{best}\n<next_fen>\n{next_norm}<eos>"}
            first_loss = {"e1_fen_move": "<best_move>", "e2_fen_k_moves": "<moves>", "e3_fen_move_next_fen": "<best_move>"}
            for e in ("e1_fen_move", "e2_fen_k_moves", "e3_fen_move_next_fen"):
                ids, ctx, ms, me, _ = rows[e][i]
                good = (tok.convert_ids_to_tokens(ids[ctx]) == first_loss[e]
                        and "".join(tok.convert_ids_to_tokens(ids[ms:me])) == best)
                if e == "e2_fen_k_moves":
                    good &= ids == [tok.bos_token_id] + [g3_to_ours(x) for x in t3[int(o3[i]):int(o3[i + 1])].tolist()]
                else:
                    good &= tok.decode(ids) == expect[e]
                ok[e] += good
            ids, ctx, ms, me, _ = rows["e4_fen_move_chess_vocab"][i]
            ok["e4_fen_move_chess_vocab"] += (vocab.tokens[ids[ctx]] == "<best_move>" and me == ms + 1 and
                                              vocab.decode(ids) == " ".join(["<bos>", "<fen>", *norm, "<best_move>", best, "<eos>"])
                                              and vocab.tokens[ids[ms]] == best)
        for e in B.EXPERIMENTS:
            check(ok[e] == n, f"bucket {b} {split} {e}: text, loss start and move span correct in {ok[e]}/{n} rows")

# ------------------------------------------------------------------ real Gemma 3 270M
probe_rows = {e: ChessDataset(B.DATA_DIR / e / "validation_tokens") for e in B.EXPERIMENTS}
base = T.AutoModelForCausalLM.from_pretrained(REAL / "models/gemma-3-270m", dtype=torch.float32)
check(base.get_input_embeddings().weight.data_ptr() == base.lm_head.weight.data_ptr(), "270M: input/output embeddings tied")
base_rows = base.get_input_embeddings().weight.data.clone()
del base
cpu = torch.device("cpu")
for e in ("e1_fen_move", "e4_fen_move_chess_vocab"):
    torch.manual_seed(0)
    model = T.build_model(e, REAL / "models/gemma-3-270m", tok, fresh=True)
    batch = collate([probe_rows[e][i] for i in range(8)], pad_token_id=0)
    loss, reference = T.dry_run(model, batch, cpu)
    check(abs(loss - reference) < 1e-4, f"270M {e}: selective loss {loss:.5f} == stock loss {reference:.5f}")
    if e == "e4_fen_move_chess_vocab":
        w = model.get_input_embeddings().weight.data
        char_ok = all(torch.equal(w[vocab.id[c]], base_rows[tok(c, add_special_tokens=False)["input_ids"][0]])
                      for c in "pnbrqkPNBRQK.|-w0123456789")
        special_ok = torch.equal(w[:4], base_rows[:4])
        move_ok = torch.allclose(w[vocab.id["e2e4"]], torch.stack([base_rows[tok(c, add_special_tokens=False)["input_ids"][0]]
                                                                    for c in "e2e4"]).mean(0), atol=1e-2)
        check(char_ok and special_ok and move_ok and w.shape[0] == len(vocab),
              f"e4 vocabulary surgery: {w.shape[0]} rows; specials/FEN chars copied from Gemma, moves = mean of their characters")
        model.save_pretrained(SCRATCH / "e4_saved")
        reloaded = T.AutoModelForCausalLM.from_pretrained(SCRATCH / "e4_saved", dtype=torch.float32)
        with torch.no_grad():
            a = type(model).forward(model, input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            r = reloaded(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        check(torch.equal(a, r) and reloaded.get_input_embeddings().weight.data_ptr() == reloaded.lm_head.weight.data_ptr(),
              "e4 model saves and reloads with identical logits and tied embeddings")
    # metric = greedy generation, row by row
    agree = 0
    for i in range(12):
        item = probe_rows[e][i]
        single = collate([item], pad_token_id=0)
        exact = T.move_metrics(model, [single], cpu)["eval_move_exact"]
        prompt = item["input_ids"][:item["move_start"]][None]
        patched = model.__dict__.pop("forward")  # generate() must use the stock forward
        with torch.no_grad():
            out = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                 max_new_tokens=item["move_end"] - item["move_start"], do_sample=False,
                                 pad_token_id=0, eos_token_id=1)
        model.forward = patched
        greedy = out[0, item["move_start"]:].tolist() == item["input_ids"][item["move_start"]:item["move_end"]].tolist()
        agree += (exact == 1.0) == greedy
    check(agree == 12, f"270M {e}: move exact-match metric = greedy generation in {agree}/12 rows")
    if e == "e4_fen_move_chess_vocab":
        grads = {}
        for chunk in (10 ** 9, 3):
            T.CE_CHUNK = chunk
            model.zero_grad(set_to_none=True)
            value = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"]).loss
            value.backward()
            grads[chunk] = (value.item(), {n: p.grad.clone() for n, p in model.named_parameters()})
        T.CE_CHUNK = 2048
        worst = max(float((grads[10 ** 9][1][n] - grads[3][1][n]).abs().max() / (grads[10 ** 9][1][n].abs().max() + 1e-12))
                    for n in grads[3][1])
        check(abs(grads[10 ** 9][0] - grads[3][0]) < 1e-5 and worst < 1e-4,
              f"chunked cross-entropy = unchunked (max relative gradient difference {worst:.1e})")
    del model

# ------------------------------------------------------------------ training loop on tiny models
from transformers import AutoConfig  # noqa: E402
config = AutoConfig.from_pretrained(REAL / "models/gemma-3-270m")
config.num_hidden_layers, config.hidden_size, config.intermediate_size = 2, 64, 128
config.num_attention_heads, config.num_key_value_heads, config.head_dim = 2, 1, 32
config.layer_types = ["sliding_attention", "full_attention"]
torch.manual_seed(0)
tiny_dir = SCRATCH / "tiny_gemma3"
T.AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(tiny_dir)
tok.save_pretrained(tiny_dir)


def run(e, output_dir, steps, resume):
    args = T.parse_args(["--experiment", e, "--model-path", str(tiny_dir), "--data-root", str(B.DATA_DIR),
                         "--output-dir", str(output_dir), "--max-steps", str(steps), "--global-batch", "8",
                         "--micro-batch", "4", "--eval-steps", "10", "--save-steps", "15", "--save-total-limit", "5",
                         "--logging-steps", "1", "--eval-rows", "16", "--workers", "0", "--sampler-chunk", "1000",
                         "--report-to", "none", "--lr", "1e-3", "--warmup-ratio", "0.1",
                         "--resume" if resume else "--no-resume"])
    torch.manual_seed(args.seed)
    tokenizer, train_data, validation_all, validation_data = T.load_data(args)
    last = T.get_last_checkpoint(str(output_dir)) if resume else None
    model = T.build_model(e, args.model_path, tokenizer, fresh=last is None)
    T.dry_run(model, collate([validation_all[i] for i in range(8)], 0), cpu)
    if last is None:  # the first global batch, recomputed by hand: mean of the micro-batch mean losses
        sampler = T.LengthGroupedChunkSampler(train_data, block=4, seed=args.seed, chunk_size=1000)
        order = list(iter(sampler))[:8]
        with torch.no_grad():
            expected_first = sum(model(**{k: v for k, v in collate([train_data[i] for i in order[j:j + 4]], 0).items()
                                         if k in ("input_ids", "attention_mask", "labels")}).loss.item()
                                 for j in (0, 4)) / 2
    trainer, callback = T.build_trainer(args, model, 0, train_data, validation_data, use_gpu=False)
    trainer.train(resume_from_checkpoint=last)
    T.finish(args, trainer, callback, tokenizer)
    if last is None:
        logged = next(h["loss"] for h in trainer.state.log_history if h.get("step") == 1 and "loss" in h)
        check(abs(logged - expected_first) < 1e-3,
              f"{e}: logged step-1 loss {logged:.4f} = mean micro-batch loss {expected_first:.4f} (no accumulation scaling)")
    return trainer


for e in ("e2_fen_k_moves", "e4_fen_move_chess_vocab"):
    full = run(e, SCRATCH / f"{e}_full", 30, resume=False)
    hist = {h["step"]: h for h in full.state.log_history if "loss" in h}
    check(any("eval_move_exact" in h and h["step"] == 0 for h in full.state.log_history) and hist[30]["loss"] < hist[1]["loss"],
          f"{e}: eval at step 0 with move metrics; loss {hist[1]['loss']:.3f} -> {hist[30]['loss']:.3f} (global batch 8 = 4 x 2)")
    resumed_dir = SCRATCH / f"{e}_resumed"
    resumed_dir.mkdir()
    shutil.copytree(SCRATCH / f"{e}_full/checkpoint-15", resumed_dir / "checkpoint-15")
    resumed = {h["step"]: h["loss"] for h in run(e, resumed_dir, 30, resume=True).state.log_history if "loss" in h}
    diff = max(abs(resumed[s] - hist[s]["loss"]) for s in range(16, 31))
    check(diff < 1e-4, f"{e}: resume from checkpoint-15 reproduces steps 16-30 (max |Δloss| {diff:.1e})")
    reloaded = T.AutoModelForCausalLM.from_pretrained(SCRATCH / f"{e}_full/checkpoint-30", dtype=torch.float32)
    batch = collate([probe_rows[e][i] for i in range(4)], 0)
    with torch.no_grad():
        stock = reloaded(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"]).loss.item()
        trained = type(full.model).forward(full.model, input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                           labels=batch["labels"]).loss.item()
    check(abs(stock - trained) < 1e-4, f"{e}: checkpoint reloads with AutoModelForCausalLM, identical loss ({stock:.5f})")
print("ALL CHECKS PASSED")
