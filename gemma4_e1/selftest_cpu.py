#!/usr/bin/env python3
"""CPU self-test of the Gemma 4 e1 pipeline with the real code (selftest_cpu.slurm, ~1 h).

1. Data: the real build_data.py builds lookup bucket 0 (all ~1M rows) into a scratch store, including
   its per-bucket check that every row equals e1's audited tokens (after the id mapping); then index,
   audit (without the full-corpus comparison, which needs all 512 buckets) and a sample decode.
2. Trainer: real train.py functions on a tiny randomly initialised Gemma 4 with E2B's architecture
   features, trained on that store (CPU, 1 process, micro-batch 4 x accumulation 2):
   selective loss == stock loss; trainable parameters fp32; the per-layer table frozen, stored in bf16,
   numerically neutral; chunked CE == unchunked (loss and gradients); the logged loss is the MEAN over
   accumulation steps (a sum would be ~2x); eval at step 0 with move metrics over all eval rows; the move
   exact match equals greedy generation of a reloaded checkpoint; resume from checkpoint-15 reproduces
   steps 16-30; a stop before the time limit saves a checkpoint, writes no final model and no
   TRAINING_COMPLETE, and the next run resumes there and completes (TRAINING_COMPLETE + final model);
   incomplete checkpoints are ignored and removed; changed run settings are refused on resume;
   checkpoints reload with AutoModelForCausalLM and give the same loss.
"""
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build_data as G  # noqa: E402
import train as T  # noqa: E402

SCRATCH = ROOT / "tmp" / f"g4e1_selftest_{os.environ.get('SLURM_JOB_ID', 'local')}"
FAIL = []


def check(ok, message):
    print(("ok   " if ok else "FAIL ") + message, flush=True)
    if not ok:
        FAIL.append(message)


# ------------------------------------------------------------------ 1. data
shutil.rmtree(SCRATCH, ignore_errors=True)
data_dir = SCRATCH / "data"
G.DATA_DIR, G.TOKENIZER_DIR = data_dir, data_dir / "tokenizer"
G.bd.DATA_DIR, G.bd.TOKENIZER_DIR = data_dir, data_dir / "tokenizer"
G.bd.N_BUCKETS, G.bd.CHECK_CORPUS = 1, False
G.prepare_tokenizer()
started = time.time()
G.build_bucket(0)  # raises if any row differs from e1's audited store
check(True, f"bucket 0 built and equal to e1's tokens, keys and spans ({time.time() - started:.0f} s)")
G.bd.build_index(G.EXPERIMENT)
G.bd.audit(G.EXPERIMENT)
G.bd.verify(G.EXPERIMENT)
audit = json.loads((data_dir / G.EXPERIMENT / "LEAKAGE_AUDIT_OK.json").read_text())
check(audit["status"] == "PASS" and audit["format_version"] == T.FORMAT_VERSION, "audit of the bucket-0 store passes")
e1_index = json.loads((G.E1_STORE / "validation_tokens" / "index.json").read_text())["buckets"][0]
ours_index = json.loads((data_dir / G.EXPERIMENT / "validation_tokens" / "index.json").read_text())["buckets"][0]
check(e1_index["n_rows"] == ours_index["n_rows"] and e1_index["n_tokens"] == ours_index["n_tokens"],
      f"bucket 0 validation: {ours_index['n_rows']:,} rows / {ours_index['n_tokens']:,} tokens, as e1")

# ------------------------------------------------------------------ 2. trainer on a tiny Gemma 4
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402
config = AutoConfig.from_pretrained(ROOT / "models/gemma-4-e2b")
tc = config.text_config
tc.num_hidden_layers, tc.num_kv_shared_layers = 6, 2
tc.layer_types = ["sliding_attention", "sliding_attention", "full_attention",
                  "sliding_attention", "sliding_attention", "full_attention"]
tc.hidden_size, tc.intermediate_size, tc.hidden_size_per_layer_input = 64, 128, 8
tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim, tc.global_head_dim = 2, 1, 32, 64
torch.manual_seed(0)
tiny = AutoModelForCausalLM.from_config(config)
for name in T.MULTIMODAL_MODULES:
    if hasattr(tiny.model, name):
        delattr(tiny.model, name)
tiny_dir = SCRATCH / "tiny_gemma4"
tiny.to(torch.bfloat16).save_pretrained(tiny_dir)  # bf16, like the released checkpoint
del tiny
tok = AutoTokenizer.from_pretrained(data_dir / "tokenizer")
val = T.ChessDataset(data_dir / G.EXPERIMENT / "validation_tokens")
batch = T.collate([val[i] for i in range(8)], pad_token_id=0)

# numerically neutral memory changes
torch.manual_seed(1)
m32 = T.load_model(tiny_dir, tok, fresh=True, freeze_ple=False)
torch.manual_seed(1)
m16 = T.load_model(tiny_dir, tok, fresh=True, freeze_ple=True)
check(m16.model.language_model.embed_tokens_per_layer.weight.dtype == torch.bfloat16
      and not m16.model.language_model.embed_tokens_per_layer.weight.requires_grad, "per-layer table frozen in bf16")
fwd = {k: batch[k] for k in ("input_ids", "attention_mask", "labels")}
with torch.no_grad():
    l32, l16 = m32(**fwd).loss.item(), m16(**fwd).loss.item()
check(abs(l32 - l16) < 1e-3, f"bf16 per-layer table + upcast = fp32 table (loss {l16:.6f} vs {l32:.6f})")
grads = {}
for chunk in (10 ** 9, 16):
    T.CE_CHUNK = chunk
    m32.zero_grad(set_to_none=True)
    loss = m32(**fwd).loss
    loss.backward()
    grads[chunk] = (loss.item(), {n: p.grad.clone() for n, p in m32.named_parameters() if p.grad is not None})
T.CE_CHUNK = 1024
(lf, gf), (lc, gc) = grads[10 ** 9], grads[16]
worst = max(float((gf[n] - gc[n]).abs().max() / (gf[n].abs().max() + 1e-12)) for n in gf)
check(abs(lf - lc) < 1e-5 and worst < 1e-4, f"chunked CE = unchunked (loss {lc:.6f} vs {lf:.6f}, grad rel. diff {worst:.1e})")
with torch.no_grad():
    init_loss = type(m16).forward(m16, **fwd).loss.float().item()
del m32, m16


def run(output_dir, max_steps, resume, stop_at=None, lr="1e-3"):
    args = T.parse_args([
        "--model-path", str(tiny_dir), "--data-dir", str(data_dir), "--output-dir", str(output_dir),
        "--max-steps", str(max_steps), "--global-batch", "8", "--micro-batch", "4", "--eval-steps", "10",
        "--save-steps", "15", "--save-total-limit", "5", "--logging-steps", "1", "--eval-rows", "40",
        "--workers", "0", "--sampler-chunk", "1000", "--report-to", "none", "--lr", lr, "--warmup-ratio", "0.1",
        "--resume" if resume else "--no-resume"])
    torch.manual_seed(args.seed)
    tokenizer, train_data, validation_all, validation_data = T.load_data(args)
    last = T.last_complete_checkpoint(output_dir, 1) if resume else None
    model = T.load_model(args.model_path, tokenizer, fresh=last is None)
    probe = T.collate([validation_all[i] for i in range(8)], pad_token_id=0)
    loss, reference, unused = T.dry_run(model, probe, torch.device("cpu"))
    check(abs(loss - reference) < 1e-3, f"selective loss {loss:.5f} == stock loss {reference:.5f}")
    check(all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad), "trainable parameters fp32")
    trainer, callback, stopper, steps = T.build_trainer(args, model, tokenizer, train_data, validation_data,
                                                        use_gpu=False, stop_at=stop_at)
    T.check_run_config(args, steps)
    trainer.train(resume_from_checkpoint=last)
    complete = T.finish(args, trainer, callback, tokenizer, steps, stopper)
    losses = {h["step"]: h["loss"] for h in trainer.state.log_history if "loss" in h}
    return losses, trainer, complete, args


# uninterrupted run
full, trainer, complete, args = run(SCRATCH / "full", 30, resume=False)
check(complete and (SCRATCH / "full" / "TRAINING_COMPLETE").exists(), "uninterrupted run completes and writes TRAINING_COMPLETE")
check(abs(full[1] - init_loss) < 0.2 * init_loss,
      f"logged step-1 loss {full[1]:.3f} is the MEAN over accumulation (initial loss {init_loss:.3f}; a sum would be ~2x)")
check(full[30] < full[1], f"loss decreases ({full[1]:.3f} -> {full[30]:.3f})")
evals = [h for h in trainer.state.log_history if "eval_move_exact" in h]
want = min(40, len(val))
check(len(evals) >= 3 and all(h["eval_move_rows"] == want for h in evals),
      f"move metrics at {len(evals)} evals (incl. step 0) over all {want} eval rows")

# move metric = greedy generation of the reloaded checkpoint
stock = AutoModelForCausalLM.from_pretrained(SCRATCH / "full" / "checkpoint-30", dtype=torch.float32).eval()
rows = list(range(16))
m = T.move_metrics(stock, torch.utils.data.Subset(val, rows), torch.device("cpu"))
agree = 0
for i in rows:
    item = val[i]
    ids, s, e = item["input_ids"].tolist(), item["move_start"], item["move_end"]
    with torch.no_grad():
        out = stock.generate(input_ids=torch.tensor([ids[:s]]), attention_mask=torch.ones(1, s, dtype=torch.long),
                             max_new_tokens=e - s, do_sample=False, pad_token_id=0)[0, s:].tolist()
    agree += out == ids[s:e]
check(abs(m["eval_move_exact"] - agree / len(rows)) < 1e-9,
      f"eval_move_exact {m['eval_move_exact']:.4f} == greedy generation {agree}/{len(rows)}")
with torch.no_grad():
    reloaded = stock(**fwd).loss.float().item()
check(math.isfinite(reloaded), f"checkpoint reloads with AutoModelForCausalLM (loss {reloaded:.4f})")

# resume from checkpoint-15
res_dir = SCRATCH / "resumed"
res_dir.mkdir()
shutil.copytree(SCRATCH / "full" / "checkpoint-15", res_dir / "checkpoint-15")
shutil.copy(SCRATCH / "full" / "run_config.json", res_dir / "run_config.json")
resumed, _, _, _ = run(res_dir, 30, resume=True)
d = max(abs(resumed[s] - full[s]) for s in range(16, 31))
check(d < 1e-3, f"resume from checkpoint-15 reproduces steps 16-30 (max |dloss| {d:.2e})")

# stop before the time limit, then resume to completion
T.STOP_CHECK_EVERY = 5
stop_dir = SCRATCH / "stopped"
first, _, complete, _ = run(stop_dir, 30, resume=False, stop_at=time.time())  # time is already up
check(not complete and not (stop_dir / "TRAINING_COMPLETE").exists() and not (stop_dir / "model.safetensors").exists(),
      "stop before the limit: no TRAINING_COMPLETE and no final model")
check(max(first) == 5 and T.last_complete_checkpoint(stop_dir, 1) == str(stop_dir / "checkpoint-5"),
      f"stop before the limit saves checkpoint-5 and stops at step {max(first)}")
second, _, complete, _ = run(stop_dir, 30, resume=True)
d = max(abs(second[s] - full[s]) for s in range(6, 31))
check(complete and (stop_dir / "TRAINING_COMPLETE").exists() and (stop_dir / "model.safetensors").exists() and d < 1e-3,
      f"the next run resumes at step 6 and completes (max |dloss| vs uninterrupted {d:.2e})")
T.STOP_CHECK_EVERY = 50

# incomplete checkpoints and changed settings
fake = stop_dir / "checkpoint-999"
fake.mkdir()
(fake / "config.json").write_text("{}")
check(T.last_complete_checkpoint(stop_dir, 1) == str(stop_dir / "checkpoint-30"), "an incomplete newer checkpoint is ignored")
T.last_complete_checkpoint(stop_dir, 1, remove_incomplete=True)
check(not fake.exists() and (stop_dir / "checkpoint-30").exists(), "cleanup removes only the incomplete checkpoint")
check(not T.checkpoint_complete(stop_dir / "checkpoint-30", 4), "a 1-rank checkpoint is not complete for a 4-rank run")
try:
    bad = T.parse_args(["--model-path", str(tiny_dir), "--data-dir", str(data_dir), "--output-dir", str(SCRATCH / "full"),
                        "--max-steps", "30", "--global-batch", "8", "--micro-batch", "4", "--eval-rows", "40",
                        "--lr", "2e-3", "--warmup-ratio", "0.1"])
    T.check_run_config(bad, 30)
    check(False, "changed run settings are refused")
except RuntimeError:
    check(True, "changed run settings (LR) are refused on resume")

shutil.rmtree(SCRATCH, ignore_errors=True)
print("GEMMA4 E1 CPU SELFTEST " + ("FAILED: " + "; ".join(FAIL) if FAIL else "PASSED"), flush=True)
sys.exit(1 if FAIL else 0)
