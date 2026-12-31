#!/usr/bin/env python3
"""CPU self-test of the chess + NL mix trainer (selftest_cpu.slurm). Exits non-zero on any failure.

A sampler (pure Python, fake lengths): for world 1/2/4 and micro-batches 256/128/64, the composite stream holds every
  chess index exactly once, consecutive unused NL indices, and optimizer step s trains on exactly e1's step-s chess
  batch (the e1 sampler's stream positions 256 s ... 256 s + 255) with nl_per_step NL windows; a tail group is complete.
B loss (tiny random Gemma 3): mixed loss = stock chess loss + stock NL loss, and its gradient = the sum of the two
  stock gradients; a <bos> target is never trained; the move tokens are the only chess targets.
C end to end (real data, the real 270M model, --device cpu): main() with global batch 32, 4 optimizer steps, eval at
  steps 0/2/4 (chess eval_loss, move metrics, NL perplexity), checkpoints every 2 steps; a resume from step 2
  reproduces the losses of steps 3-4; run_config.json refuses changed settings.
"""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import train as MIX  # noqa: E402

FAIL = []


def check(ok, message):
    print(("ok   " if ok else "FAIL ") + message, flush=True)
    if not ok:
        FAIL.append(message)


class FakeChess:
    def __init__(self, n, seed=0):
        self.lengths = np.random.default_rng(seed).integers(30, 90, n).astype(np.uint8)

    def __len__(self):
        return len(self.lengths)


def part_a():
    n = 20_000 + 37  # partial last step and partial last group
    data = FakeChess(n)
    e1 = list(MIX.G3.LengthGroupedChunkSampler(data, block=256, seed=42, chunk_size=3000))
    for world, micro in ((1, 256), (1, 128), (2, 128), (4, 64), (2, 64)):
        accumulation = 256 // (micro * world)
        k = 28 // (world * accumulation)
        sampler = MIX.CompositeSampler(MIX.G3.LengthGroupedChunkSampler(data, block=256, seed=42, chunk_size=3000), n, micro, k)
        stream = list(sampler)
        chess = [i for i in stream if i < n]
        nl = [i - n for i in stream if i >= n]
        ok = len(stream) == len(sampler) and sorted(chess) == list(range(n)) and nl == list(range(len(nl)))
        batch = micro + k
        batches = [stream[i:i + batch] for i in range(0, len(stream), batch)]
        ranks = [batches[r::world] for r in range(world)]  # Accelerate's round-robin batch sharding
        steps = math.ceil(len(batches) / (world * accumulation))
        good_steps = 0
        for s in range(steps - 1):  # the last step may be partial
            rows, nl_count = [], 0
            for r in range(world):
                for b in ranks[r][s * accumulation:(s + 1) * accumulation]:
                    rows += [i for i in b if i < n]
                    nl_count += sum(i >= n for i in b)
            good_steps += sorted(rows) == sorted(e1[256 * s:256 * (s + 1)]) and nl_count == 28
        check(ok and good_steps == steps - 1,
              f"world {world}, micro {micro} (+{k} NL, accumulation {accumulation}): every chess row once, NL in order; "
              f"{good_steps}/{steps - 1} steps = e1's chess batch + 28 NL windows")


def tiny_model():
    from transformers import Gemma3TextConfig
    from transformers.models.gemma3.modeling_gemma3 import Gemma3ForCausalLM
    cfg = Gemma3TextConfig(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                           num_attention_heads=2, num_key_value_heads=1, head_dim=32, max_position_embeddings=1024,
                           final_logit_softcapping=None, sliding_window=512)
    torch.manual_seed(0)
    model = Gemma3ForCausalLM(cfg).float()
    import types
    model.forward = types.MethodType(MIX.mixed_forward, model)
    model._loss_parts = []
    return model, Gemma3ForCausalLM


def part_b():
    model, cls = tiny_model()
    g = torch.Generator().manual_seed(1)
    chess = torch.randint(3, 300, (4, 20), generator=g)
    chess_labels = chess.clone()
    chess_labels[:, :15] = -100
    mask = torch.ones_like(chess)
    nl = torch.randint(3, 300, (2, 64), generator=g)
    nl[0, 10] = 2  # a document start inside the window
    nl_labels = nl.clone()
    nl_labels[nl == 2] = -100
    ref_c = cls.forward(model, input_ids=chess, attention_mask=mask, labels=chess_labels).loss
    ref_n = cls.forward(model, input_ids=nl, labels=nl_labels).loss
    (ref_c + ref_n).backward()
    ref_grad = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    got = model(input_ids=chess, attention_mask=mask, labels=chess_labels, nl_input_ids=nl, nl_labels=nl_labels).loss
    got.backward()
    diff = max(float((p.grad - r).abs().max()) for p, r in zip(model.parameters(), ref_grad))
    check(abs(float(got) - float(ref_c + ref_n)) < 1e-5, f"mixed loss {float(got):.6f} = stock chess + stock NL {float(ref_c + ref_n):.6f}")
    check(diff < 1e-5, f"mixed gradient = sum of the stock gradients (max |diff| {diff:.1e})")
    check(set(model._loss_parts[-1]) == {"chess", "nl"}, "both loss parts recorded")
    # dataset + collate on a hand-made NL window
    w = torch.tensor([5, 6, 2, 7, 8, 1, 2, 9] + [10] * 504)
    item = MIX.MixedDataset.__getitem__(type("X", (), {"n_chess": 0, "nl_order": [0], "nl": type("N", (), {"window": lambda self, i: w})()})(), 0)
    check(item["kind"] == "nl" and (item["labels"] == -100).sum() == 2 and bool((item["labels"][w != 2] == w[w != 2]).all()),
          "NL item: every target trained except the two <bos>")
    batch = MIX.mixed_collate([{"input_ids": chess[0], "labels": chess_labels[0], "move_start": 15, "move_end": 19}, item], 0)
    check(batch["input_ids"].shape[0] == 1 and batch["nl_input_ids"].shape == (1, 512) and "move_start" in batch,
          "collate: chess rows (no kind = validation rows) and NL windows go to separate tensors")


def part_b_kl():
    """KL loss (experiment 3) on tiny models: teacher vocab 300, student vocab 310 (10 extra ids)."""
    from transformers import Gemma3TextConfig
    from transformers.models.gemma3.modeling_gemma3 import Gemma3ForCausalLM
    def cfg(v):
        return Gemma3TextConfig(vocab_size=v, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
                                num_key_value_heads=1, head_dim=32, max_position_embeddings=1024, final_logit_softcapping=None,
                                sliding_window=512)
    import types
    torch.manual_seed(0)
    teacher = Gemma3ForCausalLM(cfg(300)).float().eval()
    for p_ in teacher.parameters():
        p_.requires_grad_(False)
    torch.manual_seed(1)
    student = Gemma3ForCausalLM(cfg(310)).float()
    student.forward = types.MethodType(MIX.mixed_forward, student)
    student._loss_parts, student._nl_loss, student._kl_weight, student._teacher = [], "kl", 2.5, [teacher]
    g = torch.Generator().manual_seed(2)
    nl = torch.randint(3, 300, (2, 64), generator=g)
    nl[1, 20] = 2
    labels = nl.masked_fill(nl == 2, -100)
    # 1. chunked KL == an independent full computation
    t_lp = torch.log_softmax(Gemma3ForCausalLM.forward(teacher, input_ids=nl).logits.float(), -1)
    s_lp = torch.log_softmax(Gemma3ForCausalLM.forward(student, input_ids=nl).logits.float(), -1)[..., :300]
    keep = labels[:, 1:] != -100
    ref = (t_lp.exp() * (t_lp - s_lp)).sum(-1)[:, :-1][keep].mean()
    got = MIX.nl_kl(student, nl, labels)
    check(abs(float(got) - float(ref)) < 1e-5 and int(keep.sum()) == 2 * 63 - 1,
          f"chunked KL {float(got):.6f} = independent KL {float(ref):.6f} over {int(keep.sum())} positions (a <bos> target excluded)")
    old = MIX.KL_CHUNK
    MIX.KL_CHUNK = 7
    got7 = MIX.nl_kl(student, nl, labels)
    MIX.KL_CHUNK = old
    check(abs(float(got7) - float(got)) < 1e-5, "KL does not depend on the chunk size")
    # 2. the mixed loss weighs it by lambda; gradients reach the student only
    student.zero_grad()
    loss = student(nl_input_ids=nl, nl_labels=labels).loss
    loss.backward()
    check(abs(float(loss) - 2.5 * float(ref)) < 1e-4, "mixed loss = lambda x KL")
    check(all(p_.grad is None for p_ in teacher.parameters()) and any(p_.grad is not None for p_ in student.parameters())
          and not any(p_ is q for p_ in student.parameters() for q in teacher.parameters()),
          "gradient reaches the student only; the teacher is not a student parameter")
    # 3. analytic case: student = teacher on the shared ids, extra ids get logit c -> KL = log(1 + 10 e^c / Z)
    torch.manual_seed(0)
    twin = Gemma3ForCausalLM(cfg(310)).float()
    sd = {k: v.clone() for k, v in teacher.state_dict().items()}
    emb = torch.cat([sd["model.embed_tokens.weight"], torch.zeros(10, 64)])
    sd["model.embed_tokens.weight"] = emb
    sd["lm_head.weight"] = emb
    twin.load_state_dict(sd, strict=False)
    twin.tie_weights()
    twin.forward = types.MethodType(MIX.mixed_forward, twin)
    twin._loss_parts, twin._nl_loss, twin._kl_weight, twin._teacher = [], "kl", 1.0, [teacher]
    with torch.no_grad():
        kl = MIX.nl_kl(twin, nl, labels)
        logits = Gemma3ForCausalLM.forward(teacher, input_ids=nl).logits.float()[:, :-1][keep]
        expected = torch.log1p(10 * torch.exp(-torch.logsumexp(logits, -1))).mean()  # extra rows are 0 -> logit 0
    check(abs(float(kl) - float(expected)) < 1e-5,
          f"analytic case: student = teacher + 10 zero rows gives KL {float(kl):.6f} = log(1 + 10/Z) {float(expected):.6f}")


def run(args, env):
    return subprocess.run([sys.executable, "-u", str(HERE / "train.py"), *args], env=env, capture_output=True, text=True)


def part_c(extra=(), tag="ce"):
    out = ROOT / "tmp" / f"mix_selftest_{tag}_{os.environ.get('SLURM_JOB_ID', 'local')}"
    shutil.rmtree(out, ignore_errors=True)
    # global 32 / micro 16 / 2 NL per step: 1 NL window per 16 chess rows, so the epoch's NL need (32.6 M windows)
    # fits the store like the real run's (57.1 M); global 8 with 2 NL would need 130.6 M and is refused (as it should)
    base = ["--device", "cpu", "--output-dir", str(out), "--global-batch", "32", "--micro-batch", "16", "--nl-per-step", "2",
            "--max-steps", "4", "--eval-steps", "2", "--save-steps", "2", "--save-total-limit", "5", "--logging-steps", "1",
            "--eval-rows", "16", "--nl-eval-windows", "4", "--workers", "0", "--report-to", "none", *extra]
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8")}
    first = run(base, env)
    print(first.stdout[-3000:], first.stderr[-3000:], flush=True)
    check(first.returncode == 0 and (out / "TRAINING_COMPLETE").exists(), "end-to-end CPU run completes 4 steps and marks the run complete")
    if first.returncode != 0:
        return
    state = json.loads((out / "checkpoint-4" / "trainer_state.json").read_text())
    losses = {h["step"]: h["loss"] for h in state["log_history"] if "loss" in h}
    evals = [h for h in state["log_history"] if "eval_nl_ppl" in h]
    check(len(evals) == 3 and all(math.isfinite(h["eval_nl_ppl"]) and h["eval_move_rows"] == 16 for h in evals),
          f"evaluation at steps 0/2/4 with move metrics and NL perplexity ({[round(h['eval_nl_ppl'], 2) for h in evals]})")
    first_chess = [h for h in state["log_history"] if "chess_loss" in h]
    nl_key = "nl_kl_loss" if tag == "kl" else "nl_loss"
    check(any(nl_key in h for h in state["log_history"]) and any("chess_loss" in h for h in state["log_history"]),
          f"training logs both loss parts (chess_loss, {nl_key})")
    if tag == "kl":
        kls = [h["eval_nl_kl"] for h in state["log_history"] if "eval_nl_kl" in h]
        check(len(kls) == 3 and all(math.isfinite(k) and k >= 0 for k in kls),
              f"held-out KL to the base model evaluated at steps 0/2/4 ({[round(k, 4) for k in kls]})")
    shutil.rmtree(out / "checkpoint-4")
    (out / "TRAINING_COMPLETE").unlink()
    second = run(base, env)
    check(second.returncode == 0, "resume from checkpoint-2 runs")
    if second.returncode == 0:
        state2 = json.loads((out / "checkpoint-4" / "trainer_state.json").read_text())
        again = {h["step"]: h["loss"] for h in state2["log_history"] if "loss" in h}
        check(all(abs(losses[s] - again[s]) < 1e-4 for s in (3, 4)),
              f"resume reproduces steps 3-4: {[losses[s] for s in (3, 4)]} vs {[again[s] for s in (3, 4)]}")
    (out / "TRAINING_COMPLETE").unlink(missing_ok=True)
    changed = run(base + ["--lr", "1e-4"], env)
    check(changed.returncode != 0 and "run settings differ" in (changed.stdout + changed.stderr),
          "a resume with a changed learning rate is refused (run_config.json)")
    del first_chess


def main():
    print("=== A. sampler", flush=True)
    part_a()
    print("=== B. loss", flush=True)
    part_b()
    part_b_kl()
    if "--no-e2e" not in sys.argv:
        print("=== C. end to end on real data", flush=True)
        part_c()
        print("=== C2. end to end with --nl-loss kl", flush=True)
        part_c(("--nl-loss", "kl", "--kl-weight", "1.0"), tag="kl")
    print("MIX CPU SELFTEST " + ("FAILED: " + "; ".join(FAIL) if FAIL else "PASSED"), flush=True)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
