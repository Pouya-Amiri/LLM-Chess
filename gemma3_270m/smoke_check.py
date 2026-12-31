#!/usr/bin/env python3
"""Checks used by smoke_test.slurm (GPU). Each subcommand exits non-zero on failure.

  memory  SUMMARY_JSON FRACTION          run finished; peak reserved memory <= FRACTION of the GPU
  resume  FULL_DIR RESUMED_DIR FROM TO   resumed run reproduces the uninterrupted run's losses
  reload  EXPERIMENT CHECKPOINT          checkpoint loads like inference code would (bf16) and
                                         reproduces the logged eval loss and best-move exact match
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def fail(message):
    print(f"FAIL: {message}", flush=True)
    sys.exit(1)


def last_state(directory):
    checkpoints = sorted(Path(directory).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if not checkpoints:
        fail(f"no checkpoint in {directory}")
    return json.loads((checkpoints[-1] / "trainer_state.json").read_text())


def memory(summary_path, fraction):
    s = json.loads(Path(summary_path).read_text())
    print(json.dumps(s, indent=2))
    if not s.get("peak_reserved_gb") or not s.get("device_total_gb") or s["peak_reserved_gb"] > float(fraction) * s["device_total_gb"]:
        fail(f"peak reserved {s.get('peak_reserved_gb')} GB exceeds {float(fraction):.0%} of {s.get('device_total_gb')} GB")
    print(f"ok   micro-batch {s['micro_batch']} fits: peak reserved {s['peak_reserved_gb']} of {s['device_total_gb']} GB; "
          f"{s['median_seq_per_s']} sequences/s")


def resume(full_dir, resumed_dir, start, end):
    start, end = int(start), int(end)
    a = {h["step"]: h["loss"] for h in last_state(full_dir)["log_history"] if "loss" in h}
    b = {h["step"]: h["loss"] for h in last_state(resumed_dir)["log_history"] if "loss" in h}
    steps = [s for s in a if start < s <= end and s in b]
    if len(steps) < 3:
        fail(f"too few comparable steps after {start}: {steps}")
    diffs = [abs(a[s] - b[s]) for s in steps]
    for s in steps:
        print(f"{s:5d}  uninterrupted {a[s]:.4f}  resumed {b[s]:.4f}")
    if np.mean(diffs) > 0.02 or max(diffs) > 0.1:   # bf16 GPU kernels are not bit-deterministic
        fail(f"resumed losses differ: mean |Δ| {np.mean(diffs):.4f}, max {max(diffs):.4f}")
    print(f"ok   resume reproduces steps {start + 1}-{end}: mean |Δloss| {np.mean(diffs):.4f}")


def reload(experiment, checkpoint):
    from chess_dataset import ChessDataset, collate
    from train import DATA, move_metrics
    from transformers import AutoModelForCausalLM

    checkpoint = Path(checkpoint)
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    at_end = [h for h in state["log_history"] if h.get("step") == state["global_step"]]
    loss_logged = next((h["eval_loss"] for h in at_end if "eval_loss" in h), None)
    exact_logged = next((h["eval_move_exact"] for h in at_end if "eval_move_exact" in h), None)
    if loss_logged is None or exact_logged is None:
        fail(f"no eval_loss/eval_move_exact logged at step {state['global_step']}")
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 local_files_only=True).cuda().eval()
    validation = ChessDataset(DATA / experiment / "validation_tokens")
    rows = np.linspace(0, len(validation) - 1, min(10_000, len(validation))).astype(int)  # = train.py eval subset
    batches = [collate([validation[int(i)] for i in rows[s:s + 32]], pad_token_id=0) for s in range(0, len(rows), 32)]
    total = count = 0.0
    with torch.no_grad():
        for batch in batches:
            n = int((batch["labels"][:, 1:] != -100).sum())
            total += float(model(input_ids=batch["input_ids"].cuda(), attention_mask=batch["attention_mask"].cuda(),
                                 labels=batch["labels"].cuda()).loss) * n
            count += n
    exact = move_metrics(model, batches, torch.device("cuda"))["eval_move_exact"]
    print(f"reloaded: loss {total / count:.4f} vs logged {loss_logged:.4f}; move exact {exact:.4f} vs logged {exact_logged:.4f}")
    if abs(total / count - loss_logged) > 0.02 * max(1.0, loss_logged) or abs(exact - exact_logged) > 0.01:
        fail("reloaded checkpoint does not reproduce the logged evaluation")
    print("ok   checkpoint reloads (bf16) and reproduces the logged eval loss and best-move exact match")


if __name__ == "__main__":
    commands = {"memory": memory, "resume": resume, "reload": reload}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        fail(__doc__)
    commands[sys.argv[1]](*sys.argv[2:])
