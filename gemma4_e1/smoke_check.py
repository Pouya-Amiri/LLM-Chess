#!/usr/bin/env python3
"""Checks used by smoke_test.slurm (GPU). Each subcommand exits non-zero on failure.

  memory   SUMMARY_JSON FRACTION       run finished; peak reserved memory <= FRACTION of the GPU
  resume   FULL_DIR RESUMED_DIR FROM TO resumed run reproduces the uninterrupted run's losses
  reload   CHECKPOINT DATA_DIR          checkpoint loads in bf16 like inference code; reproduces the logged
                                        eval loss and best-move exact match
  stopped  DIR STEP                     a stop before the time limit left checkpoint-STEP (complete for 4 ranks),
                                        no final model and no TRAINING_COMPLETE
  complete DIR MAX_STEPS                the run finished: TRAINING_COMPLETE, final model, global_step = MAX_STEPS
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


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
    reserved, total = s.get("peak_reserved_gb_rank0"), s.get("device_total_gb")
    if not reserved or not total or reserved > float(fraction) * total:
        fail(f"peak reserved {reserved} GB exceeds {float(fraction):.0%} of {total} GB")
    print(f"ok   micro-batch {s['micro_batch']} fits: peak reserved {reserved} of {total} GB; "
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
    # bf16 GPU kernels are not bit-deterministic; a wrong data order or optimizer state is far larger
    if np.mean(diffs) > 0.02 or max(diffs) > 0.1:
        fail(f"resumed losses differ: mean |d| {np.mean(diffs):.4f}, max {max(diffs):.4f}")
    print(f"ok   resume reproduces steps {start + 1}-{end}: mean |dloss| {np.mean(diffs):.4f}")


def reload(checkpoint, data_dir):
    import train as T
    from transformers import AutoModelForCausalLM

    checkpoint, data_dir = Path(checkpoint), Path(data_dir)
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    at_end = [h for h in state["log_history"] if h.get("step") == state["global_step"]]
    loss_logged = next((h["eval_loss"] for h in at_end if "eval_loss" in h), None)
    exact_logged = next((h["eval_move_exact"] for h in at_end if "eval_move_exact" in h), None)
    if loss_logged is None or exact_logged is None:
        fail(f"no eval_loss / eval_move_exact logged at step {state['global_step']}")
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 local_files_only=True).cuda().eval()
    if model.get_input_embeddings().weight.shape[0] != 262_144 + 69:
        fail("checkpoint vocabulary is not Gemma 4 + 69")
    validation = T.ChessDataset(data_dir / T.EXPERIMENT / "validation_tokens")
    rows = np.linspace(0, len(validation) - 1, min(10_000, len(validation))).astype(int)  # = train.py eval subset
    total = count = 0.0
    with torch.no_grad():
        for s in range(0, len(rows), 64):
            batch = T.collate([validation[int(i)] for i in rows[s:s + 64]], pad_token_id=0)
            n = int((batch["labels"][:, 1:] != -100).sum())
            total += float(model(input_ids=batch["input_ids"].cuda(), attention_mask=batch["attention_mask"].cuda(),
                                 labels=batch["labels"].cuda()).loss) * n
            count += n
    exact = T.move_metrics(model, torch.utils.data.Subset(validation, rows.tolist()), torch.device("cuda"))["eval_move_exact"]
    print(f"reloaded: loss {total / count:.4f} vs logged {loss_logged:.4f}; move exact {exact:.4f} vs logged {exact_logged:.4f}")
    if abs(total / count - loss_logged) > 0.02 * max(1.0, loss_logged) or abs(exact - exact_logged) > 0.01:
        fail("reloaded checkpoint does not reproduce the logged evaluation")
    print("ok   checkpoint reloads (bf16) and reproduces the logged eval loss and best-move exact match")


def stopped(directory, step):
    import train as T
    directory = Path(directory)
    if (directory / "TRAINING_COMPLETE").exists() or (directory / "model.safetensors").exists():
        fail("a stop before the time limit must not write TRAINING_COMPLETE or a final model")
    last = T.last_complete_checkpoint(directory, 4)
    if last != str(directory / f"checkpoint-{step}"):
        fail(f"expected complete checkpoint-{step} for 4 ranks, found {last}")
    print(f"ok   stop before the limit saved a complete 4-rank checkpoint-{step}; nothing marked complete")


def complete(directory, max_steps):
    directory = Path(directory)
    if not (directory / "TRAINING_COMPLETE").exists():
        fail("TRAINING_COMPLETE missing")
    if not any(directory.glob("model*.safetensors")):
        fail("final model missing")
    state = last_state(directory)
    if state["global_step"] != int(max_steps):
        fail(f"last checkpoint at step {state['global_step']}, expected {max_steps}")
    print(f"ok   run completed to step {max_steps}: final model and TRAINING_COMPLETE written")


if __name__ == "__main__":
    commands = {"memory": memory, "resume": resume, "reload": reload, "stopped": stopped, "complete": complete}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        fail(__doc__)
    commands[sys.argv[1]](*sys.argv[2:])
