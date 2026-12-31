#!/usr/bin/env python3
"""Checks used by smoke_test.slurm (GPU) of the chess + NL mix run. Each subcommand exits non-zero on failure.

  memory   SUMMARY_JSON FRACTION        run finished; rank-0 peak reserved memory <= FRACTION of the GPU
  resume   FULL_DIR RESUMED_DIR FROM TO LOG_FULL LOG_RESUMED WORLD
                                        every rank trains on the uninterrupted run's micro-batches, with its losses
  reload   CHECKPOINT                   the checkpoint loads in bf16 like inference code and reproduces the logged chess
                                        eval loss, best-move exact match and held-out NL loss; bench.py's e1 Policy loads
                                        it and plays legal moves
  stopped  DIR STEP WORLD               a stop before the limit left a complete checkpoint-STEP, nothing marked complete
  complete DIR MAX_STEPS                TRAINING_COMPLETE, final model + tokenizer, global_step = MAX_STEPS
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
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
    rate = s["median_chess_seq_per_s"]
    print(f"ok   micro-batch {s['micro_batch']} fits: peak reserved {reserved} of {total} GB; {rate} chess positions/s "
          f"(+ NL); one epoch = {522_356_394 / rate / 86400:.1f} days on {s['world_size']} GPUs")


def resume(full_dir, resumed_dir, start, end, log_full=None, log_resumed=None, world="2"):
    """Judged on our own per-rank records (MIX_BATCH_LOG): every rank must train on exactly the uninterrupted run's
    micro-batches (sha256 of the token tensors) with losses within bf16 tolerance. The Trainer's own logged loss is
    not used: in the first job after a resume it differs from the per-rank losses actually trained on (found
    2026-11-19 with a fp32 2-rank CPU test, resume_ddp_test.slurm, where every per-rank loss after the resume was
    bit-identical while the logged mean was not)."""
    start, end, world = int(start), int(end), int(world)
    if log_full is None:
        fail("resume check needs the MIX_BATCH_LOG files of both runs")
    state = last_state(full_dir)
    for r in range(world):
        full = [json.loads(l) for l in open(f"{log_full}.rank{r}")]
        res = [json.loads(l) for l in open(f"{log_resumed}.rank{r}")]
        per_step = len(full) // end
        if len(full) != per_step * end or len(res) != per_step * (end - start):
            fail(f"rank {r}: {len(full)} / {len(res)} micro-batches logged, expected {per_step * end} / {per_step * (end - start)}")
        want = full[per_step * start:]
        if [x["digest"] for x in res] != [x["digest"] for x in want]:
            fail(f"rank {r}: the resumed run trained on other micro-batches than the uninterrupted run")
        diffs = [abs(sum(a["loss"].values()) - sum(b["loss"].values())) for a, b in zip(want, res)]
        print(f"rank {r}: {len(res)} micro-batches identical; loss mean |d| {np.mean(diffs):.4f}, max {max(diffs):.4f}")
        if np.mean(diffs) > 0.02 or max(diffs) > 0.1:
            fail(f"rank {r}: resumed losses differ beyond bf16 tolerance")
    del state
    print(f"ok   resume reproduces steps {start + 1}-{end} on every rank: same micro-batches, same losses")


def reload(checkpoint):
    import train as T
    from transformers import AutoModelForCausalLM
    checkpoint = Path(checkpoint)
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    at_end = {k: v for h in state["log_history"] if h.get("step") == state["global_step"] for k, v in h.items()}
    for key in ("eval_loss", "eval_move_exact", "eval_nl_loss"):
        if key not in at_end:
            fail(f"no {key} logged at step {state['global_step']}")
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 local_files_only=True).cuda().eval()
    if model.get_input_embeddings().weight.shape[0] != 262_214:
        fail("checkpoint vocabulary is not e1's 262,214")
    validation = T.ChessDataset(T.CHESS_DATA / T.EXPERIMENT / "validation_tokens")
    rows = np.linspace(0, len(validation) - 1, 10_000).astype(int)
    total = count = 0.0
    with torch.no_grad():
        for s in range(0, len(rows), 256):
            batch = T.collate([validation[int(i)] for i in rows[s:s + 256]], pad_token_id=0)
            n = int((batch["labels"][:, 1:] != -100).sum())
            total += float(model(input_ids=batch["input_ids"].cuda(), attention_mask=batch["attention_mask"].cuda(),
                                 labels=batch["labels"].cuda()).loss) * n
            count += n
    exact = T.move_metrics(model, torch.utils.data.Subset(validation, rows.tolist()), torch.device("cuda"))["eval_move_exact"]
    audit = T.require_nl_audit()
    held = T.NLWindows([audit["heldout_file"]])
    nl = T.nl_metrics(model, [held.window(i) for i in range(2000)], torch.device("cuda"))["eval_nl_loss"]
    print(f"reloaded: chess loss {total / count:.4f} vs logged {at_end['eval_loss']:.4f}; move exact {exact:.4f} vs "
          f"{at_end['eval_move_exact']:.4f}; NL loss {nl:.4f} vs {at_end['eval_nl_loss']:.4f}")
    # the logged eval_loss is the Trainer's mean of per-batch means; recomputed here per token: small differences
    if (abs(total / count - at_end["eval_loss"]) > 0.03 * max(1.0, at_end["eval_loss"])
            or abs(exact - at_end["eval_move_exact"]) > 0.01 or abs(nl - at_end["eval_nl_loss"]) > 0.02 * max(1.0, at_end["eval_nl_loss"])):
        fail("reloaded checkpoint does not reproduce the logged evaluation")
    del model
    sys.path.insert(0, str(ROOT / "gemma3_270m"))
    import chess
    import bench as BM
    policy = BM.Policy("e1_fen_move", str(checkpoint), str(ROOT / "data/gemma3_270m/tokenizer"), "cuda")
    board, legal = chess.Board(), 0
    for _ in range(6):
        move = policy.choose_legal(board)[0]
        legal += chess.Move.from_uci(move) in board.legal_moves
        board.push_uci(move)
    if legal != 6:
        fail("bench.py's e1 Policy does not play legal moves with this checkpoint")
    print("ok   checkpoint reloads (bf16), reproduces the logged chess and NL evaluation, and bench.py's e1 mode plays it")


def stopped(directory, step, world):
    import train as T
    directory = Path(directory)
    if (directory / "TRAINING_COMPLETE").exists() or (directory / "model.safetensors").exists():
        fail("a stop before the time limit must not write TRAINING_COMPLETE or a final model")
    last = T.last_complete_checkpoint(directory, int(world))
    if last != str(directory / f"checkpoint-{step}"):
        fail(f"expected complete checkpoint-{step} for {world} ranks, found {last}")
    print(f"ok   stop before the limit saved a complete {world}-rank checkpoint-{step}; nothing marked complete")


def complete(directory, max_steps):
    directory = Path(directory)
    if not (directory / "TRAINING_COMPLETE").exists():
        fail("TRAINING_COMPLETE missing")
    if not (directory / "model.safetensors").exists() or not (directory / "tokenizer.json").exists():
        fail("final model or tokenizer missing")
    state = last_state(directory)
    if state["global_step"] != int(max_steps):
        fail(f"last checkpoint at step {state['global_step']}, expected {max_steps}")
    print(f"ok   run completed to step {max_steps}: final model, tokenizer and TRAINING_COMPLETE written")


if __name__ == "__main__":
    commands = {"memory": memory, "resume": resume, "reload": reload, "stopped": stopped, "complete": complete}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        fail(__doc__)
    commands[sys.argv[1]](*sys.argv[2:])
