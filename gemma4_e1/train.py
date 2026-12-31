#!/usr/bin/env python3
"""Gemma 4 E2B trained like the 270M e1 model: FEN -> best move, one epoch, fp32 master weights.

Recipe = e1 (gemma3_270m/train.py): the same 522,356,394 audited positions in the same text, loss on
'<best_move>\\n{uci}<eos>', global batch 256, AdamW LR 5e-5 cosine to 0 with 2% warmup, weight decay
0.01, clip 1.0, fp32 master weights under bf16 autocast, eval of eval_loss / eval_move_nll /
eval_move_exact on the same 10,000 validation rows (comparable with e1).

Gemma 4 specifics:
4 GPUs (DDP, one deterministic sample order sharded once by Accelerate), vision/audio towers removed,
the 2.35B-parameter per-layer embedding table frozen and stored in bf16 (bit-exact for the pretrained
rows, asserted), cross-entropy only at loss positions in recomputed chunks, unused parameters frozen
by a dry forward/backward so DDP needs no unused-parameter search.

Safety (every job): fresh audit of the store; <bos>/<eos>; tied embeddings and unchanged layer
scalars after resizing; selective loss = stock loss; all trainable parameters fp32; the Trainer
averages (not sums) the loss over accumulation steps; every rank sees exactly its share of the epoch;
the run configuration equals the one the run started with (run_config.json); resume only from a
complete checkpoint (incomplete ones are ignored and removed); before the Slurm time limit (STOP_AT,
epoch seconds, set by train.slurm) all ranks agree to save and exit at the same step; the final model
and TRAINING_COMPLETE are written only when the last step of the epoch has been trained.
"""
import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import time
import types
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Sampler, Subset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                          TrainingArguments, set_seed)
from transformers.modeling_outputs import CausalLMOutputWithPast

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "gemma4_e1"
EXPERIMENT = "e1_fen_move"
FORMAT_VERSION = "gemma4-e2b-e1-v1"
MULTIMODAL_MODULES = ("vision_tower", "audio_tower")
RANK = int(os.environ.get("RANK", 0))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))
CE_CHUNK = 1024
STOP_MARGIN_S = 1800        # save and exit this long before STOP_AT
STOP_CHECK_EVERY = int(os.environ.get("G4E1_STOP_CHECK_EVERY", 50))  # steps between the ranks' stop agreement (smoke test: 10)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# e1's dataset (with move spans) and collate, by path
_DS = _load("g3s_chess_dataset", ROOT / "gemma3_270m" / "chess_dataset.py")
ChessDataset, collate = _DS.ChessDataset, _DS.collate


def log(message):
    if RANK == 0:
        print(message, flush=True)


# ----------------------------------------------------------------------------- data
class LengthGroupedChunkSampler(Sampler):
    """Deterministic full-coverage order shared by all ranks."""

    def __init__(self, dataset, block, group_blocks=64, chunk_size=1_000_000, seed=0):
        self.lengths, self.size = dataset.lengths, len(dataset)
        self.block, self.window = block, block * group_blocks
        self.chunk_size, self.seed, self.epoch = chunk_size, seed, 0

    def __len__(self):
        return self.size

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        yielded = 0
        for chunk in torch.randperm(math.ceil(self.size / self.chunk_size), generator=generator).tolist():
            start = chunk * self.chunk_size
            order = (torch.randperm(min(self.chunk_size, self.size - start), generator=generator) + start).numpy()
            for w in range(0, len(order), self.window):
                window = order[w:w + self.window]
                window = window[np.argsort(self.lengths[window], kind="stable")]
                blocks = [window[i:i + self.block] for i in range(0, len(window), self.block)]
                for b in torch.randperm(len(blocks), generator=generator).tolist():
                    yielded += len(blocks[b])
                    yield from blocks[b].tolist()
        assert yielded == self.size


def require_fresh_audit(data_dir):
    import hashlib
    audit = json.loads((data_dir / "LEAKAGE_AUDIT_OK.json").read_text())
    if audit.get("status") != "PASS" or audit.get("format_version") != FORMAT_VERSION:
        raise RuntimeError("leakage audit is absent, failed, or belongs to another format")
    for split in ("train", "validation"):
        index = data_dir / f"{split}_tokens" / "index.json"
        if hashlib.sha256(index.read_bytes()).hexdigest() != audit["index_sha256"][split]:
            raise RuntimeError(f"{index} changed after the audit")
    for relative, expected in audit["artifact_stats"].items():
        stat = (ROOT / relative).stat()
        if [stat.st_size, stat.st_mtime_ns] != expected:
            raise RuntimeError(f"audited artifact changed: {relative}")
    return audit


def load_data(args):
    store = Path(args.data_dir) / EXPERIMENT
    audit = require_fresh_audit(store)
    tokenizer = AutoTokenizer.from_pretrained(Path(args.data_dir) / "tokenizer", local_files_only=True)
    if (tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.bos_token_id) != (0, 1, 2):
        raise RuntimeError("unexpected special-token ids")
    train_data = ChessDataset(store / "train_tokens")
    validation_all = ChessDataset(store / "validation_tokens")
    if len(train_data) != audit["train_rows"] or len(validation_all) != audit["validation_rows"]:
        raise RuntimeError("dataset row counts do not match the audit")
    first = train_data[0]["input_ids"]
    if int(first[0]) != tokenizer.bos_token_id or int(first[-1]) != tokenizer.eos_token_id:
        raise RuntimeError("examples must start with <bos> and end with <eos>")
    rows = np.linspace(0, len(validation_all) - 1, min(args.eval_rows, len(validation_all))).astype(int)
    log(f"{EXPERIMENT} (Gemma 4): {len(train_data):,} train / {len(validation_all):,} validation rows (audited)")
    return tokenizer, train_data, validation_all, Subset(validation_all, rows.tolist())


# ----------------------------------------------------------------------------- model
def selective_forward(self, input_ids=None, attention_mask=None, labels=None, **_):
    if labels is None:
        raise ValueError("this training forward requires labels")
    hidden = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    targets = labels[:, 1:]
    keep = targets != -100
    hidden, targets = hidden[:, :-1][keep], targets[keep]
    cap = self.config.get_text_config().final_logit_softcapping

    def chunk_loss(h, t):
        logits = self.lm_head(h).float()
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        return F.cross_entropy(logits, t, reduction="sum")

    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, targets.numel(), CE_CHUNK):
        h, t = hidden[start:start + CE_CHUNK], targets[start:start + CE_CHUNK]
        total = total + (checkpoint(chunk_loss, h, t, use_reentrant=False) if torch.is_grad_enabled()
                         else chunk_loss(h, t))
    return CausalLMOutputWithPast(loss=total / targets.numel())


def prepare_model(model, tokenizer, fresh, freeze_ple=True):
    for name in MULTIMODAL_MODULES:
        if hasattr(model.model, name):
            delattr(model.model, name)
    language = model.model.language_model
    scalars_before = [float(layer.layer_scalar) for layer in language.layers]
    pretrained_rows = language.embed_tokens_per_layer.weight.shape[0]
    model.resize_token_embeddings(len(tokenizer), mean_resizing=fresh)
    if [float(layer.layer_scalar) for layer in language.layers] != scalars_before:
        raise RuntimeError("resizing changed the pretrained layer_scalar buffers")
    if model.get_input_embeddings().weight.data_ptr() != model.lm_head.weight.data_ptr():
        raise RuntimeError("input embedding and lm_head are not tied")
    if model.get_input_embeddings().weight.shape[0] != len(tokenizer) or model.lm_head.weight.shape[0] != len(tokenizer):
        raise RuntimeError("vocabulary size is inconsistent across embedding, head and tokenizer")
    model.config.use_cache = False
    if freeze_ple:
        ple = language.embed_tokens_per_layer
        ple.weight.requires_grad_(False)
        if fresh:
            for start in range(0, pretrained_rows, 16384):
                rows = ple.weight.data[start:min(start + 16384, pretrained_rows)]
                if not torch.equal(rows.to(torch.bfloat16).float(), rows):
                    raise RuntimeError("per-layer embedding table is not bf16-exact; keep it in fp32")
        ple.weight.data = ple.weight.data.to(torch.bfloat16)
        ple.register_forward_hook(lambda module, inputs, output: output.float())
    model.forward = types.MethodType(selective_forward, model)
    # The selective forward returns a per-micro-batch mean; without this the Trainer infers from the
    # **kwargs signature that the model normalizes by num_items_in_batch and would SUM over accumulation.
    model.accepts_loss_kwargs = False
    return model


def load_model(model_path, tokenizer, fresh, freeze_ple=True):
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32, attn_implementation="sdpa",
                                                 local_files_only=True)
    return prepare_model(model, tokenizer, fresh, freeze_ple)


def dry_run(model, batch, device):
    batch = {key: batch[key][:8].to(device) for key in ("input_ids", "attention_mask", "labels")}
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        with torch.no_grad():
            reference = type(model).forward(model, **batch).loss.float()
        loss = model(**batch).loss
    loss.backward()
    if not math.isfinite(float(loss)) or abs(float(loss) - float(reference)) > 0.02 * max(1.0, float(reference)):
        raise RuntimeError(f"selective loss {float(loss):.4f} != stock loss {float(reference):.4f}")
    unused = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    for name, p in model.named_parameters():
        if name in unused:
            p.requires_grad_(False)
        p.grad = None
    return float(loss), float(reference), unused


@torch.no_grad()
def move_metrics(model, dataset, device, batch_size=64):
    """e1's teacher-forced best-move NLL and exact match. Each rank scores rows rank::WORLD exactly once
    and the sums are all-reduced, so every rank returns the same numbers over the whole eval set."""
    was_training = model.training
    model.eval()
    cap = model.config.get_text_config().final_logit_softcapping
    sums = torch.zeros(3, dtype=torch.float64, device=device)  # nll, exact, count
    mine = list(range(RANK, len(dataset), WORLD))
    for s in range(0, len(mine), batch_size):
        batch = collate([dataset[i] for i in mine[s:s + batch_size]], pad_token_id=0)
        ids = batch["input_ids"]
        rows, cols, targets, owner = [], [], [], []
        for i, (start, end) in enumerate(zip(batch["move_start"].tolist(), batch["move_end"].tolist())):
            for p in range(start, end):
                rows.append(i); cols.append(p - 1); targets.append(int(ids[i, p])); owner.append(i)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            hidden = model.model(input_ids=ids.to(device), attention_mask=batch["attention_mask"].to(device),
                                 use_cache=False).last_hidden_state
            logits = model.lm_head(hidden[torch.tensor(rows, device=device), torch.tensor(cols, device=device)]).float()
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        targets = torch.tensor(targets, device=device)
        owner = torch.tensor(owner, device=device)
        token_lp = torch.log_softmax(logits, -1).gather(1, targets[:, None])[:, 0]
        wrong = (logits.argmax(-1) != targets).double()
        n = len(batch["move_start"])
        sums[0] += torch.zeros(n, device=device, dtype=torch.float64).index_add(0, owner, -token_lp.double()).sum()
        sums[1] += (torch.zeros(n, device=device, dtype=torch.float64).index_add(0, owner, wrong) == 0).sum()
        sums[2] += n
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(sums)
    model.train(was_training)
    nll, exact, count = sums.tolist()
    if int(count) != len(dataset):
        raise RuntimeError(f"move metrics counted {int(count)} rows, expected {len(dataset)}")
    return {"eval_move_nll": nll / count, "eval_move_exact": exact / count, "eval_move_rows": int(count)}


# ----------------------------------------------------------------------------- callbacks
class ThroughputCallback(TrainerCallback):
    def __init__(self, global_batch):
        self.global_batch, self.last, self.records = global_batch, None, []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        now = time.monotonic()
        extra = {}
        if self.last is not None and state.global_step > self.last[0]:
            extra["seq_per_s"] = round((state.global_step - self.last[0]) * self.global_batch / (now - self.last[1]), 1)
        self.last = (state.global_step, now)
        if torch.cuda.is_available():
            extra["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            extra["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        if state.log_history and state.log_history[-1].get("step") == state.global_step:
            state.log_history[-1].update(extra)
        self.records.append({"step": state.global_step, "loss": logs["loss"], **extra})
        if state.is_world_process_zero:
            print(json.dumps({"throughput": {"step": state.global_step, **extra}}), flush=True)


class StopBeforeLimitCallback(TrainerCallback):
    """Save and stop before the job's time limit. Every STOP_CHECK_EVERY steps all ranks take the MAX of
    their 'time is up' flags, so they stop at the same step; the Trainer then saves a checkpoint."""

    def __init__(self, stop_at):
        self.stop_at, self.stopped_at = stop_at, None

    def on_step_end(self, args, state, control, **kwargs):
        if self.stop_at is None or state.global_step % STOP_CHECK_EVERY:
            return
        flag = torch.tensor([float(time.time() > self.stop_at - STOP_MARGIN_S)],
                            device=f"cuda:{LOCAL_RANK}" if torch.cuda.is_available() else "cpu")
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if flag.item() > 0:
            control.should_save = True
            control.should_training_stop = True
            self.stopped_at = state.global_step
            log(f"Stopping before the time limit at step {state.global_step}; saving a checkpoint")


# ----------------------------------------------------------------------------- checkpoints
CHECKPOINT = re.compile(r"^checkpoint-(\d+)$")


def checkpoint_complete(path, world):
    """All files a resume needs, for a run with `world` ranks (Trainer: rng_state_<rank>.pth when world > 1)."""
    try:
        names = {p.name for p in path.iterdir()}
    except FileNotFoundError:
        return False
    weights = any(n == "model.safetensors" or re.match(r"model-\d+-of-\d+\.safetensors", n) for n in names)
    if any(re.match(r"model-\d+-of-\d+\.safetensors", n) for n in names):
        weights = weights and "model.safetensors.index.json" in names
    rng = all(f"rng_state_{r}.pth" in names for r in range(world)) if world > 1 else "rng_state.pth" in names
    return weights and rng and {"trainer_state.json", "optimizer.pt", "scheduler.pt", "config.json"} <= names


def last_complete_checkpoint(output_dir, world, remove_incomplete=False):
    """Newest complete checkpoint (or None). With remove_incomplete (single process, before torchrun),
    incomplete checkpoint directories, e.g. from a save cut off by a crash, are deleted."""
    found = sorted((int(m.group(1)), p) for p in Path(output_dir).glob("checkpoint-*")
                   if p.is_dir() and (m := CHECKPOINT.match(p.name)))
    complete = [(s, p) for s, p in found if checkpoint_complete(p, world)]
    if remove_incomplete:
        for s, p in found:
            if not checkpoint_complete(p, world):
                print(f"Removing incomplete checkpoint {p}: {sorted(x.name for x in p.iterdir())}", flush=True)
                shutil.rmtree(p)
    return str(complete[-1][1]) if complete else None


def check_run_config(args, global_steps):
    """The schedule depends on max_steps, LR, batch: refuse to resume a run started with other settings."""
    config = {key: getattr(args, key) for key in ("model_path", "data_dir", "epochs", "max_steps", "global_batch",
                                                  "lr", "warmup_ratio", "seed", "eval_rows", "freeze_ple")}
    config.update(world_size=WORLD, optimizer_steps=global_steps, format_version=FORMAT_VERSION)
    path = Path(args.output_dir) / "run_config.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != config:
            raise RuntimeError(f"run settings differ from the ones this run started with:\nnow {config}\nwas {old}")
    elif RANK == 0:
        path.write_text(json.dumps(config, indent=2) + "\n")
    return config


# ----------------------------------------------------------------------------- trainer
def build_trainer(args, model, tokenizer, train_data, validation_data, use_gpu=True, stop_at=None):
    per_step = args.micro_batch * WORLD
    if args.global_batch % per_step:
        raise ValueError(f"global batch {args.global_batch} is not a multiple of micro-batch x world ({per_step})")
    accumulation = args.global_batch // per_step
    training_args = TrainingArguments(
        output_dir=args.output_dir, num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch, per_device_eval_batch_size=args.micro_batch,
        gradient_accumulation_steps=accumulation, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio, weight_decay=0.01, max_grad_norm=1.0,
        bf16=use_gpu, tf32=use_gpu, optim="adamw_torch_fused" if use_gpu else "adamw_torch",
        torch_compile=False, use_cpu=not use_gpu,
        eval_strategy="steps", eval_steps=args.eval_steps, eval_on_start=True, prediction_loss_only=True,
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps, logging_first_step=True,
        dataloader_num_workers=args.workers, dataloader_pin_memory=use_gpu,
        dataloader_persistent_workers=args.workers > 0,
        dataloader_prefetch_factor=4 if args.workers > 0 else None,
        ddp_find_unused_parameters=False, ddp_timeout=7200, average_tokens_across_devices=False,
        remove_unused_columns=False, report_to=args.report_to, seed=args.seed,
    )

    class E1Trainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            dataset = self.train_dataset if train_dataset is None else train_dataset
            return LengthGroupedChunkSampler(dataset, block=args.micro_batch, seed=args.seed,
                                             chunk_size=args.sampler_chunk)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
            extra = move_metrics(self.model, eval_dataset if eval_dataset is not None else self.eval_dataset,
                                 self.args.device)
            self.log(extra)
            metrics.update(extra)
            return metrics

    callback = ThroughputCallback(args.global_batch)
    stopper = StopBeforeLimitCallback(stop_at)
    trainer = E1Trainer(model=model, args=training_args, train_dataset=train_data, eval_dataset=validation_data,
                        data_collator=partial(collate, pad_token_id=tokenizer.pad_token_id),
                        callbacks=[callback, stopper])
    if trainer.model_accepts_loss_kwargs:
        raise RuntimeError("Trainer would not average the loss over gradient-accumulation steps")
    batches = len(trainer.get_train_dataloader())
    expected = math.ceil(len(train_data) / per_step)
    if abs(batches - expected) > 1:
        raise RuntimeError(f"rank sees {batches:,} micro-batches per epoch, expected {expected:,}: wrong sharding")
    steps = args.max_steps if args.max_steps > 0 else math.ceil(args.epochs * batches / accumulation)
    log(f"Coverage check: {batches:,} micro-batches per rank x {WORLD} ranks = all {len(train_data):,} rows; "
        f"global batch {args.global_batch} ({args.micro_batch} x {accumulation} x {WORLD}); optimizer steps {steps:,}")
    return trainer, callback, stopper, steps


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default=str(ROOT / "models" / "gemma-4-e2b"))
    parser.add_argument("--data-dir", default=str(DATA))
    parser.add_argument("--output-dir", default=str(ROOT / "ckpt" / "gemma4-e2b-e1"))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs when > 0 (smoke tests)")
    parser.add_argument("--global-batch", type=int, default=256)
    parser.add_argument("--micro-batch", type=int, default=64, help="sequences per GPU per forward")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.02)
    parser.add_argument("--eval-steps", type=int, default=20_000)
    parser.add_argument("--save-steps", type=int, default=5_000)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--logging-steps", type=int, default=100)
    parser.add_argument("--eval-rows", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sampler-chunk", type=int, default=1_000_000)
    parser.add_argument("--freeze-ple", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--report-to", default="tensorboard")
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean-incomplete", type=int, default=0, metavar="WORLD",
                        help="single process: delete incomplete checkpoints of a WORLD-rank run, print the resume point, exit")
    return parser.parse_args(argv)


def finish(args, trainer, callback, tokenizer, steps, stopper):
    # The Trainer's own max_steps decides completion (never an estimate of it).
    complete = trainer.state.global_step >= trainer.state.max_steps and stopper.stopped_at is None
    if complete:
        trainer.save_model(args.output_dir)
        if trainer.is_world_process_zero():
            tokenizer.save_pretrained(args.output_dir)
    if args.summary_json and trainer.is_world_process_zero():
        rates = [r["seq_per_s"] for r in callback.records[2:] if "seq_per_s" in r]
        evals = [h for h in trainer.state.log_history if "eval_loss" in h]
        Path(args.summary_json).write_text(json.dumps({
            "micro_batch": args.micro_batch, "global_batch": args.global_batch, "world_size": WORLD,
            "steps": trainer.state.global_step, "median_seq_per_s": statistics.median(rates) if rates else None,
            "peak_mem_gb_rank0": max((r.get("peak_mem_gb", 0) for r in callback.records), default=None),
            "peak_reserved_gb_rank0": max((r.get("peak_reserved_gb", 0) for r in callback.records), default=None),
            "device_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
            if torch.cuda.is_available() else None,
            "first_eval_loss": evals[0]["eval_loss"] if evals else None,
            "last_eval_loss": evals[-1]["eval_loss"] if evals else None}, indent=2) + "\n")
    if complete and trainer.is_world_process_zero():
        (Path(args.output_dir) / "TRAINING_COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
        log(f"Training complete at step {trainer.state.global_step:,}")
    elif not complete:
        log(f"Stopped at step {trainer.state.global_step:,} of {steps:,}; the next job resumes from the checkpoint")
    return complete


def main():
    args = parse_args()
    if args.clean_incomplete:
        print(f"resume point: {last_complete_checkpoint(args.output_dir, args.clean_incomplete, remove_incomplete=True)}")
        return
    torch.cuda.set_device(LOCAL_RANK)
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    output = Path(args.output_dir)
    if (output / "TRAINING_COMPLETE").exists():
        log("training already complete; nothing to do")
        return
    stop_at = float(os.environ["STOP_AT"]) if os.environ.get("STOP_AT") else None
    tokenizer, train_data, validation_all, validation_data = load_data(args)
    output.mkdir(parents=True, exist_ok=True)
    last = last_complete_checkpoint(output, WORLD) if args.resume else None
    model = load_model(args.model_path, tokenizer, fresh=last is None, freeze_ple=args.freeze_ple)
    device = torch.device("cuda", LOCAL_RANK)
    model.to(device)
    probe = collate([validation_all[i] for i in range(16)], pad_token_id=tokenizer.pad_token_id)
    loss, reference, unused = dry_run(model, probe, device)
    log(f"Dry run: selective loss {loss:.4f} vs stock loss {reference:.4f}; froze {len(unused)} unused tensors {unused[:6]}")
    not_fp32 = [n for n, p in model.named_parameters() if p.requires_grad and p.dtype != torch.float32]
    if not_fp32:
        raise RuntimeError(f"trainable parameters must be fp32 master weights: {not_fp32[:5]}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    log(f"Parameters: {trainable / 1e9:.3f}B trainable (fp32), {frozen / 1e9:.3f}B frozen; vocabulary {len(tokenizer):,}")
    trainer, callback, stopper, steps = build_trainer(args, model, tokenizer, train_data, validation_data,
                                                      stop_at=stop_at)
    check_run_config(args, steps)
    if stop_at is not None:
        log(f"Will save and stop by {time.strftime('%Y-%m-%d %H:%M', time.localtime(stop_at - STOP_MARGIN_S))}")
    log(f"Resuming from {last}" if last else "Starting from the pretrained model")
    trainer.train(resume_from_checkpoint=last)
    if trainer.state.max_steps != steps:  # informational; completion uses trainer.state.max_steps
        log(f"NOTE: Trainer schedule has {trainer.state.max_steps:,} steps, the coverage check computed {steps:,}")
    finish(args, trainer, callback, tokenizer, steps, stopper)


if __name__ == "__main__":
    main()
