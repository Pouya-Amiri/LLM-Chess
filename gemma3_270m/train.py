#!/usr/bin/env python3
"""Single-GPU SFT of Gemma 3 270M for one of the four experiments (see README.md).

    python gemma3_270m/train.py --experiment e1_fen_move

Shared by all four experiments (same recipe, so differences come from the format
or the vocabulary only): pretrained google/gemma-3-270m; fp32 master weights with
bf16 autocast (in pure bf16 most small updates are rounded away); one
epoch over the audited 522,356,394 training positions; global batch 256 sequences
(micro-batch x gradient accumulation, the micro-batch picked by the smoke test);
AdamW 5e-5, cosine, 2% warmup, weight decay 0.01, clip 1.0; held-out evaluation on
10,000 validation rows strided over the whole store, at step 0 and every 20,000
steps, reporting the loss and a best-move metric that is identical across
experiments (teacher-forced move NLL and exact match; exact match equals what
greedy decoding of the move would produce).

Checked at startup: fresh audit; selective loss = stock Hugging Face loss on one
batch; all trainable parameters fp32; input/output embeddings tied; one epoch
covers every training row exactly once; for experiment 4, the custom-vocabulary
model is consistent (vocabulary size everywhere, Gemma rows copied correctly).
"""
import argparse
import hashlib
import json
import math
import os
import statistics
import time
import types
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Sampler, Subset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.trainer_utils import get_last_checkpoint

from chess_dataset import ChessDataset, collate
from chess_vocab import FEN_CHARS, MOVES, SPECIALS, ChessVocab
from chess_vocab_av import ChessVocabAV

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "gemma3_270m"
FORMAT_VERSION = "gemma3-270m-v1"
EXPERIMENTS = {
    "e1_fen_move": "gemma",
    "e2_fen_k_moves": "gemma",
    "e3_fen_move_next_fen": "gemma",
    "e4_fen_move_chess_vocab": "chess",
    "e5_fen_action_value": "chess_av",  # e4's vocabulary + <action> <value> (chess_vocab_av.py)
}


def chess_vocab_for(experiment):
    return ChessVocabAV() if EXPERIMENTS[experiment] == "chess_av" else ChessVocab()
CE_CHUNK = 2048  # loss positions per cross-entropy chunk


def log(message):
    print(message, flush=True)


# ----------------------------------------------------------------------------- data
class LengthGroupedChunkSampler(Sampler):
    """Deterministic order covering every row exactly once per epoch.

    1M-row chunks in random order, each permuted; windows of block * group_blocks
    indices are sorted by length, cut into micro-batch blocks, and the blocks are
    shuffled within the window (less padding, still random across the corpus).
    """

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


# ----------------------------------------------------------------------------- model
def selective_forward(self, input_ids=None, attention_mask=None, labels=None, **_):
    """Mean cross-entropy over loss-bearing tokens, with the vocabulary projection only
    at those positions and in recomputed chunks (bound onto the HF model instance, so
    checkpoints stay ordinary Gemma 3 checkpoints)."""
    if labels is None:
        raise ValueError("this training forward requires labels")
    hidden = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    targets = labels[:, 1:]
    keep = targets != -100
    hidden, targets = hidden[:, :-1][keep], targets[keep]
    cap = self.config.final_logit_softcapping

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


def to_chess_vocab(model, gemma_tokenizer, seed=0, vocab=None):
    """Replace Gemma's 262k vocabulary by the custom chess vocabulary (experiment 4).

    Row initialisation: <pad>/<eos>/<bos>/<unk> and every FEN character take the
    pretrained Gemma row of the same token; each move token is the mean of the
    Gemma rows of its characters (how experiment 1 spells the move); markers and
    buckets are the mean row. Every new row except the copied ones gets tiny
    noise (0.3% of the per-dimension std) so permuted moves (e2e4/e4e2) differ.
    """
    vocab = vocab if vocab is not None else ChessVocab()
    if gemma_tokenizer.convert_ids_to_tokens(list(range(4))) != SPECIALS:
        raise RuntimeError("Gemma ids 0-3 are not <pad> <eos> <bos> <unk>")
    old_module = model.get_input_embeddings()
    old = old_module.weight.data.float()
    generator = torch.Generator().manual_seed(seed)
    mean, std = old.mean(0), old.std(0)

    def char_row(c):
        ids = gemma_tokenizer(c, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise RuntimeError(f"{c!r} is not a single Gemma token")
        return old[ids[0]]

    def noise():
        return torch.randn(old.shape[1], generator=generator) * std * 0.003

    chars, moves, rows = set(FEN_CHARS), set(MOVES), []
    for token in vocab.tokens:
        if token in SPECIALS:
            rows.append(old[vocab.id[token]].clone())
        elif token in chars:
            rows.append(char_row(token).clone())
        elif token in moves:
            rows.append(torch.stack([char_row(c) for c in token]).mean(0) + noise())
        else:
            rows.append(mean + noise())
    new = type(old_module)(len(vocab), old.shape[1], padding_idx=vocab.pad_id,
                           embed_scale=old_module.scalar_embed_scale)
    new.weight.data = torch.stack(rows).to(old_module.weight.dtype)
    model.set_input_embeddings(new)
    model.lm_head = nn.Linear(old.shape[1], len(vocab), bias=False)
    model.lm_head.weight = new.weight
    model.config.vocab_size = model.vocab_size = model.model.vocab_size = len(vocab)
    return model


def build_model(experiment, model_path, gemma_tokenizer, fresh):
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32, attn_implementation="sdpa",
                                                 local_files_only=True)
    if EXPERIMENTS[experiment] in ("chess", "chess_av"):
        vocab = chess_vocab_for(experiment)
        model = to_chess_vocab(model, gemma_tokenizer, vocab=vocab)
        size = len(vocab)
    else:
        model.resize_token_embeddings(len(gemma_tokenizer), mean_resizing=fresh)
        size = len(gemma_tokenizer)
        # resize_token_embeddings updates the config but not these cached attributes,
        # which the stock loss uses to reshape the logits.
        model.vocab_size = model.model.vocab_size = size
    if not (model.get_input_embeddings().weight.shape[0] == model.lm_head.weight.shape[0] == size
            == model.config.vocab_size == model.vocab_size == model.model.vocab_size):
        raise RuntimeError("vocabulary size is inconsistent across embedding, head and config")
    if model.get_input_embeddings().weight.data_ptr() != model.lm_head.weight.data_ptr():
        raise RuntimeError("input embedding and lm_head are not tied")
    model.config.use_cache = False
    model.forward = types.MethodType(selective_forward, model)
    # The selective forward returns a per-micro-batch mean and ignores num_items_in_batch;
    # without this the Trainer (which inspects the forward signature) would skip dividing
    # by the gradient-accumulation steps and sum gradients/losses over micro-batches.
    model.accepts_loss_kwargs = False
    return model


def dry_run(model, batch, device):
    """Selective loss vs stock Hugging Face loss on one batch."""
    batch = {key: batch[key][:8].to(device) for key in ("input_ids", "attention_mask", "labels")}
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        with torch.no_grad():
            reference = type(model).forward(model, **batch).loss.float()
        loss = model(**batch).loss
    loss.backward()
    if not math.isfinite(float(loss)) or abs(float(loss) - float(reference)) > 0.02 * max(1.0, float(reference)):
        raise RuntimeError(f"selective loss {float(loss):.4f} != stock loss {float(reference):.4f}")
    unused = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    for p in model.parameters():
        p.grad = None
    if unused:
        raise RuntimeError(f"parameters without gradient: {unused[:5]}")
    return float(loss), float(reference)


@torch.no_grad()
def move_metrics(model, dataloader, device):
    """Teacher-forced best-move NLL (summed over the move's tokens) and exact match
    (every move token is the argmax, i.e. greedy decoding reproduces the move)."""
    was_training = model.training
    model.eval()
    nll = exact = count = 0.0
    cap = model.config.final_logit_softcapping
    for batch in dataloader:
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
        wrong = (logits.argmax(-1) != targets).float()
        n = len(batch["move_start"])
        nll += float(torch.zeros(n, device=device).index_add(0, owner, -token_lp).sum())
        exact += float((torch.zeros(n, device=device).index_add(0, owner, wrong) == 0).sum())
        count += n
    model.train(was_training)
    return {"eval_move_nll": nll / count, "eval_move_exact": exact / count, "eval_move_rows": int(count)}


class ThroughputCallback(TrainerCallback):
    def __init__(self, global_batch):
        self.global_batch, self.last, self.records = global_batch, None, []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        now, extra = time.monotonic(), {}
        if self.last is not None and state.global_step > self.last[0]:
            extra["seq_per_s"] = round((state.global_step - self.last[0]) * self.global_batch / (now - self.last[1]), 1)
        self.last = (state.global_step, now)
        if torch.cuda.is_available():
            extra["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            extra["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        if state.log_history and state.log_history[-1].get("step") == state.global_step:
            state.log_history[-1].update(extra)
        self.records.append({"step": state.global_step, "loss": logs["loss"], **extra})
        print(json.dumps({"throughput": {"step": state.global_step, **extra}}), flush=True)


def build_trainer(args, model, pad_id, train_data, validation_data, use_gpu=True):
    if args.global_batch % args.micro_batch:
        raise ValueError("global batch must be a multiple of the micro-batch")
    accumulation = args.global_batch // args.micro_batch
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
        average_tokens_across_devices=False, remove_unused_columns=False, report_to=args.report_to, seed=args.seed,
    )

    class ExperimentTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            dataset = self.train_dataset if train_dataset is None else train_dataset
            return LengthGroupedChunkSampler(dataset, block=args.micro_batch, seed=args.seed,
                                             chunk_size=args.sampler_chunk)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
            extra = move_metrics(self.model, self.get_eval_dataloader(eval_dataset), self.args.device)
            self.log(extra)
            metrics.update(extra)
            return metrics

    callback = ThroughputCallback(args.global_batch)
    trainer = ExperimentTrainer(model=model, args=training_args, train_dataset=train_data,
                                eval_dataset=validation_data, data_collator=partial(collate, pad_token_id=pad_id),
                                callbacks=[callback])
    if trainer.model_accepts_loss_kwargs:
        raise RuntimeError("Trainer would not average the loss over gradient-accumulation steps")
    batches = len(trainer.get_train_dataloader())
    if batches != math.ceil(len(train_data) / args.micro_batch):
        raise RuntimeError(f"{batches:,} micro-batches per epoch do not cover {len(train_data):,} rows")
    log(f"Coverage check: {batches:,} micro-batches = all {len(train_data):,} rows; global batch {args.global_batch} "
        f"({args.micro_batch} x {accumulation}); optimizer steps per epoch {math.ceil(batches / accumulation):,}")
    return trainer, callback


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))
    parser.add_argument("--model-path", default=str(ROOT / "models" / "gemma-3-270m"))
    parser.add_argument("--data-root", default=str(DATA))
    parser.add_argument("--output-dir", default=None, help="default: ckpt/gemma3-270m/<experiment>")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs when > 0 (smoke tests)")
    parser.add_argument("--global-batch", type=int, default=256)
    parser.add_argument("--micro-batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.02)
    parser.add_argument("--eval-steps", type=int, default=20_000)
    parser.add_argument("--save-steps", type=int, default=10_000)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--logging-steps", type=int, default=100)
    parser.add_argument("--eval-rows", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--sampler-chunk", type=int, default=1_000_000)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--report-to", default="tensorboard")
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    args.output_dir = args.output_dir or str(ROOT / "ckpt" / "gemma3-270m" / args.experiment)
    return args


def load_data(args):
    data_dir = Path(args.data_root) / args.experiment
    audit = require_fresh_audit(data_dir)
    if audit["experiment"] != args.experiment:
        raise RuntimeError("audit belongs to another experiment")
    tokenizer = AutoTokenizer.from_pretrained(Path(args.data_root) / "tokenizer", local_files_only=True)
    train_data = ChessDataset(data_dir / "train_tokens")
    validation_all = ChessDataset(data_dir / "validation_tokens")
    if len(train_data) != audit["train_rows"] or len(validation_all) != audit["validation_rows"]:
        raise RuntimeError("dataset row counts do not match the audit")
    first = train_data[0]["input_ids"]
    if int(first[0]) != 2 or int(first[-1]) != 1:  # <bos> ... <eos> in both vocabularies
        raise RuntimeError("examples must start with <bos> and end with <eos>")
    rows = np.linspace(0, len(validation_all) - 1, min(args.eval_rows, len(validation_all))).astype(int)
    log(f"{args.experiment}: {len(train_data):,} train / {len(validation_all):,} validation rows (audited)")
    return tokenizer, train_data, validation_all, Subset(validation_all, rows.tolist())


def finish(args, trainer, callback, tokenizer):
    trainer.save_model(args.output_dir)
    if EXPERIMENTS[args.experiment] in ("chess", "chess_av"):
        chess_vocab_for(args.experiment).save(Path(args.output_dir) / "chess_vocab.json")
    else:
        tokenizer.save_pretrained(args.output_dir)
    if args.summary_json:
        rates = [r["seq_per_s"] for r in callback.records[2:] if "seq_per_s" in r]
        evals = [h for h in trainer.state.log_history if "eval_loss" in h]
        Path(args.summary_json).write_text(json.dumps({
            "experiment": args.experiment, "micro_batch": args.micro_batch, "global_batch": args.global_batch,
            "steps": trainer.state.global_step, "median_seq_per_s": statistics.median(rates) if rates else None,
            "peak_mem_gb": max((r.get("peak_mem_gb", 0) for r in callback.records), default=None),
            "peak_reserved_gb": max((r.get("peak_reserved_gb", 0) for r in callback.records), default=None),
            "device_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
            if torch.cuda.is_available() else None,
            "first_eval_loss": evals[0]["eval_loss"] if evals else None,
            "last_eval_loss": evals[-1]["eval_loss"] if evals else None,
        }, indent=2) + "\n")


def main():
    args = parse_args()
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise RuntimeError("each experiment trains on exactly one GPU")
    torch.cuda.set_device(0)
    set_seed(args.seed)
    tokenizer, train_data, validation_all, validation_data = load_data(args)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    last_checkpoint = get_last_checkpoint(args.output_dir) if args.resume else None
    model = build_model(args.experiment, args.model_path, tokenizer, fresh=last_checkpoint is None)
    device = torch.device("cuda", 0)
    model.to(device)
    probe = collate([validation_all[i] for i in range(16)], pad_token_id=0)
    loss, reference = dry_run(model, probe, device)
    log(f"Dry run: selective loss {loss:.4f} vs stock loss {reference:.4f}")
    if any(p.dtype != torch.float32 for p in model.parameters() if p.requires_grad):
        raise RuntimeError("trainable parameters must be fp32 master weights")
    log(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M (all trainable, fp32); "
        f"vocabulary {model.config.vocab_size:,}")
    trainer, callback = build_trainer(args, model, 0, train_data, validation_data)
    log(f"Resuming from {last_checkpoint}" if last_checkpoint else "Starting from the pretrained model")
    trainer.train(resume_from_checkpoint=last_checkpoint)
    finish(args, trainer, callback, tokenizer)


if __name__ == "__main__":
    main()
