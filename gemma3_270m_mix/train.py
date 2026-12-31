#!/usr/bin/env python3
"""Gemma 3 270M trained like e1 on chess + an equal amount of natural language (FineWeb-Edu), one epoch of chess.

Chess half = e1, unchanged: the audited e1_fen_move store (522,356,394 positions), e1's text and loss span, e1's
length-grouped sampler (seed 42), global batch 256 chess positions per optimizer step, 2,040,455 steps, AdamW 5e-5
cosine with 2% warm-up, weight decay 0.01, clip 1.0, fp32 master weights under bf16 autocast, e1's evaluation
(eval_loss, best-move NLL and exact match on the same 10,000 validation rows).
NL half: every optimizer step also trains on --nl-per-step (28) FineWeb-Edu windows of 512 tokens (audited store of
tokenize_nl.py / index_nl.py): 28 x 512 x 2,040,455 = 29.25 B NL tokens against e1's 29.83 B chess tokens (49.5% NL).
Every NL window is used at most once (a seeded permutation of all windows). Loss per micro-batch:
    L = mean CE over the chess move tokens (e1's loss)  +  mean CE over the NL tokens (all next-token targets
        except a <bos> target),
so the chess gradient keeps e1's scale and both halves weigh equally. Chess and NL are separate forward passes (no
padding of chess rows to 512). Extra evaluation: NL next-token loss / perplexity on 2,000 windows of the held-out
FineWeb-Edu file (never trained on), all-reduced over ranks.

Each micro-batch is one consecutive group of --micro-batch chess indices from e1's sampler followed by
nl_per_micro = nl_per_step / (world x accumulation) NL indices; batches are whole composite groups, sharded
round-robin over the ranks by Accelerate. DDP / stop-before-limit / complete-checkpoint resume / run_config guard:
as gemma4_e1/train.py (copied, not imported, so that run's file stays unchanged).

Experiment 3 (--nl-loss kl, added 2026-12-05): the same chess half and the same NL windows, but the NL loss is
lambda x the mean per-token KL(p_base || p_model) against the frozen pretrained Gemma 3 270M (--teacher-path), i.e. the
model is held to the original model's next-token distribution on text instead of being trained on the text itself.
Extra evaluation: eval_nl_kl, the same KL on the held-out windows. CE runs (experiment 2) are unchanged.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import sys
import time
import types
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset, Sampler, Subset
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
from transformers.modeling_outputs import CausalLMOutputWithPast

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "gemma3_270m"))
from chess_dataset import ChessDataset, collate  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


G3 = _load("g3_270m_train", ROOT / "gemma3_270m" / "train.py")  # e1's sampler, audit check, model, selective loss
CHESS_DATA = ROOT / "data/gemma3_270m"
NL_DATA = ROOT / "data/fineweb_edu/windows512_dedup"  # documents deduplicated across files (tokenize_nl.py)
EXPERIMENT = "e1_fen_move"
RUN_VERSION = "gemma3-270m-e1-nl-mix-v1"
WINDOW = 512
BOS = 2
RANK = int(os.environ.get("RANK", 0))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))
STOP_MARGIN_S = 1800
STOP_CHECK_EVERY = int(os.environ.get("MIX_STOP_CHECK_EVERY", 50))


def log(message):
    if RANK == 0:
        print(message, flush=True)


# ----------------------------------------------------------------------------- NL data
def require_nl_audit():
    audit = json.loads((NL_DATA / "NL_AUDIT_OK.json").read_text())
    if audit.get("status") != "PASS":
        raise RuntimeError("NL audit missing or failed")
    for f in audit["train_files"] + [audit["heldout_file"]]:
        stat = (NL_DATA / f["bin"]).stat()
        if [stat.st_size, stat.st_mtime_ns] != f["stat"]:
            raise RuntimeError(f"NL window file changed after the audit: {f['bin']}")
    return audit


class NLWindows(Dataset):
    """All windows of the audited files, as one index space (file order)."""

    def __init__(self, files):
        self.maps = [np.memmap(NL_DATA / f["bin"], dtype=np.uint32, mode="r", shape=(f["windows"], WINDOW)) for f in files]
        self.cumulative = np.cumsum([f["windows"] for f in files])
        self.n = int(self.cumulative[-1])

    def __len__(self):
        return self.n

    def window(self, index):
        k = int(np.searchsorted(self.cumulative, index, side="right"))
        local = index - (int(self.cumulative[k - 1]) if k else 0)
        return torch.from_numpy(self.maps[k][local].astype(np.int64))


class MixedDataset(Dataset):
    """Index < n_chess: chess row (e1's store). Index >= n_chess: NL window (index - n_chess) of the permutation."""

    def __init__(self, chess, nl, nl_order):
        self.chess, self.nl, self.nl_order, self.n_chess = chess, nl, nl_order, len(chess)

    def __len__(self):
        return self.n_chess + len(self.nl_order)

    def __getitem__(self, index):
        if index < self.n_chess:
            return {"kind": "chess", **self.chess[index]}
        ids = self.nl.window(int(self.nl_order[index - self.n_chess]))
        labels = ids.clone()
        labels[ids == BOS] = -100  # never predict a <bos> (document starts inside a packed window)
        return {"kind": "nl", "input_ids": ids, "labels": labels}


def mixed_collate(batch, pad_token_id):
    chess = [b for b in batch if b.get("kind", "chess") == "chess"]  # validation rows come straight from ChessDataset
    nl = [b for b in batch if b.get("kind") == "nl"]
    out = {}
    if chess:
        c = collate([{k: v for k, v in b.items() if k != "kind"} for b in chess], pad_token_id=pad_token_id)
        out.update(input_ids=c["input_ids"], attention_mask=c["attention_mask"], labels=c["labels"],
                   move_start=c["move_start"], move_end=c["move_end"])
    if nl:
        out["nl_input_ids"] = torch.stack([b["input_ids"] for b in nl])
        out["nl_labels"] = torch.stack([b["labels"] for b in nl])
    return out


class CompositeSampler(Sampler):
    """e1's chess index stream in consecutive groups of `micro` (exactly the DataLoader's chess batches in e1), each
    followed by `nl_per_micro` NL indices (n_chess + position in the NL permutation, used in order)."""

    def __init__(self, chess_sampler, n_chess, micro, nl_per_micro):
        self.chess_sampler, self.n_chess, self.micro, self.k = chess_sampler, n_chess, micro, nl_per_micro
        self.groups = math.ceil(n_chess / micro)

    def __len__(self):
        return self.n_chess + self.groups * self.k

    def set_epoch(self, epoch):
        self.chess_sampler.set_epoch(epoch)

    def __iter__(self):
        group, g = [], 0
        for i in self.chess_sampler:
            group.append(i)
            if len(group) == self.micro:
                yield from group
                yield from range(self.n_chess + g * self.k, self.n_chess + (g + 1) * self.k)
                group, g = [], g + 1
        if group:
            yield from group
            yield from range(self.n_chess + g * self.k, self.n_chess + (g + 1) * self.k)
            g += 1
        assert g == self.groups


def nl_permutation(n_windows, needed, seed):
    if needed > n_windows:
        raise RuntimeError(f"the run needs {needed:,} NL windows, the audited store has {n_windows:,}")
    order = np.random.Generator(np.random.PCG64(seed)).permutation(n_windows)[:needed].astype(np.int64)
    return order


# ----------------------------------------------------------------------------- model
KL_CHUNK = 1024  # NL positions per KL chunk (two 262k-wide fp32 logit blocks at a time)


def nl_kl(self, nl_input_ids, nl_labels):
    """Mean over the NL targets of KL(p_base || p_model) at each next-token position (experiment 3, --nl-loss kl).
    p_base: the frozen pretrained model (self._teacher[0], 262,144 logits); p_model: this model's softmax over its
    full vocabulary (262,214), restricted to the 262,144 shared ids, so mass on the 70 added ids (one image token,
    the 69 chess tokens) counts as mass missing from text. Positions: the same as the CE targets (every next token
    except a <bos>). Chunked and recomputed in backward like the chess loss; no gradient reaches the frozen model."""
    teacher = self._teacher[0]
    vocab = teacher.config.vocab_size
    if int(nl_input_ids.max()) >= vocab:
        raise RuntimeError(f"NL token id {int(nl_input_ids.max())} is outside the base model's vocabulary ({vocab})")
    mask = torch.ones_like(nl_input_ids)
    with torch.no_grad():
        t_hidden = teacher.model(input_ids=nl_input_ids, attention_mask=mask, use_cache=False).last_hidden_state
    s_hidden = self.model(input_ids=nl_input_ids, attention_mask=mask, use_cache=False).last_hidden_state
    keep = nl_labels[:, 1:] != -100
    s_hidden, t_hidden = s_hidden[:, :-1][keep], t_hidden[:, :-1][keep]
    cap_s, cap_t = self.config.final_logit_softcapping, teacher.config.final_logit_softcapping

    def chunk_kl(hs, ht):
        s_logits = self.lm_head(hs).float()
        with torch.no_grad():
            t_logits = teacher.lm_head(ht).float()
        if cap_s is not None:
            s_logits = torch.tanh(s_logits / cap_s) * cap_s
        if cap_t is not None:
            t_logits = torch.tanh(t_logits / cap_t) * cap_t
        t_logp = torch.log_softmax(t_logits, -1)
        s_logp = torch.log_softmax(s_logits, -1)[:, :vocab]
        return (t_logp.exp() * (t_logp - s_logp)).sum()

    total = s_hidden.new_zeros((), dtype=torch.float32)
    n = s_hidden.shape[0]
    for start in range(0, n, KL_CHUNK):
        hs, ht = s_hidden[start:start + KL_CHUNK], t_hidden[start:start + KL_CHUNK]
        total = total + (checkpoint(chunk_kl, hs, ht, use_reentrant=False) if torch.is_grad_enabled() else chunk_kl(hs, ht))
    return total / n


def mixed_forward(self, input_ids=None, attention_mask=None, labels=None, nl_input_ids=None, nl_labels=None, **_):
    """e1's selective chess loss + the NL next-token loss, each a mean over its own targets (see module docstring)."""
    parts = {}
    if input_ids is not None:
        parts["chess"] = G3.selective_forward(self, input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
    weights = {"chess": 1.0}
    if nl_input_ids is not None and getattr(self, "_nl_loss", "ce") == "kl":
        parts["nl_kl"] = nl_kl(self, nl_input_ids, nl_labels)
        weights["nl_kl"] = self._kl_weight
    elif nl_input_ids is not None:
        parts["nl"] = G3.selective_forward(self, input_ids=nl_input_ids, attention_mask=torch.ones_like(nl_input_ids),
                                           labels=nl_labels).loss
        weights["nl"] = 1.0
    if not parts:
        raise ValueError("empty micro-batch")
    if self.training and os.environ.get("MIX_BATCH_LOG"):  # tests: a digest of every training micro-batch, per rank
        digest = hashlib.sha256()
        for t in (input_ids, nl_input_ids):
            if t is not None:
                digest.update(t.detach().cpu().numpy().tobytes())
        with open(f"{os.environ['MIX_BATCH_LOG']}.rank{RANK}", "a") as handle:
            handle.write(json.dumps({"rank": RANK, "digest": digest.hexdigest()[:16],
                                     "loss": {k: float(v.detach()) for k, v in parts.items()},
                                     "chess": 0 if input_ids is None else int(input_ids.shape[0]),
                                     "nl": 0 if nl_input_ids is None else int(nl_input_ids.shape[0])}) + "\n")
    self._loss_parts.append({k: float(v.detach()) for k, v in parts.items()})
    return CausalLMOutputWithPast(loss=sum(weights[k] * v for k, v in parts.items()))


def load_model(model_path, tokenizer, fresh, nl_loss="ce", kl_weight=1.0, teacher_path=None):
    model = G3.build_model(EXPERIMENT, model_path, tokenizer, fresh=fresh)  # e1's model, checks and loss settings
    model.forward = types.MethodType(mixed_forward, model)
    model._loss_parts = []
    model._nl_loss, model._kl_weight = nl_loss, kl_weight
    model._teacher = []  # a plain list: the frozen model is not a submodule (not trained, not in DDP, not saved)
    if nl_loss == "kl":
        from transformers import AutoModelForCausalLM
        teacher = AutoModelForCausalLM.from_pretrained(teacher_path, dtype=torch.float32, attn_implementation="sdpa",
                                                       local_files_only=True).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        model._teacher.append(teacher)
        if any(p is q for p in model.parameters() for q in teacher.parameters()):
            raise RuntimeError("the frozen reference model shares parameters with the trained model")
    model.accepts_loss_kwargs = False
    return model


def state_digest(model):
    """sha256 over every tensor of the state dict (sorted names, fp32 bytes): the starting-model fingerprint."""
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def dry_run(model, chess_batch, nl_batch, device):
    """Each half of the mixed loss equals the stock Hugging Face loss on the same inputs."""
    from transformers.models.gemma3.modeling_gemma3 import Gemma3ForCausalLM
    c = {k: chess_batch[k][:8].to(device) for k in ("input_ids", "attention_mask", "labels")}
    n = {"input_ids": nl_batch["nl_input_ids"][:2].to(device), "labels": nl_batch["nl_labels"][:2].to(device)}
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"), torch.no_grad():
        ref_c = Gemma3ForCausalLM.forward(model, **c).loss.float()
        ref_n = Gemma3ForCausalLM.forward(model, input_ids=n["input_ids"], labels=n["labels"]).loss.float()
        got_c = model(**c).loss.float()
        got_n = model(nl_input_ids=n["input_ids"], nl_labels=n["labels"]).loss.float()
        got_both = model(**c, nl_input_ids=n["input_ids"], nl_labels=n["labels"]).loss.float()
        if model._nl_loss == "kl":  # independent: full stock forwards of both models, softmax over the whole sequence
            teacher = model._teacher[0]
            vocab = teacher.config.vocab_size
            t_lp = torch.log_softmax(Gemma3ForCausalLM.forward(teacher, input_ids=n["input_ids"]).logits.float(), -1)
            s_lp = torch.log_softmax(Gemma3ForCausalLM.forward(model, input_ids=n["input_ids"]).logits.float(), -1)[..., :vocab]
            keep = (n["labels"][:, 1:] != -100)
            per_pos = (t_lp.exp() * (t_lp - s_lp)).sum(-1)[:, :-1][keep]
            ref_n = model._kl_weight * per_pos.mean()
    model._loss_parts.clear()
    for name, got, ref in (("chess", got_c, ref_c), ("NL", got_n, ref_n)):
        if not math.isfinite(float(got)) or abs(float(got) - float(ref)) > 0.02 * max(1.0, float(ref)):
            raise RuntimeError(f"selective {name} loss {float(got):.4f} != stock loss {float(ref):.4f}")
    if abs(float(got_both) - float(got_c) - float(got_n)) > 1e-3:
        raise RuntimeError("mixed loss is not chess loss + NL loss")
    return float(got_c), float(ref_c), float(got_n), float(ref_n)


# ----------------------------------------------------------------------------- metrics
@torch.no_grad()
def move_metrics(model, dataset, device, batch_size=256):
    """e1's teacher-forced best-move NLL and exact match; rows rank::WORLD, all-reduced."""
    was = model.training
    model.eval()
    cap = model.config.final_logit_softcapping
    sums = torch.zeros(3, dtype=torch.float64, device=device)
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
    model.train(was)
    nll, exact, count = sums.tolist()
    if int(count) != len(dataset):
        raise RuntimeError(f"move metrics counted {int(count)} rows, expected {len(dataset)}")
    return {"eval_move_nll": nll / count, "eval_move_exact": exact / count, "eval_move_rows": int(count)}


@torch.no_grad()
def nl_kl_metric(model, windows, device, batch_size=8):
    """Held-out mean KL(p_base || p_model) per token (only when a frozen reference model is attached)."""
    was = model.training
    model.eval()
    sums = torch.zeros(2, dtype=torch.float64, device=device)
    mine = list(range(RANK, len(windows), WORLD))
    for s in range(0, len(mine), batch_size):
        ids = torch.stack([windows[i] for i in mine[s:s + batch_size]]).to(device)
        labels = ids.masked_fill(ids == BOS, -100)
        n = int((labels[:, 1:] != -100).sum())
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            kl = nl_kl(model, ids, labels)
        sums[0] += float(kl) * n
        sums[1] += n
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(sums)
    model.train(was)
    return {"eval_nl_kl": sums[0].item() / sums[1].item()}


@torch.no_grad()
def nl_metrics(model, windows, device, batch_size=16):
    """Mean next-token NLL over the held-out windows (same targets as training), rank::WORLD, all-reduced."""
    was = model.training
    model.eval()
    sums = torch.zeros(2, dtype=torch.float64, device=device)  # summed NLL, targets
    mine = list(range(RANK, len(windows), WORLD))
    for s in range(0, len(mine), batch_size):
        ids = torch.stack([windows[i] for i in mine[s:s + batch_size]]).to(device)
        labels = ids.clone()
        labels[ids == BOS] = -100
        targets = labels[:, 1:]
        n = int((targets != -100).sum())
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = G3.selective_forward(model, input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss
        sums[0] += float(loss) * n
        sums[1] += n
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(sums)
    model.train(was)
    nll = sums[0].item() / sums[1].item()
    return {"eval_nl_loss": nll, "eval_nl_ppl": math.exp(nll), "eval_nl_tokens": int(sums[1].item())}


# ----------------------------------------------------------------------------- callbacks (as gemma4_e1/train.py)
class ThroughputCallback(TrainerCallback):
    def __init__(self, global_batch, model):
        self.global_batch, self.model, self.last, self.records = global_batch, model, None, []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        now, extra = time.monotonic(), {}
        if self.last is not None and state.global_step > self.last[0]:
            extra["chess_seq_per_s"] = round((state.global_step - self.last[0]) * self.global_batch / (now - self.last[1]), 1)
        self.last = (state.global_step, now)
        parts = self.model._loss_parts
        for key in ("chess", "nl", "nl_kl"):
            values = [p[key] for p in parts if key in p]
            if values:
                extra[f"{key}_loss"] = round(sum(values) / len(values), 4)
        parts.clear()
        if torch.cuda.is_available():
            extra["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            extra["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        if state.log_history and state.log_history[-1].get("step") == state.global_step:
            state.log_history[-1].update(extra)
        self.records.append({"step": state.global_step, "loss": logs["loss"], **extra})
        if state.is_world_process_zero:
            print(json.dumps({"throughput": {"step": state.global_step, **extra}}), flush=True)


class ParamCheckCallback(TrainerCallback):
    """Tests only (MIX_BATCH_LOG set): at the first step of every job, each rank logs checksums of its parameters,
    whether lm_head is still tied to the embedding, and the optimizer's step count."""

    def __init__(self, model):
        self.model, self.done = model, False

    def on_step_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
        if self.done or not os.environ.get("MIX_BATCH_LOG"):
            return
        self.done = True
        m = self.model
        sums = {n: float(p.detach().double().sum()) for n, p in m.named_parameters()
                if n in ("model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "model.norm.weight")}
        sums["lm_head"] = float(m.lm_head.weight.detach().double().sum())
        tied = m.lm_head.weight.data_ptr() == m.get_input_embeddings().weight.data_ptr()
        with open(f"{os.environ['MIX_BATCH_LOG']}.params.rank{RANK}", "a") as handle:
            handle.write(json.dumps({"rank": RANK, "step": state.global_step, "tied": tied, "sums": sums}) + "\n")


class StopBeforeLimitCallback(TrainerCallback):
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


CHECKPOINT = re.compile(r"^checkpoint-(\d+)$")


def checkpoint_complete(path, world):
    try:
        names = {p.name for p in path.iterdir()}
    except FileNotFoundError:
        return False
    weights = "model.safetensors" in names
    rng = all(f"rng_state_{r}.pth" in names for r in range(world)) if world > 1 else "rng_state.pth" in names
    return weights and rng and {"trainer_state.json", "optimizer.pt", "scheduler.pt", "config.json"} <= names


def last_complete_checkpoint(output_dir, world, remove_incomplete=False):
    found = sorted((int(m.group(1)), p) for p in Path(output_dir).glob("checkpoint-*")
                   if p.is_dir() and (m := CHECKPOINT.match(p.name)))
    complete = [(s, p) for s, p in found if checkpoint_complete(p, world)]
    if remove_incomplete:
        for s, p in found:
            if not checkpoint_complete(p, world):
                print(f"Removing incomplete checkpoint {p}: {sorted(x.name for x in p.iterdir())}", flush=True)
                shutil.rmtree(p)
    return str(complete[-1][1]) if complete else None


def check_run_config(args, steps, nl_audit):
    config = {k: getattr(args, k) for k in ("model_path", "epochs", "max_steps", "global_batch", "micro_batch", "sampler_block", "lr",
                                            "warmup_ratio", "seed", "eval_rows", "nl_per_step", "nl_eval_windows", "nl_seed")}
    config.update(world_size=WORLD, optimizer_steps=steps, run_version=RUN_VERSION, nl_audit_sha256=nl_audit["sha256"])
    if args.nl_loss == "kl":  # (CE runs keep the run_config of experiment 2 unchanged)
        config.update(nl_loss="kl", kl_weight=args.kl_weight, teacher_path=args.teacher_path)
    path = Path(args.output_dir) / "run_config.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != config:
            raise RuntimeError(f"run settings differ from the ones this run started with:\nnow {config}\nwas {old}")
    elif RANK == 0:
        path.write_text(json.dumps(config, indent=2) + "\n")
    return config


# ----------------------------------------------------------------------------- trainer
def build_trainer(args, model, tokenizer, chess_train, mixed, validation_data, nl_eval, use_gpu=True, stop_at=None):
    per_step = args.micro_batch * WORLD
    if args.global_batch % per_step:
        raise ValueError(f"global batch {args.global_batch} is not a multiple of micro-batch x world ({per_step})")
    accumulation = args.global_batch // per_step
    if args.nl_per_step % (WORLD * accumulation):
        raise ValueError(f"--nl-per-step {args.nl_per_step} is not divisible by world x accumulation ({WORLD * accumulation})")
    nl_per_micro = args.nl_per_step // (WORLD * accumulation)
    training_args = TrainingArguments(
        output_dir=args.output_dir, num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch + nl_per_micro, per_device_eval_batch_size=args.micro_batch,
        gradient_accumulation_steps=accumulation, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio, weight_decay=0.01, max_grad_norm=1.0,
        bf16=use_gpu, tf32=use_gpu, optim="adamw_torch_fused" if use_gpu else "adamw_torch",
        torch_compile=False, use_cpu=not use_gpu,
        eval_strategy="steps", eval_steps=args.eval_steps, eval_on_start=True, prediction_loss_only=True,
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps, logging_first_step=True,
        dataloader_num_workers=args.workers, dataloader_pin_memory=use_gpu,
        dataloader_persistent_workers=args.workers > 0, dataloader_prefetch_factor=4 if args.workers > 0 else None,
        ddp_find_unused_parameters=False, ddp_timeout=7200, average_tokens_across_devices=False,
        remove_unused_columns=False, report_to=args.report_to, seed=args.seed,
    )

    class MixTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            # e1's sampler with e1's block (256), whatever the micro-batch: optimizer step s then trains on exactly
            # e1's step-s chess batch (its W x accumulation groups of --micro-batch, round-robin over the ranks)
            chess_sampler = G3.LengthGroupedChunkSampler(chess_train, block=args.sampler_block, seed=args.seed,
                                                         chunk_size=args.sampler_chunk)
            return CompositeSampler(chess_sampler, len(chess_train), args.micro_batch, nl_per_micro)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
            extra = move_metrics(self.model, eval_dataset if eval_dataset is not None else self.eval_dataset, self.args.device)
            extra.update(nl_metrics(self.model, nl_eval, self.args.device))
            if getattr(self.model, "_teacher", None):
                extra.update(nl_kl_metric(self.model, nl_eval, self.args.device))
                if (args.expect_start_kl_below is not None and self.state.global_step == 0
                        and not extra["eval_nl_kl"] < args.expect_start_kl_below):
                    raise RuntimeError(f"step-0 KL to the base model {extra['eval_nl_kl']:.4g} is not below "
                                       f"{args.expect_start_kl_below}: the run did not start from the expected model")
            self.model._loss_parts.clear()
            self.log(extra)
            metrics.update(extra)
            return metrics

    callback = ThroughputCallback(args.global_batch, model)
    stopper = StopBeforeLimitCallback(stop_at)
    trainer = MixTrainer(model=model, args=training_args, train_dataset=mixed,
                         eval_dataset=validation_data,
                         data_collator=partial(mixed_collate, pad_token_id=tokenizer.pad_token_id),
                         callbacks=[callback, stopper, ParamCheckCallback(model)])
    if trainer.model_accepts_loss_kwargs:
        raise RuntimeError("Trainer would not average the loss over gradient-accumulation steps")
    batches = len(trainer.get_train_dataloader())
    groups = math.ceil(len(chess_train) / args.micro_batch)
    expected = math.ceil(groups / WORLD)
    if abs(batches - expected) > 1:
        raise RuntimeError(f"rank sees {batches:,} micro-batches per epoch, expected {expected:,}: wrong sharding")
    steps = args.max_steps if args.max_steps > 0 else math.ceil(args.epochs * batches / accumulation)
    log(f"Coverage check: {batches:,} composite micro-batches per rank x {WORLD} ranks = all {len(chess_train):,} chess rows "
        f"in groups of {args.micro_batch} (+ {nl_per_micro} NL windows each); global batch {args.global_batch} chess "
        f"({args.micro_batch} x {accumulation} x {WORLD}) + {args.nl_per_step} NL windows; optimizer steps {steps:,}")
    return trainer, callback, stopper, steps, nl_per_micro


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default=str(ROOT / "models" / "gemma-3-270m"))
    parser.add_argument("--output-dir", default=str(ROOT / "ckpt" / "gemma3-270m" / "e6_e1_nl_mix"))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs when > 0 (smoke tests)")
    parser.add_argument("--global-batch", type=int, default=256)
    parser.add_argument("--micro-batch", type=int, default=128, help="chess rows per GPU per forward")
    parser.add_argument("--nl-per-step", type=int, default=28, help="NL windows of 512 tokens per optimizer step")
    parser.add_argument("--nl-eval-windows", type=int, default=2000)
    parser.add_argument("--nl-loss", choices=("ce", "kl"), default="ce",
                        help="ce: next-token loss on the text (experiment 2); kl: KL to the frozen base model (experiment 3)")
    parser.add_argument("--kl-weight", type=float, default=1.0, help="lambda of --nl-loss kl")
    parser.add_argument("--teacher-path", default=str(ROOT / "models" / "gemma-3-270m"))
    parser.add_argument("--expect-start-kl-below", type=float, default=None,
                        help="stop if the step-0 held-out KL to the base model is not below this (fixed starting model)")
    parser.add_argument("--nl-seed", type=int, default=20261109)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.02)
    parser.add_argument("--eval-steps", type=int, default=20_000)
    parser.add_argument("--save-steps", type=int, default=5_000)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--logging-steps", type=int, default=100)
    parser.add_argument("--eval-rows", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sampler-chunk", type=int, default=1_000_000)
    parser.add_argument("--sampler-block", type=int, default=256, help="e1's length-grouping block (its micro-batch)")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--report-to", default="tensorboard")
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean-incomplete", type=int, default=0, metavar="WORLD")
    parser.add_argument("--device", default="cuda", help="cpu: self-test only")
    return parser.parse_args(argv)


def load_all(args):
    data_dir = CHESS_DATA / EXPERIMENT
    audit = G3.require_fresh_audit(data_dir)
    if audit["experiment"] != EXPERIMENT:
        raise RuntimeError("chess audit belongs to another experiment")
    tokenizer = AutoTokenizer.from_pretrained(CHESS_DATA / "tokenizer", local_files_only=True)
    chess_train = ChessDataset(data_dir / "train_tokens")
    validation_all = ChessDataset(data_dir / "validation_tokens")
    if len(chess_train) != audit["train_rows"] or len(validation_all) != audit["validation_rows"]:
        raise RuntimeError("chess row counts do not match the audit")
    rows = np.linspace(0, len(validation_all) - 1, min(args.eval_rows, len(validation_all))).astype(int)
    nl_audit = require_nl_audit()
    if nl_audit["tokenizer_sha256"] != hashlib.sha256((CHESS_DATA / "tokenizer" / "tokenizer.json").read_bytes()).hexdigest():
        raise RuntimeError("NL store was tokenized with another tokenizer")
    nl = NLWindows(nl_audit["train_files"])
    heldout = NLWindows([nl_audit["heldout_file"]])
    nl_eval = [heldout.window(i) for i in range(min(args.nl_eval_windows, len(heldout)))]
    log(f"chess: {len(chess_train):,} train / {len(validation_all):,} validation rows (audited); "
        f"NL: {len(nl):,} train windows, {len(nl_eval):,} held-out eval windows (audited)")
    return tokenizer, chess_train, validation_all, Subset(validation_all, rows.tolist()), nl, nl_eval, nl_audit


def finish(args, trainer, callback, tokenizer, steps, stopper):
    complete = trainer.state.global_step >= trainer.state.max_steps and stopper.stopped_at is None
    if complete:
        trainer.save_model(args.output_dir)
        if trainer.is_world_process_zero():
            tokenizer.save_pretrained(args.output_dir)
    if args.summary_json and trainer.is_world_process_zero():
        rates = [r["chess_seq_per_s"] for r in callback.records[2:] if "chess_seq_per_s" in r]
        evals = [h for h in trainer.state.log_history if "eval_loss" in h]
        Path(args.summary_json).write_text(json.dumps({
            "micro_batch": args.micro_batch, "global_batch": args.global_batch, "world_size": WORLD,
            "nl_per_step": args.nl_per_step, "steps": trainer.state.global_step,
            "median_chess_seq_per_s": statistics.median(rates) if rates else None,
            "peak_mem_gb_rank0": max((r.get("peak_mem_gb", 0) for r in callback.records), default=None),
            "peak_reserved_gb_rank0": max((r.get("peak_reserved_gb", 0) for r in callback.records), default=None),
            "device_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else None,
            "first_eval_loss": evals[0]["eval_loss"] if evals else None,
            "last_eval_loss": evals[-1]["eval_loss"] if evals else None}, indent=2) + "\n")
    if complete and trainer.is_world_process_zero():
        (Path(args.output_dir) / "TRAINING_COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
        log(f"Training complete at step {trainer.state.global_step:,}")
    elif not complete:
        log(f"Stopped at step {trainer.state.global_step:,} of {steps:,}; the next job resumes from the checkpoint")
    return complete


def main(argv=None):
    args = parse_args(argv)
    if args.clean_incomplete:
        print(f"resume point: {last_complete_checkpoint(args.output_dir, args.clean_incomplete, remove_incomplete=True)}")
        return
    use_gpu = args.device == "cuda"
    if use_gpu:
        torch.cuda.set_device(LOCAL_RANK)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    set_seed(args.seed)
    output = Path(args.output_dir)
    if (output / "TRAINING_COMPLETE").exists():
        log("training already complete; nothing to do")
        return
    stop_at = float(os.environ["STOP_AT"]) if os.environ.get("STOP_AT") else None
    tokenizer, chess_train, validation_all, validation_data, nl, nl_eval, nl_audit = load_all(args)
    output.mkdir(parents=True, exist_ok=True)
    last = last_complete_checkpoint(output, WORLD) if args.resume else None
    model = load_model(args.model_path, tokenizer, fresh=last is None, nl_loss=args.nl_loss, kl_weight=args.kl_weight,
                       teacher_path=args.teacher_path)
    init_file = Path(args.model_path) / "INIT_SHA256.txt"
    if last is None and init_file.exists():  # a fixed starting model (models/gemma-3-270m-e1init): verify it bit for bit
        got, want = state_digest(model), init_file.read_text().strip()
        if got != want:
            raise RuntimeError(f"starting model digest {got} != {want} recorded in {init_file}")
        log(f"Starting model verified: state sha256 {got[:16]}… = {init_file}")
    device = torch.device("cuda", LOCAL_RANK) if use_gpu else torch.device("cpu")
    model.to(device)
    for teacher in model._teacher:
        teacher.to(device)
    groups = math.ceil(len(chess_train) / args.micro_batch)
    per_step = args.micro_batch * WORLD
    accumulation = args.global_batch // per_step
    nl_per_micro = args.nl_per_step // max(1, WORLD * accumulation)
    needed = groups * nl_per_micro
    order = nl_permutation(len(nl), needed, args.nl_seed)
    mixed = MixedDataset(chess_train, nl, order)
    probe_chess = collate([validation_all[i] for i in range(16)], pad_token_id=tokenizer.pad_token_id)
    probe_nl = mixed_collate([{"kind": "nl", "input_ids": w, "labels": w.masked_fill(w == BOS, -100)} for w in nl_eval[:2]],
                             tokenizer.pad_token_id)
    got_c, ref_c, got_n, ref_n = dry_run(model, probe_chess, probe_nl, device)
    log(f"Dry run: chess selective {got_c:.4f} vs stock {ref_c:.4f}; NL {'lambda x KL' if args.nl_loss == 'kl' else 'selective'} "
        f"{got_n:.4f} vs {'unchunked full-sequence KL' if args.nl_loss == 'kl' else 'stock'} {ref_n:.4f}; mixed = chess + NL")
    if any(p.dtype != torch.float32 for p in model.parameters() if p.requires_grad):
        raise RuntimeError("trainable parameters must be fp32 master weights")
    log(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M (all trainable, fp32); "
        f"vocabulary {model.config.vocab_size:,}; NL windows used {needed:,} of {len(nl):,} "
        f"({needed * WINDOW / 1e9:.2f} B tokens)")
    trainer, callback, stopper, steps, k = build_trainer(args, model, tokenizer, chess_train, mixed, validation_data,
                                                         nl_eval, use_gpu=use_gpu, stop_at=stop_at)
    if k != nl_per_micro:
        raise RuntimeError("NL per micro-batch computed inconsistently")
    check_run_config(args, steps, nl_audit)
    if stop_at is not None:
        log(f"Will save and stop by {time.strftime('%Y-%m-%d %H:%M', time.localtime(stop_at - STOP_MARGIN_S))}")
    log(f"Resuming from {last}" if last else "Starting from the pretrained model")
    trainer.train(resume_from_checkpoint=last)
    finish(args, trainer, callback, tokenizer, steps, stopper)


if __name__ == "__main__":
    main()
