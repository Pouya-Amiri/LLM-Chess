#!/usr/bin/env python3
"""RL round 2 for e4 + mate-aware RL (default start: ckpt/gemma3-270m-rl/e4_mate_r1/final).

Same objective, encoder, checkpointing and verified merge as rl_train_mate.py (round 1): per position the target
q(a) ∝ prior(a)·exp(r(a)/τ), prior = (1-u)·softmax(log π_ref) + u/|A| with π_ref the frozen starting model, and the
LoRA policy minimises -Σ q(a) log π(a) over the complete move completions. What changes:
* pool: build_pool_r2.py (positions where the model erred in its own games, labelled by a 1M-node search; ordinary
  positions likewise; exact tablebase labels for every position with <= 5 pieces);
* reward: reward_r2.rewards (round 1's mate reward for Stockfish rows; exact tablebase rewards for "syzygy" rows);
* batches are stratified over four strata with fixed fractions: mistake / ordinary (the pool's screening strata, for
  rows that are neither mating, won nor tablebase), conversion (Stockfish mate or won class), endings (tablebase);
* validation metrics per stratum and per reward class, including for tablebase positions whether the arg-max keeps
  the position's best tablebase result.
"""
import argparse
import json
import math
import random
import signal
import sys
import time
from pathlib import Path

import chess
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import rl_train_e1 as R  # noqa: E402
from rl_train_e1 import BM, RL, chunk_positions, position_logprobs  # noqa: E402
import mate_reward as MR  # noqa: E402
import reward_r2 as RW  # noqa: E402
import rl_train_mate as M  # noqa: E402  Encoder, greedy_move, save_final

RUN_VERSION = "gemma3-270m-rl-r2-v1"
STRATA = ("mistake", "ordinary", "conversion", "endings")
STOP = False


def request_stop(_signum, _frame):
    global STOP
    STOP = True


def stratum_of(row, kind):
    if kind == "tb":
        return "endings"
    if kind in ("mate", "won"):
        return "conversion"
    if row["stratum"] not in ("mistake", "ordinary"):
        raise RuntimeError(f"unexpected stratum {row['stratum']} for a {kind} row")
    return row["stratum"]


class R2Position:
    __slots__ = ("fen", "source", "moves", "rewards", "prompt", "completions", "kind", "stratum", "mate", "shortest", "keep")

    def __init__(self, row, encoder, wdl_weight, check):
        self.fen, self.source = row["fen"], row["source"]
        self.moves = sorted(row["moves"])
        rewards, self.kind = RW.rewards(row, self.moves, wdl_weight)
        if self.kind == "other":  # the original reward function stays the source of truth
            best_score, best_cp = row["moves"][row["best_move"]]
            rewards = [RL.reward_for_move(best_score, row["moves"][u][0], best_cp, row["moves"][u][1], wdl_weight)
                       for u in self.moves]
        self.rewards = torch.tensor(rewards)
        self.stratum = stratum_of(row, self.kind)
        if self.kind == "tb":
            self.mate = [False] * len(self.moves)
            self.shortest = [False] * len(self.moves)
        else:
            cps = [row["moves"][u][1] for u in self.moves]
            self.mate = [cp >= MR.MATE_CP for cp in cps]
            self.shortest = [cp >= MR.MATE_CP and cp == max(cps) for cp in cps]
        self.keep = [r > 0 for r in rewards]  # tablebase: the move keeps the best result (wins/draws when possible)
        board = chess.Board(row["fen"])
        if check:
            encoder.check(board, self.moves)
        self.prompt, self.completions = encoder.encode(board, self.moves)


class StrataSampler:
    """Per step a fixed number of positions from each stratum (fractions renormalised over non-empty strata)."""

    def __init__(self, positions, fractions, per_step, rng, state=None):
        self.index = {s: [i for i, p in enumerate(positions) if p.stratum == s] for s in STRATA}
        live = {s: f for s, f in fractions.items() if self.index[s] and f > 0}
        if not live:
            raise RuntimeError("no stratum has positions")
        total = sum(live.values())
        exact = {s: per_step * f / total for s, f in live.items()}
        self.n = {s: int(exact[s]) for s in live}
        for s in sorted(live, key=lambda s: -(exact[s] - self.n[s]))[:per_step - sum(self.n.values())]:
            self.n[s] += 1
        self.samplers = {s: RL.PoolSampler(len(self.index[s]), rng, state[s] if state else None) for s in live}

    def batch(self):
        return [self.index[s][self.samplers[s].next()] for s in STRATA if s in self.samplers for _ in range(self.n[s])]

    def state(self):
        return {s: v.state() for s, v in self.samplers.items()}


def evaluate(model, encoder, positions, cache, args, step, output):
    model.eval()
    R.fill_reference(model, positions, range(len(positions)), cache, "validation", encoder.pad, args.max_sequences)
    groups = {"all": []}
    with torch.no_grad():
        for chunk in chunk_positions([len(p.moves) for p in positions], args.max_sequences):
            values = position_logprobs(model, [positions[i].prompt for i in chunk],
                                       [positions[i].completions for i in chunk], encoder.pad)
            for i, value in zip(chunk, values):
                p, v, ref = positions[i], value.float().cpu(), cache[("validation", i)]
                s = RL.position_stats(v, p.rewards, ref)
                top = int(v.argmax())
                s.update(ref_agree=float(top == int(ref.argmax())), argmax_mates=float(p.mate[top]),
                         argmax_shortest_mate=float(p.shortest[top]), argmax_keeps_result=float(p.keep[top]),
                         ref_keeps_result=float(p.keep[int(ref.argmax())]), ref_argmax_reward=float(p.rewards[int(ref.argmax())]))
                for g in ("all", f"stratum:{p.stratum}", f"class:{p.kind}"):
                    groups.setdefault(g, []).append(s)
    summary = {"step": step, **{k: {"n": len(v), **RL.mean_stats(v)} for k, v in sorted(groups.items())}}
    legal = sum(M.greedy_move(model, encoder, p.prompt) in p.moves for p in positions[:args.greedy_rows])
    summary["greedy_legal"] = legal / min(len(positions), args.greedy_rows)
    with (output / "validation.jsonl").open("a") as handle:
        handle.write(json.dumps({"summary": summary}) + "\n")
    print(json.dumps({"validation": summary}), flush=True)
    model.train()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="e4_fen_move_chess_vocab", choices=("e4_fen_move_chess_vocab",))
    parser.add_argument("--model-path", default=str(ROOT / "ckpt/gemma3-270m-rl/e4_mate_r1/final"))
    parser.add_argument("--pool-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exclude-pgns", default=str(ROOT / "logs/g3_270m/bench/*/pgn/*.pgn"))
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--positions-per-step", type=int, default=32)
    parser.add_argument("--frac-mistake", type=float, default=0.40)
    parser.add_argument("--frac-ordinary", type=float, default=0.25)
    parser.add_argument("--frac-conversion", type=float, default=0.20)
    parser.add_argument("--frac-endings", type=float, default=0.15)
    parser.add_argument("--max-sequences", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--uniform-mix", type=float, default=0.05)
    parser.add_argument("--wdl-weight", type=float, default=0.5)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--greedy-rows", type=int, default=500)
    parser.add_argument("--max-positions", type=int, default=0, help="gate/smoke only: truncate each split")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("a CUDA GPU is required; use rl_train_r2.slurm")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t0 = time.time()
    if not (Path(args.model_path) / "TRAINING_COMPLETE").exists():
        raise RuntimeError(f"starting model {args.model_path} is not a verified complete model")
    encoder = M.Encoder(args.experiment, ROOT / "data/gemma3_270m/tokenizer")
    excluded, pgn_hashes = R.benchmark_positions(args.exclude_pgns)
    R.Position = R2Position  # load_pool builds positions with this class (all of its checks unchanged)
    manifest, data, dropped = R.load_pool(args.pool_dir, encoder, args.wdl_weight, excluded)
    if manifest.get("builder") != "gemma3-270m-rl-pool-r2-v1":
        raise RuntimeError("pool was not built by build_pool_r2.py")
    if args.max_positions:  # gate/smoke: the first positions of EVERY stratum (the pool files are ordered by stratum)
        def take(positions):
            per, out = {}, []
            for p in positions:
                if per.get(p.stratum, 0) < max(1, args.max_positions // len(STRATA)):
                    out.append(p)
                    per[p.stratum] = per.get(p.stratum, 0) + 1
            return out
        data = {k: take(v) for k, v in data.items()}
    strata = {s: {k: sum(p.stratum == k for p in v) for k in STRATA} for s, v in data.items()}
    kinds = {s: {k: sum(p.kind == k for p in v) for k in ("other", "mate", "won", "tb")} for s, v in data.items()}
    print(f"Pool {args.pool_dir}: {len(data['train'])} train / {len(data['validation'])} validation positions; strata {strata}; "
          f"classes {kinds}; dropped {dropped} benchmark positions; loaded in {time.time() - t0:.0f} s", flush=True)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if (output / "TRAINING_COMPLETE").exists():
        print("already complete", flush=True)
        return
    fractions = {"mistake": args.frac_mistake, "ordinary": args.frac_ordinary, "conversion": args.frac_conversion,
                 "endings": args.frac_endings}
    run_config = {"run_version": RUN_VERSION, "experiment": args.experiment, "model": str(Path(args.model_path).resolve()),
                  "pool_train_sha256": manifest["sha256"]["train"], "pool_validation_sha256": manifest["sha256"]["validation"],
                  "dropped_benchmark_positions": dropped, "max_positions": args.max_positions, "fractions": fractions,
                  **{k: getattr(args, k) for k in ("steps", "positions_per_step", "temperature", "uniform_mix", "wdl_weight",
                                                    "lora_rank", "lr", "warmup_steps", "min_lr_ratio", "max_grad_norm", "seed")}}
    (output / "excluded_benchmark_pgns.json").write_text(json.dumps(pgn_hashes, indent=1) + "\n")
    saved = sorted(p for p in output.glob("step_*") if (p / "state.pt").exists())
    resume = saved[-1] if saved else None
    state = torch.load(resume / "state.pt", map_location="cpu", weights_only=False) if resume else None
    if state and state["run_config"] != run_config:
        raise RuntimeError("resume checkpoint has different model, pool or training settings")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.float32, attn_implementation="sdpa",
                                                 local_files_only=True)
    if model.config.vocab_size != len(BM.ChessVocab()):
        raise RuntimeError("model vocabulary does not match chess_vocab")
    model = (PeftModel.from_pretrained(model, resume / "adapter", is_trainable=True) if resume else
             get_peft_model(model, LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.0,
                                              bias="none", task_type=TaskType.CAUSAL_LM, target_modules=R.LORA_TARGETS)))
    model.config.use_cache = False
    model.to(args.device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable or any(p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError("expected fp32 base and fp32 trainable adapter parameters")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, RL.lr_lambda(args.warmup_steps, args.steps, args.min_lr_ratio))
    sampler = StrataSampler(data["train"], fractions, args.positions_per_step, rng, state["sampler"] if state else None)
    if state:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        rng.setstate(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        if state.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    start = state["step"] if state else 0
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)
    cache, train = {}, data["train"]
    print(f"Trainable {sum(p.numel() for p in trainable) / 1e6:.2f} M; per step {sampler.n} "
          f"(of {({s: len(v) for s, v in sampler.index.items()})})", flush=True)
    if start == 0:
        # the fresh adapter (B = 0) must be a no-op; checked in full fp32, since TF32 matmuls (used for training) are
        # not bit-reproducible between the adapter and no-adapter code paths on GPU
        probe = data["validation"][:16]
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        R.fill_reference(model, probe, range(len(probe)), cache, "init", encoder.pad, args.max_sequences)
        with torch.no_grad():
            values = position_logprobs(model, [p.prompt for p in probe], [p.completions for p in probe], encoder.pad)
        diff = max(float((v.float().cpu() - cache[("init", i)]).abs().max()) for i, v in enumerate(values))
        print(f"init check (fp32): fresh adapter changes log-probs by at most {diff:.2e}", flush=True)
        if diff > 1e-5:
            raise RuntimeError(f"fresh adapter changes the model's log-probs by {diff:.2e}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        evaluate(model, encoder, data["validation"], cache, args, 0, output)
    model.train()
    with (output / "train_log.jsonl").open("a") as log:
        for step in range(start + 1, args.steps + 1):
            batch = sampler.batch()
            R.fill_reference(model, train, batch, cache, "train", encoder.pad, args.max_sequences)
            optimizer.zero_grad(set_to_none=True)
            stats, loss_total = [], 0.0
            for chunk in chunk_positions([len(train[i].moves) for i in batch], args.max_sequences):
                chosen = [batch[j] for j in chunk]
                values = position_logprobs(model, [train[i].prompt for i in chosen],
                                           [train[i].completions for i in chosen], encoder.pad)
                loss = 0.0
                for i, value in zip(chosen, values):
                    reference = cache[("train", i)]
                    target = RL.target_distribution(reference, train[i].rewards, args.temperature, args.uniform_mix)
                    loss = loss - (target.to(value.device) * value).sum()
                    stats.append(RL.position_stats(value.detach().float().cpu(), train[i].rewards, reference))
                (loss / len(batch)).backward()
                loss_total += float(loss.detach())
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            if not math.isfinite(float(grad_norm)):
                raise RuntimeError(f"non-finite gradient norm at step {step}")
            optimizer.step()
            scheduler.step()
            record = {"step": step, "loss": loss_total / len(batch), "grad_norm": float(grad_norm),
                      "lr": scheduler.get_last_lr()[0], **RL.mean_stats(stats)}
            log.write(json.dumps(record) + "\n")
            if step % args.log_every == 0:
                log.flush()
                print(json.dumps(record), flush=True)
            if STOP:
                log.flush()
                R.save_checkpoint(output, step, model, optimizer, scheduler, rng, sampler, run_config)
                print("Stop signal received; saved checkpoint", flush=True)
                return
            if step % args.eval_every == 0 or step == args.steps:
                evaluate(model, encoder, data["validation"], cache, args, step, output)
            if step % args.save_every == 0 or step == args.steps:
                R.save_checkpoint(output, step, model, optimizer, scheduler, rng, sampler, run_config)
    M.save_final(output, model, encoder, run_config, data["validation"], args)


if __name__ == "__main__":
    main()
