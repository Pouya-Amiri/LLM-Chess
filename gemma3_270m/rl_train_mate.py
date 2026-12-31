#!/usr/bin/env python3
"""Mate-aware offline KL-regularised RL for a 270M model (default e4, chess vocabulary).

Objective as in rl_train_e1.py: per position, the target q(a) ∝ prior(a)·exp(r(a)/τ) with
prior = (1-u)·softmax(log π_ref) + u/|A| (π_ref = the frozen starting model), and the LoRA policy minimises
-Σ q(a) log π(a) over the complete completions of all legal moves. The KL anchor to the frozen model on every
position is what protects ordinary play.

What is new:
* the reward is mate_reward.rewards: mate distance and progress are no longer saturated (see that module);
* batches are stratified: --focus-fraction of each batch from positions where the side to move has a forced mate
  or is >= +5 pawns ("mate"/"won"), the rest from ordinary positions (two independent seeded samplers, resumable);
* validation metrics by class: ordinary positions — arg-max agreement with the starting model (ref_agree),
  arg-max reward, arg-max = Stockfish best; mate positions — arg-max mates, arg-max is a shortest mate;
* encoding: bench.Policy.encode of the experiment (asserts the training tokenization; e4: <bos> <fen> c1..c86
  <best_move> MOVE <eos>, the completion is MOVE + <eos>);
* the final adapter is merged; TRAINING_COMPLETE is written only if bench.Policy (what the benchmark loads) on
  the reloaded merged model reproduces the adapter model's move log-probs and legal/greedy choices on 64 positions.
Pool format: prepare_rl_pool / build_pool_mate.py, read by rl_train_e1.load_pool with all its checks.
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
import rl_train_e1 as R  # noqa: E402  (puts shared/ on sys.path)
from rl_train_e1 import BM, RL, chunk_positions, position_logprobs  # noqa: E402
import mate_reward as MR  # noqa: E402

RUN_VERSION = "gemma3-270m-mate-rl-v1"
STOP = False


def request_stop(_signum, _frame):
    global STOP
    STOP = True


class Encoder:
    """bench.Policy's encoder without a model: prompt + per-move completions exactly as in training."""

    def __init__(self, experiment, tokenizer_dir):
        policy = BM.Policy.__new__(BM.Policy)
        policy.experiment, policy.chess_vocab = experiment, experiment == "e4_fen_move_chess_vocab"
        policy.bos, policy.eos, policy.pad = 2, 1, 0
        if policy.chess_vocab:
            policy.vocab = BM.ChessVocab()
        else:
            from transformers import AutoTokenizer
            policy.tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
            policy.newline = policy.tok("\n", add_special_tokens=False)["input_ids"]
        self.policy, self.pad, self.eos = policy, 0, 1
        self.fast = None if policy.chess_vocab else R.FastEncoder(policy)

    def encode(self, board, ucis):
        return self.fast.encode(board, ucis) if self.fast else self.policy.encode(board, ucis)

    def check(self, board, ucis):
        if self.fast:
            self.fast.check(board, ucis)  # e4: Policy.encode itself asserts the training tokenization


class MatePosition:
    __slots__ = ("fen", "source", "moves", "rewards", "prompt", "completions", "kind", "mate", "shortest")

    def __init__(self, row, encoder, wdl_weight, check):
        self.fen, self.source = row["fen"], row["source"]
        self.moves = sorted(row["moves"])
        rewards, self.kind = MR.rewards(row["moves"], self.moves, wdl_weight)
        if self.kind == "other":  # identical by construction; keep the original function as the source of truth
            best_score, best_cp = row["moves"][row["best_move"]]
            rewards = [RL.reward_for_move(best_score, row["moves"][u][0], best_cp, row["moves"][u][1], wdl_weight)
                       for u in self.moves]
        self.rewards = torch.tensor(rewards)
        cps = [row["moves"][u][1] for u in self.moves]
        self.mate = [cp >= MR.MATE_CP for cp in cps]
        best = max(cps)
        self.shortest = [cp >= MR.MATE_CP and cp == best for cp in cps]
        board = chess.Board(row["fen"])
        if check:
            encoder.check(board, self.moves)
        self.prompt, self.completions = encoder.encode(board, self.moves)


class StratifiedSampler:
    """Per step: n_focus indices from the mate/won positions, the rest from the others (both PoolSamplers)."""

    def __init__(self, positions, focus_fraction, per_step, rng, state=None):
        self.focus = [i for i, p in enumerate(positions) if p.kind in ("mate", "won")]
        self.other = [i for i, p in enumerate(positions) if p.kind == "other"]
        self.n_focus = min(per_step, round(focus_fraction * per_step)) if self.focus else 0
        if not self.other and self.n_focus < per_step:
            raise RuntimeError("no ordinary positions to fill the batch")
        self.per_step = per_step
        self.a = RL.PoolSampler(len(self.focus), rng, state["focus"] if state else None) if self.focus else None
        self.b = RL.PoolSampler(len(self.other), rng, state["other"] if state else None) if self.other else None

    def batch(self):
        out = [self.focus[self.a.next()] for _ in range(self.n_focus)]
        out += [self.other[self.b.next()] for _ in range(self.per_step - self.n_focus)]
        return out

    def state(self):
        return {"focus": self.a.state() if self.a else None, "other": self.b.state() if self.b else None}


def greedy_move(model, encoder, prompt):
    """Free greedy decoding as bench.Policy.choose_greedy does (e4: one token; e1: up to 8 tokens)."""
    device = next(model.parameters()).device
    ids = torch.tensor([prompt], device=device)
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                             max_new_tokens=2 if encoder.policy.chess_vocab else 8, eos_token_id=[encoder.eos],
                             pad_token_id=encoder.pad)[0, len(prompt):].tolist()
    if encoder.policy.chess_vocab:
        return encoder.policy.vocab.tokens[out[0]] if out else ""
    if not out or out[-1] != encoder.eos:
        return ""
    return "".join(encoder.policy.tok.convert_ids_to_tokens(out[:-1]))


def evaluate(model, encoder, positions, cache, args, step, output):
    model.eval()
    R.fill_reference(model, positions, range(len(positions)), cache, "validation", encoder.pad, args.max_sequences)
    groups = {"all": [], "other": [], "mate": [], "won": []}
    with torch.no_grad():
        for chunk in chunk_positions([len(p.moves) for p in positions], args.max_sequences):
            values = position_logprobs(model, [positions[i].prompt for i in chunk],
                                       [positions[i].completions for i in chunk], encoder.pad)
            for i, value in zip(chunk, values):
                p, v, ref = positions[i], value.float().cpu(), cache[("validation", i)]
                s = RL.position_stats(v, p.rewards, ref)
                top = int(v.argmax())
                s["ref_agree"] = float(top == int(ref.argmax()))
                s["argmax_mates"] = float(p.mate[top])
                s["argmax_shortest_mate"] = float(p.shortest[top])
                groups["all"].append(s)
                groups[p.kind].append(s)
    summary = {"step": step, **{k: {"n": len(v), **(RL.mean_stats(v) if v else {})} for k, v in groups.items()}}
    legal = sum(greedy_move(model, encoder, p.prompt) in p.moves for p in positions[:args.greedy_rows])
    summary["greedy_legal"] = legal / min(len(positions), args.greedy_rows)
    with (output / "validation.jsonl").open("a") as handle:
        handle.write(json.dumps({"summary": summary}) + "\n")
    print(json.dumps({"validation": summary}), flush=True)
    model.train()
    return summary


def save_final(output, model, encoder, run_config, positions, args):
    final = output / "final"
    check = positions[:64]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.eval()
    with torch.no_grad():
        before = [v.float().cpu() for chunk in chunk_positions([len(p.moves) for p in check], args.max_sequences)
                  for v in position_logprobs(model, [check[i].prompt for i in chunk],
                                             [check[i].completions for i in chunk], encoder.pad)]
    greedy_before = [greedy_move(model, encoder, p.prompt) for p in check]
    merged = model.merge_and_unload(safe_merge=True)
    merged.config.use_cache = True
    merged.save_pretrained(final, safe_serialization=True)
    if encoder.policy.chess_vocab:
        BM.ChessVocab().save(final / "chess_vocab.json")
    (final / "rl_run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    del merged, model
    policy = BM.Policy(args.experiment, str(final), str(ROOT / "data/gemma3_270m/tokenizer"), args.device)
    worst, legal_agree, greedy_agree = 0.0, 0, 0
    with torch.no_grad():
        after = [v.float().cpu() for chunk in chunk_positions([len(p.moves) for p in check], args.max_sequences)
                 for v in position_logprobs(policy.model, [check[i].prompt for i in chunk],
                                            [check[i].completions for i in chunk], encoder.pad)]
    for p, b, a, g in zip(check, before, after, greedy_before):
        worst = max(worst, float((b - a).abs().max()))
        board = chess.Board(p.fen)
        chosen = policy.choose_legal(board)[0]
        legal_agree += chosen == p.moves[int(b.argmax())] or float(b.max() - b[p.moves.index(chosen)]) < 1e-3
        move, info = policy.choose_greedy(board, random.Random(0))
        greedy_agree += (move == g) if info["source"] == "greedy" else (g not in p.moves)
    report = {"positions": len(check), "max_abs_logprob_diff": worst, "choose_legal_agrees": legal_agree,
              "choose_greedy_agrees": greedy_agree}
    print(json.dumps({"merge_check": report}), flush=True)
    (final / "merge_check.json").write_text(json.dumps(report, indent=2) + "\n")
    if worst > 2e-3 or legal_agree != len(check) or greedy_agree < len(check) - 1:
        raise RuntimeError(f"merged model does not reproduce the trained policy: {report}")
    (final / "TRAINING_COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    (output / "TRAINING_COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    print(f"Saved and verified merged model {final}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="e4_fen_move_chess_vocab", choices=("e1_fen_move", "e4_fen_move_chess_vocab"))
    parser.add_argument("--model-path", default=None, help="default: ckpt/gemma3-270m/<experiment>")
    parser.add_argument("--pool-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exclude-pgns", default=str(ROOT / "logs/g3_270m/bench/*/pgn/*.pgn"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--positions-per-step", type=int, default=32)
    parser.add_argument("--focus-fraction", type=float, default=0.5)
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
        raise RuntimeError("a CUDA GPU is required; use rl_train_mate.slurm")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.model_path = args.model_path or str(ROOT / "ckpt" / "gemma3-270m" / args.experiment)
    t0 = time.time()
    encoder = Encoder(args.experiment, ROOT / "data/gemma3_270m/tokenizer")
    excluded, pgn_hashes = R.benchmark_positions(args.exclude_pgns)
    R.Position = MatePosition  # load_pool builds positions with this class (all of its checks unchanged)
    manifest, data, dropped = R.load_pool(args.pool_dir, encoder, args.wdl_weight, excluded)
    if args.max_positions:
        data = {k: v[:args.max_positions] for k, v in data.items()}
    kinds = {s: {k: sum(p.kind == k for p in v) for k in ("mate", "won", "other")} for s, v in data.items()}
    print(f"Pool {args.pool_dir}: {len(data['train'])} train / {len(data['validation'])} validation positions, "
          f"classes {kinds}; dropped {dropped} benchmark positions; loaded in {time.time() - t0:.0f} s", flush=True)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if (output / "TRAINING_COMPLETE").exists():
        print("already complete", flush=True)
        return
    run_config = {"run_version": RUN_VERSION, "experiment": args.experiment, "model": str(Path(args.model_path).resolve()),
                  "pool_train_sha256": manifest["sha256"]["train"], "pool_validation_sha256": manifest["sha256"]["validation"],
                  "dropped_benchmark_positions": dropped, "max_positions": args.max_positions,
                  **{k: getattr(args, k) for k in ("steps", "positions_per_step", "focus_fraction", "temperature",
                                                    "uniform_mix", "wdl_weight", "lora_rank", "lr", "warmup_steps",
                                                    "min_lr_ratio", "max_grad_norm", "seed")}}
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
    expected_vocab = len(BM.ChessVocab()) if encoder.policy.chess_vocab else 262_214
    if model.config.vocab_size != expected_vocab:
        raise RuntimeError(f"model vocabulary {model.config.vocab_size} != {expected_vocab} for {args.experiment}")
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
    sampler = StratifiedSampler(data["train"], args.focus_fraction, args.positions_per_step, rng,
                                state["sampler"] if state else None)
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
    print(f"Trainable {sum(p.numel() for p in trainable) / 1e6:.2f} M; {sampler.n_focus}/{args.positions_per_step} focus "
          f"positions per step from {len(sampler.focus)} (others from {len(sampler.other)})", flush=True)
    if start == 0:
        probe = data["validation"][:16]
        R.fill_reference(model, probe, range(len(probe)), cache, "init", encoder.pad, args.max_sequences)
        with torch.no_grad():
            values = position_logprobs(model, [p.prompt for p in probe], [p.completions for p in probe], encoder.pad)
        if max(float((v.float().cpu() - cache[("init", i)]).abs().max()) for i, v in enumerate(values)) > 1e-5:
            raise RuntimeError("fresh adapter changes the model's log-probs")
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
    save_final(output, model, encoder, run_config, data["validation"], args)


if __name__ == "__main__":
    main()
