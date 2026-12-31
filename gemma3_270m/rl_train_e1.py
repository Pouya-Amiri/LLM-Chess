#!/usr/bin/env python3
"""Offline KL-regularised policy improvement for the 270M e1 model (FEN -> best move).

The method, reward and target are those of shared/rl_train.py, imported
from there unchanged: for each pool position with Stockfish rewards r(a) for every legal move,
    q(a) ∝ prior(a) · exp(r(a)/tau),   prior = (1 - u)·softmax(log pi_ref) + u/|A|,
and a LoRA policy minimises -sum_a q(a) log pi(a) over the full completions of all legal moves.

What this trainer adds, and why:
* e1's exact training format: prompt and completions come from gemma3_270m/bench.py's Policy.encode
  ('<bos><fen>\\n{fen}\\n<best_move>\\n' + move + <eos>), which asserts the training tokenization; the
  benchmark scores moves with the same code.
* fp32 everywhere (frozen base and adapter): 270M parameters are cheap, and small updates
  are not rounded away as they would be in bf16.
* Every pool position must carry e1's SHA-256 split label (shared/prepare_data.py), so the
  pool's validation positions are also e1 validation positions.
* Positions that occur in any 270M benchmark game (logs/g3_270m/bench/*/pgn) are dropped, so the RL model
  is never trained on positions from the games it is later compared on.
* Greedy validation decodes one position at a time (left-padded batched decoding returned no
  move for some batches).
* At the end the adapter is merged into an fp32 model in <output>/final (+ TRAINING_COMPLETE), which
  gemma3_270m/bench.py benchmarks with --model-dir.
"""
import argparse
import glob
import hashlib
import json
import math
import random
import signal
import sys
import time
from pathlib import Path

import chess
import chess.pgn
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.append(str(ROOT / "shared"))  # appended: must not shadow gemma3_270m modules
import bench as BM  # noqa: E402
import rl_train as RL  # noqa: E402  reward_for_move, target_distribution, position_stats, mean_stats, PoolSampler, lr_lambda
from move_scoring import chunk_positions, position_logprobs  # noqa: E402
from prepare_rl_pool import POOL_VERSION, sha256_file  # noqa: E402

G3 = BM._load("g3_prep", ROOT / "shared" / "prepare_data.py")
LORA_TARGETS = RL.LORA_TARGETS
RUN_VERSION = "gemma3-270m-e1-rl-v1"
STOP = False


def request_stop(_signum, _frame):
    global STOP
    STOP = True


def e1_split(normalized):
    return G3.split_for(G3.digest(normalized))


def benchmark_positions(pattern):
    """Normalized FENs of every position in every game of the matched PGNs, and the PGN hashes."""
    seen, hashes = set(), {}
    for path in sorted(glob.glob(pattern)):
        hashes[str(Path(path).relative_to(ROOT))] = sha256_file(Path(path))
        with open(path, encoding="utf-8") as handle:
            while (game := chess.pgn.read_game(handle)) is not None:
                board = game.board()
                seen.add(BM.normalize_fen(board.fen()))
                for move in game.mainline_moves():
                    board.push(move)
                    seen.add(BM.normalize_fen(board.fen()))
    if not hashes:
        raise RuntimeError(f"no benchmark PGNs match {pattern}")
    return seen, hashes


class FastEncoder:
    """e1 prompt/completion ids, equal to bench.Policy.encode but with one tokenizer call per position.

    After the <best_move> special token the text is tokenized independently of what precedes it, so a
    move's completion ids ('<best_move>\n' + move, minus the marker, + <eos>) are the same in every
    position and are cached per move. check() compares against Policy.encode (which asserts the
    training tokenization); load_pool runs it on every validation position and every 100th train one."""

    def __init__(self, policy):
        self.policy, self.tok, self.cache = policy, policy.tok, {}
        self.marker = self.tok("<best_move>\n", add_special_tokens=False)["input_ids"]

    def prompt(self, board):
        return [self.policy.bos] + self.tok(f"<fen>\n{BM.normalize_fen(board.fen())}\n<best_move>\n",
                                             add_special_tokens=False)["input_ids"]

    def completion(self, uci):
        if uci not in self.cache:
            ids = self.tok("<best_move>\n" + uci, add_special_tokens=False)["input_ids"]
            if ids[:len(self.marker)] != self.marker:
                raise RuntimeError(f"'<best_move>\\n' is not a token prefix before {uci}")
            self.cache[uci] = ids[len(self.marker):] + [self.policy.eos]
        return self.cache[uci]

    def encode(self, board, ucis):
        return self.prompt(board), [self.completion(u) for u in ucis]

    def check(self, board, ucis):
        if self.encode(board, ucis) != self.policy.encode(board, ucis):
            raise RuntimeError(f"fast encoding differs from bench.Policy.encode in {board.fen()}")


class Position:
    __slots__ = ("fen", "source", "moves", "rewards", "prompt", "completions")

    def __init__(self, row, encoder, wdl_weight, check):
        self.fen, self.source = row["fen"], row["source"]
        self.moves = sorted(row["moves"])
        best_score, best_cp = row["moves"][row["best_move"]]
        self.rewards = torch.tensor([RL.reward_for_move(best_score, row["moves"][u][0], best_cp, row["moves"][u][1],
                                                        wdl_weight) for u in self.moves])
        board = chess.Board(row["fen"])
        if check:
            encoder.check(board, self.moves)
        self.prompt, self.completions = encoder.encode(board, self.moves)


def load_pool(directory, encoder, wdl_weight, excluded):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("pool_version") != POOL_VERSION:
        raise RuntimeError("unexpected RL pool version")
    data, dropped, seen = {}, {}, set()
    for split in ("train", "validation"):
        path = directory / f"{split}.jsonl"
        if sha256_file(path) != manifest["sha256"][split]:
            raise RuntimeError(f"RL pool checksum mismatch: {path}")
        positions, n_rows = [], 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                n_rows += 1
                normalized = row["normalized_fen"]
                board = chess.Board(row["fen"])
                if (row["split"] != split or e1_split(normalized) != split or normalized in seen
                        or BM.normalize_fen(board.fen()) != normalized or not board.is_valid()
                        or set(row["moves"]) != {m.uci() for m in board.legal_moves}):
                    raise RuntimeError(f"position fails the split/format/legality checks in {path}: {row['fen']}")
                seen.add(normalized)
                if normalized in excluded:
                    dropped[split] = dropped.get(split, 0) + 1
                    continue
                positions.append(Position(row, encoder, wdl_weight, check=split == "validation" or n_rows % 100 == 0))
        if n_rows != sum(manifest["counts"][split].values()):
            raise RuntimeError(f"RL pool count mismatch: {path}")
        data[split] = positions
    return manifest, data, dropped


def fill_reference(model, positions, indices, cache, key, pad_id, max_sequences):
    missing = sorted({i for i in indices if (key, i) not in cache})
    if not missing:
        return
    with torch.no_grad(), model.disable_adapter():
        for chunk in chunk_positions([len(positions[i].moves) for i in missing], max_sequences):
            chosen = [missing[j] for j in chunk]
            values = position_logprobs(model, [positions[i].prompt for i in chosen],
                                       [positions[i].completions for i in chosen], pad_id)
            for i, value in zip(chosen, values):
                cache[(key, i)] = value.float().cpu()


def greedy_move(model, encoder, prompt):
    """bench.py's greedy decoding (Policy.choose_greedy) for one prompt, through the PEFT model."""
    ids = torch.tensor([prompt], device=next(model.parameters()).device)
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=8,
                             eos_token_id=[encoder.eos], pad_token_id=encoder.pad)[0, len(prompt):].tolist()
    if not out or out[-1] != encoder.eos:
        return ""
    return "".join(encoder.tok.convert_ids_to_tokens(out[:-1]))


def evaluate(model, encoder, positions, cache, args, step, output, tag="validation"):
    model.eval()
    fill_reference(model, positions, range(len(positions)), cache, tag, encoder.pad, args.max_sequences)
    records = []
    with torch.no_grad():
        for chunk in chunk_positions([len(p.moves) for p in positions], args.max_sequences):
            values = position_logprobs(model, [positions[i].prompt for i in chunk],
                                       [positions[i].completions for i in chunk], encoder.pad)
            for i, value in zip(chunk, values):
                records.append(RL.position_stats(value.float().cpu(), positions[i].rewards, cache[(tag, i)]))
    cases = []
    for position, stats in zip(positions, records):
        move = greedy_move(model, encoder, position.prompt)
        legal = move in position.moves
        stats.update(generated_legal=float(legal),
                     generated_reward=float(position.rewards[position.moves.index(move)]) if legal else -1.0)
        cases.append({"fen": position.fen, "source": position.source, "generated": move, **stats})
    by_source = {}
    for case, stats in zip(cases, records):
        by_source.setdefault(case["source"], []).append(stats)
    summary = {"step": step, "cases": len(cases), **RL.mean_stats(records),
               "by_source": {s: {"cases": len(v), **RL.mean_stats(v)} for s, v in sorted(by_source.items())}}
    with (output / "validation.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"summary": summary, "cases": cases}) + "\n")
    print(json.dumps({"validation": summary}), flush=True)
    model.train()
    return summary


def save_checkpoint(output, step, model, optimizer, scheduler, rng, sampler, run_config):
    target, temporary = output / f"step_{step:06d}", output / f".step_{step:06d}.partial"
    if target.exists():
        raise FileExistsError(f"checkpoint already exists: {target}")
    temporary.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(temporary / "adapter")
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "rng": rng.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "sampler": sampler.state(), "run_config": run_config, "step": step}, temporary / "state.pt")
    temporary.rename(target)
    print(f"Saved {target}", flush=True)


def save_final(output, model, encoder, run_config, positions, args):
    """Merge the adapter into the fp32 base, save it where bench.py --model-dir loads it, and verify it.

    TRAINING_COMPLETE is written only if the merged model reloaded from disk reproduces the adapter
    model's move log-probs, and bench.py's own choose_legal / choose_greedy on it agree with the arg-max
    and greedy move of the adapter model, on up to 64 validation positions."""
    final = output / "final"
    check = positions[:64]
    torch.backends.cuda.matmul.allow_tf32 = False  # compare in exact fp32: adapter and merged weights round differently under TF32
    torch.backends.cudnn.allow_tf32 = False
    model.eval()
    with torch.no_grad():
        before = [v.float().cpu() for chunk in chunk_positions([len(p.moves) for p in check], args.max_sequences)
                  for v in position_logprobs(model, [check[i].prompt for i in chunk],
                                             [check[i].completions for i in chunk], encoder.pad)]
    greedy_before = [greedy_move(model, encoder, p.prompt) for p in check]
    merged = model.merge_and_unload(safe_merge=True)
    merged.config.use_cache = True  # training disabled the KV cache; the benchmark's generate() wants it
    merged.save_pretrained(final, safe_serialization=True)
    (final / "rl_run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    del merged, model
    policy = BM.Policy("e1_fen_move", str(final), args.tokenizer_path, args.device)  # what the benchmark loads
    worst, legal_agree, greedy_agree, near_ties = 0.0, 0, 0, 0
    with torch.no_grad():
        after = [v.float().cpu() for chunk in chunk_positions([len(p.moves) for p in check], args.max_sequences)
                 for v in position_logprobs(policy.model, [check[i].prompt for i in chunk],
                                            [check[i].completions for i in chunk], encoder.pad)]
    for p, b, a, g in zip(check, before, after, greedy_before):
        worst = max(worst, float((b - a).abs().max()))
        board = chess.Board(p.fen)
        chosen = policy.choose_legal(board)[0]
        if chosen == p.moves[int(b.argmax())]:
            legal_agree += 1
        elif float(b.max() - b[p.moves.index(chosen)]) < 1e-3:
            legal_agree += 1
            near_ties += 1
        move, info = policy.choose_greedy(board, random.Random(0))
        greedy_agree += (move == g) if info["source"] == "greedy" else (g not in p.moves)
    report = {"positions": len(check), "max_abs_logprob_diff": worst, "choose_legal_agrees": legal_agree,
              "choose_legal_near_ties": near_ties, "choose_greedy_agrees": greedy_agree}
    print(json.dumps({"merge_check": report}), flush=True)
    (final / "merge_check.json").write_text(json.dumps(report, indent=2) + "\n")
    if worst > 2e-3 or legal_agree != len(check) or greedy_agree < len(check) - 1:  # logprob diff is the strict test
        raise RuntimeError(f"merged model does not reproduce the trained policy: {report}")
    (final / "TRAINING_COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    print(f"Saved and verified merged model {final}", flush=True)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default=str(ROOT / "ckpt/gemma3-270m/e1_fen_move"))
    parser.add_argument("--tokenizer-path", default=str(ROOT / "data/gemma3_270m/tokenizer"))
    parser.add_argument("--pool-dir", type=Path, default=ROOT / "data/gemma3_270m_rl/pool_e1_games_r1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "ckpt/gemma3-270m-rl/e1_onpolicy_r1_lr1e-4")
    parser.add_argument("--exclude-pgns", default=str(ROOT / "logs/g3_270m/bench/*/pgn/*.pgn"))
    parser.add_argument("--steps", type=int, default=12500)
    parser.add_argument("--positions-per-step", type=int, default=32)
    parser.add_argument("--max-sequences", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--uniform-mix", type=float, default=0.05)
    parser.add_argument("--wdl-weight", type=float, default=0.5)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-positions", type=int, default=0, help="smoke tests only: truncate each split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda", help="cpu only for the gate job's smoke run")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("a CUDA GPU is required; use rl_train_e1.slurm")
    torch.backends.cuda.matmul.allow_tf32 = True  # fp32 weights and optimizer; TF32 matmuls for speed
    torch.backends.cudnn.allow_tf32 = True
    t0 = time.time()

    encoder = BM.Policy.__new__(BM.Policy)  # bench.py's encoder without loading a second model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    encoder.tok = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    encoder.experiment, encoder.chess_vocab = "e1_fen_move", False
    encoder.newline = encoder.tok("\n", add_special_tokens=False)["input_ids"]
    encoder.bos, encoder.eos, encoder.pad = 2, 1, 0
    fast = FastEncoder(encoder)

    excluded, pgn_hashes = benchmark_positions(args.exclude_pgns)
    manifest, data, dropped = load_pool(args.pool_dir, fast, args.wdl_weight, excluded)
    if args.max_positions:
        data = {k: v[:args.max_positions] for k, v in data.items()}
    print(f"Pool {args.pool_dir}: {len(data['train'])} train / {len(data['validation'])} validation positions "
          f"after dropping {dropped} that occur in {len(pgn_hashes)} benchmark PGNs ({len(excluded)} positions); "
          f"{sum(len(p.moves) for p in data['train']) / len(data['train']):.1f} legal moves each; "
          f"loaded in {time.time() - t0:.0f} s", flush=True)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if (output / "TRAINING_COMPLETE").exists():
        print("already complete", flush=True)
        return
    run_config = {"run_version": RUN_VERSION, "model": str(Path(args.model_path).resolve()),
                  "tokenizer": str(Path(args.tokenizer_path).resolve()), "pool_version": manifest["pool_version"],
                  "pool_train_sha256": manifest["sha256"]["train"],
                  "pool_validation_sha256": manifest["sha256"]["validation"],
                  "excluded_benchmark_pgns_sha256": hashlib.sha256(json.dumps(pgn_hashes, sort_keys=True).encode()).hexdigest(),
                  "dropped_benchmark_positions": dropped, "max_positions": args.max_positions,
                  **{k: getattr(args, k) for k in ("steps", "positions_per_step", "temperature", "uniform_mix",
                                                    "wdl_weight", "lora_rank", "lr", "warmup_steps", "min_lr_ratio",
                                                    "max_grad_norm", "seed")}}
    (output / "excluded_benchmark_pgns.json").write_text(json.dumps(pgn_hashes, indent=1) + "\n")
    saved = sorted(p for p in output.glob("step_*") if (p / "state.pt").exists())
    resume = saved[-1] if saved else None
    state = torch.load(resume / "state.pt", map_location="cpu", weights_only=False) if resume else None
    if state and state["run_config"] != run_config:
        raise RuntimeError("resume checkpoint has different model, pool or training settings")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.float32, attn_implementation="sdpa",
                                                 local_files_only=True)
    if model.config.vocab_size != len(encoder.tok):
        raise RuntimeError("model vocabulary does not match the e1 tokenizer")
    if resume:
        model = PeftModel.from_pretrained(model, resume / "adapter", is_trainable=True)
        print(f"Loaded adapter {resume}", flush=True)
    else:
        model = get_peft_model(model, LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.0,
                                                 bias="none", task_type=TaskType.CAUSAL_LM, target_modules=LORA_TARGETS))
    model.config.use_cache = False
    model.to(args.device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable or any(p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError("expected fp32 base and fp32 trainable adapter parameters")
    print(f"Trainable parameters: {sum(p.numel() for p in trainable) / 1e6:.2f} M (LoRA r{args.lora_rank})", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, RL.lr_lambda(args.warmup_steps, args.steps, args.min_lr_ratio))
    sampler = RL.PoolSampler(len(data["train"]), rng, state["sampler"] if state else None)
    if state:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        rng.setstate(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    start = state["step"] if state else 0
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)
    cache, train = {}, data["train"]
    if start == 0:
        # a fresh LoRA adapter (B = 0) must leave the model unchanged; same batch for both, since fp32 rounding
        # differs between batch sizes by more than the tolerance
        probe = data["validation"][:16]
        batch = ([p.prompt for p in probe], [p.completions for p in probe], encoder.pad)
        with torch.no_grad():
            values = position_logprobs(model, *batch)
            with model.disable_adapter():
                reference = position_logprobs(model, *batch)
        if max(float((v.float() - r.float()).abs().max()) for v, r in zip(values, reference)) > 1e-5:
            raise RuntimeError("fresh adapter changes the model's log-probs")
        evaluate(model, encoder, data["validation"], cache, args, 0, output)

    model.train()
    with (output / "train_log.jsonl").open("a", encoding="utf-8") as log:
        for step in range(start + 1, args.steps + 1):
            batch = [sampler.next() for _ in range(args.positions_per_step)]
            fill_reference(model, train, batch, cache, "train", encoder.pad, args.max_sequences)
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
                save_checkpoint(output, step, model, optimizer, scheduler, rng, sampler, run_config)
                print("Stop signal received; saved checkpoint", flush=True)
                return
            if step % args.eval_every == 0 or step == args.steps:
                evaluate(model, encoder, data["validation"], cache, args, step, output)
            if step % args.save_every == 0 or step == args.steps:
                save_checkpoint(output, step, model, optimizer, scheduler, rng, sampler, run_config)
    save_final(output, model, encoder, run_config, data["validation"], args)
    (output / "TRAINING_COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")


if __name__ == "__main__":
    main()
