# Gemma 4 E2B trained like e1 (FEN → best move)

Same data, text, split, order, loss span and recipe as the 270M e1 model (`gemma3_270m/`):
522,356,394 positions, `<bos><fen>\n{fen}\n<best_move>\n{uci}<eos>` with the loss from `<best_move>`, global
batch 256, AdamW LR 5e-5 cosine to 0 with 2% warmup, weight decay 0.01, clip 1.0, one epoch, fp32 master weights
under bf16 autocast, eval of `eval_loss` / `eval_move_nll` / `eval_move_exact` on the same 10,000 validation rows.
Base model: `models/gemma-4-e2b` (pretrained, not instruct), on 4 × A100 (DDP).

| | |
|---|---|
| code | `gemma4_e1/` |
| data / tokenizer | `data/gemma4_e1/` (`e1_fen_move/`, `tokenizer/`) |
| checkpoints / final model | `ckpt/gemma4-e2b-e1/` (`TRAINING_COMPLETE` when done) |
| logs | `logs/g4e1/` |
| format version | `gemma4-e2b-e1-v1` |

## Data (`build_data.py`)

e1's own pipeline code (`gemma3_270m/build_data.py`: row validation, encoding, writing, index, audit) with Gemma 4's
tokenizer plus the same 69 added tokens in the same order. **Every bucket is checked against e1's audited store before
it is written**: same SHA-256 keys in the same order, same context and move spans, and the same token ids after mapping
e1's added-token ids down by one (Gemma 4's base vocabulary is 262,144, Gemma 3's 262,145; pad/eos/bos 0/1/2 in both).
The audit then checks the whole store against the base corpus (keys and order) and requires row, token and length
totals equal to e1's.

## Trainer (`train.py`)

Model preparation: vision/audio towers removed, the 2.35B-parameter per-layer embedding table frozen and stored in bf16 (bit-exact, asserted),
cross-entropy only at loss positions in recomputed chunks, unused parameters frozen by a dry run. Added for this run:

* the Trainer must average (not sum) the loss over gradient accumulation (startup check, as in e1);
* move metrics: every rank scores its share of the eval rows exactly once, then all-reduce;
* before each 5-day limit all ranks agree (every 50 steps) to save and exit 30 min early; the run is marked complete
  only when the Trainer's last step has been trained;
* resume only from a complete checkpoint (all files for all 4 ranks); `train.slurm` removes incomplete ones first;
* `run_config.json`: a later job refuses to resume with different settings (LR, steps, batch, world size, …).

## Verification

| Layer | What it guarantees |
|---|---|
| `selftest_cpu.slurm` (full bucket 0) | data build = e1 for a whole bucket; tiny-Gemma-4 trainer: selective = stock loss, fp32, frozen bf16 table neutral, chunked CE = unchunked, loss averaged over accumulation, move metric = greedy generation, exact resume, stop-before-limit then resume to completion, incomplete-checkpoint handling, changed settings refused |
| `index_and_audit.slurm` | full audit; totals equal e1's |
| `smoke_test.slurm` (4 GPUs) | micro-batch 64/32/16 search (memory ≤ 88%), resume reproduces losses, bf16 reload reproduces eval loss and move exact, stop-before-limit leaves a complete 4-rank checkpoint and the next run completes. Only then is `logs/g4e1/chosen_micro_batch.txt` written |
| `train.slurm` | refuses without the smoke result; exits at once when complete |

## Run

```bash
bash gemma4_e1/submit.sh   # tokenizer → build (512 tasks) → audit, self-test → smoke → chained 5-day training jobs
```

Needs e1's audited store (`gemma3_270m/`).

## Benchmark

`gemma3_270m/bench.py` supports this model as experiment `g4_e1_fen_move` (`<bos>` prepended, tokenizer
`data/gemma4_e1/tokenizer`, vision and audio towers removed). It runs on 4 GPUs, after a CPU gate:

```bash
G=$(sbatch --parsable gemma3_270m/check_bench_g4.slurm)
sbatch --dependency=afterok:$G --export=ALL,EXP=g4_e1_fen_move,DECODING=legal,MODEL_DIR=ckpt/gemma4-e2b-e1,TAG=g4e1,TOKENIZER_DIR=data/gemma4_e1/tokenizer gemma3_270m/bench_g4.slurm
```
