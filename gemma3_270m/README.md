# Gemma 3 270M: five SFT experiments and RL

Pretrained `google/gemma-3-270m` (`models/gemma-3-270m`), one epoch over the same 522,356,394
audited training positions, one A100 per experiment. The five runs share one recipe, so their
differences come only from the target or the vocabulary.

| ID | Format (loss-bearing part in **bold**) | Vocabulary | ~Tokens | Purpose |
|---|---|---|---:|---|
| `e1_fen_move` | `<bos><fen>\n{fen}\n`**`<best_move>\n{uci}<eos>`** | Gemma BPE (262k + 69 added) | 67 | baseline policy |
| `e2_fen_k_moves` | `<bos><fen>\n{fen}\n<k>\n{k}\n`**`<moves>\n{shuffled uci:<ctrlN>,…}\n<best_move>\n{uci}<eos>`** | Gemma BPE | 97 | candidates + values before the decision |
| `e3_fen_move_next_fen` | `<bos><fen>\n{fen}\n`**`<best_move>\n{uci}\n<next_fen>\n{fen after uci}<eos>`** | Gemma BPE | 126 | move + world-model target |
| `e4_fen_move_chess_vocab` | `<bos> <fen> c1…c86 `**`<best_move> MOVE <eos>`** | custom chess vocabulary, 2,074 tokens | 91 | tokenizer ablation vs e1 |
| `e5_fen_action_value` | `<bos> <fen> c1…c86 <action> MOVE `**`<value> <ctrlN> <eos>`** | e4's + 2 markers, 2,076 tokens | 93 | action values: predict a move's win probability instead of the move |

`\n` is a real newline. FENs are the 86-character normalized form (`shared/fen_format.py`).
`{fen after uci}` is computed by python-chess with the source data's en-passant convention, and
normalized identically. The e2 candidate order is the deterministic shuffle of the base corpus.

**Custom vocabulary** (`chess_vocab.py`): `<pad> <eos> <bos> <unk>` (the same ids as Gemma), 5 markers,
one token per FEN character (36), one token per move (the 1,968-move ChessBench action space, in its
order), and 64 bucket tokens (used by e5). Initialization: the special tokens and FEN characters copy
their pretrained Gemma rows; each move token is the mean of the Gemma rows of its characters (how e1
spells the move); markers are the mean row; new rows get 0.3% noise. The transformer body is the
pretrained 270M body, as in e1–e3.

**Action values (e5)** (`chess_vocab_av.py`, `build_data_e5.py`): for every position one move is sampled
deterministically and uniformly from all moves recorded for it in `buckets/by_fen`. The target N is its win
probability in 64 buckets. At play time the model scores every legal move and plays the one with the highest
expected win probability.

## Shared recipe

| | |
|---|---|
| Precision | fp32 master weights + bf16 autocast; all 268–270M parameters trained |
| Batch | 256 sequences per optimizer step (micro-batch × accumulation; the micro-batch is chosen by the smoke test) |
| Optimizer | AdamW (fused), LR 5e-5, cosine to 0, 2% warmup, weight decay 0.01, clip 1.0 |
| Steps | 2,040,455 (one epoch) |
| Loss | mean token cross-entropy over the bold part; vocabulary projection only at those positions, in recomputed 2,048-position chunks |
| Eval | 10,000 validation rows strided over the whole held-out store; at step 0 and every 20,000 steps; reports `eval_loss`, `eval_move_nll` and `eval_move_exact` |
| Checkpoints | every 10,000 steps, last 2 kept, in `ckpt/gemma3-270m/<experiment>/`; resumption restores model, optimizer, scheduler, RNG and sample position |

`eval_move_exact` is the fraction of validation positions where every token of the best move is the
model's arg-max given the true preceding text. It equals what greedy decoding of the move would
produce (verified against `generate()` row by row). It is comparable across e1, e3 and e4, which see
only the FEN before the move. For e2 it is conditioned on the *true* candidate list, which contains
the answer, so it is inflated. A fair e2 comparison needs generation of its own list (the benchmark).

Loss values are **not** comparable across experiments (different targets and vocabularies). Compare
`eval_move_nll` / `eval_move_exact` during training, and benchmark results after it.

## Verification

| Layer | What it guarantees |
|---|---|
| `selftest_cpu.py` | Data, on 3,000-row slices of two real buckets: all four stores hold the base corpus positions in the same order. e2 tokens equal the audited base-corpus tokens plus `<bos>` (an independent check). e1/e3/e4 decode to exactly the expected text, rebuilt from the source rows; e3's next FEN is re-derived with python-chess and the other normalization implementation. Loss starts at the right marker and move spans decode to the best move in 100% of rows. The move table equals ChessBench's. Models: the real 270M has tied embeddings; selective loss = stock loss (e1, e4); the e4 surgery copies the right rows and survives save/reload with identical logits; chunked CE = unchunked; the move metric = greedy generation (12/12 rows, e1 and e4). Tiny e2/e4 models: logged loss = hand-computed mean (no accumulation scaling), eval at step 0, bit-identical resume, identical reload |
| `build_data.py` (every row) | `shared/prepare_data.py` checks plus: python-chess position validity; legality of the best move and every candidate; scalar = vectorized normalization; exact token prefixes of the context and of the text before the move; the move span decodes to the move |
| `--audit` (per experiment) | split of every key; dtypes, offsets, spans; length array; no duplicate positions; **same keys in the same order as the base corpus**; the same split sizes |
| `train.py` startup (every job) | fresh audit; `<bos>`/`<eos>`; vocabulary size consistent across embedding, head, config and cached attributes; embeddings tied; selective loss = stock loss within 2%; every parameter receives a gradient; fp32 weights; Trainer averages the loss over accumulation steps; one epoch covers every row once |
| `smoke_test.slurm` (per experiment, GPU) | micro-batch 256/128/64 within 88% of GPU memory; restarting from a checkpoint reproduces the run; the bf16 reload reproduces the logged eval loss and move exact match. Training refuses to start until this passes |

Bugs caught by these checks before anything was queued: `resize_token_embeddings` leaves stale
`vocab_size` attributes (which the stock loss uses); and the Trainer would have summed rather than
averaged losses over gradient-accumulation steps, because it infers from the forward signature that the
model normalizes its own loss.

## Run

```bash
bash gemma3_270m/submit_all.sh
# tokenizer → build (512 CPU tasks, all four stores) → index+audit (4 tasks)
# → per experiment: GPU smoke gate → chained 5-day training jobs (e1: 3, e2: 4, e3: 5, e4: 3)
```

Jobs that are not needed exit immediately once `TRAINING_COMPLETE` exists. e5 needs e1's positions and `buckets/by_fen`:

```bash
S=$(sbatch --parsable gemma3_270m/selftest_e5.slurm)
B=$(sbatch --parsable --dependency=afterok:$S gemma3_270m/build_e5.slurm)
A=$(sbatch --parsable --dependency=afterok:$B gemma3_270m/audit_e5.slurm)
sbatch --dependency=afterok:$A --export=ALL,EXP=e5_fen_action_value gemma3_270m/smoke_then_train.slurm
```

## Benchmark (`bench.py`, protocol `gemma3-270m-bench-v3`)

1,700 games per run against Stockfish at `UCI_Elo` 1320…3190 (17 levels × 100 games: 20 from the start position
and the 40 openings of `benchmarks/openings_v1.tsv` with both colours), 120 s + 1 s. Games end only by the rules
of chess: a repetition that could merely be claimed does not end a game. The strength is a joint Elo fit over all levels.

| `DECODING` | How a move is chosen |
|---|---|
| `legal` | move scoring: the legal move whose complete text has the highest probability (e5: the highest predicted value) |
| `legalnodraw` | move scoring + draw avoidance: as `legal`, but when ahead in material it avoids moves that lead to a draw |
| `greedy` | greedy: free generation; an illegal answer is replaced by a random legal move and counted |

```bash
sbatch gemma3_270m/bench_selftest_only.slurm                                       # checks of the harness, on e1
sbatch --export=ALL,EXP=e4_fen_move_chess_vocab,DECODING=legal gemma3_270m/bench.slurm
sbatch --export=ALL,RUN=logs/g3_270m/bench/<run> gemma3_270m/error_analysis.slurm  # move quality of a finished run
```

Each `check_bench_*.slurm` is a CPU gate that compares `bench.py` with an independent implementation for one kind of
model. Run it before that model's first benchmark. Untrained baselines use `EXP=e0_instruct_zeroshot` and
`EXP=e0_pgn_continuation` with `MODEL_DIR` pointing at the downloaded model.

## Reinforcement learning

All RL here is offline and KL-regularised: the model plays its own games against Stockfish, Stockfish or endgame
tablebases score every legal move of the sampled positions, and a LoRA policy is trained towards
q(a) ∝ prior(a) · exp(reward(a) / 0.2). Positions that occur in benchmark games are excluded.

| Run | Start | Pool | Scripts |
|---|---|---|---|
| e1 + RL on its own games | e1 | 120,000 positions from e1's games | `play_games_e1`, `pool_e1_games`, `rl_train_e1` |
| e4 + mate-aware RL | e4 | 100,000 positions from e4's games + 12,000 K+Q/K+R endings labelled from Syzygy | `play_games_rl`, `build_pool_mate`, `mate_reward`, `rl_train_mate`, `eval_mate_gate` |
| RL round 2 | e4 + mate-aware RL | its own mistakes labelled with 1M-node searches, ordinary positions, 3–5-piece endings | `submit_r2.sh`: `build_pool_r2`, `reward_r2`, `rl_train_r2`, `eval_r2_gate` |

```bash
# e1 on its own games
P=$(sbatch --parsable --dependency=afterok:$(sbatch --parsable gemma3_270m/play_games_e1.slurm) gemma3_270m/pool_e1_games.slurm)
G=$(sbatch --parsable --dependency=afterok:$P gemma3_270m/rl_train_e1_gate.slurm)
sbatch --dependency=afterok:$G --export=ALL,EXTRA_ARGS="--steps 3750" gemma3_270m/rl_train_e1.slurm

# e4 + mate-aware RL
GAMES=data/gemma3_270m_rl/e4_games_r1; POOL=data/gemma3_270m_rl/pool_e4_mate_r1; OUT=ckpt/gemma3-270m-rl/e4_mate_r1
J=$(sbatch --parsable --array=0-39 --export=ALL,EXP=e4_fen_move_chess_vocab,DECODING=legalnodraw,PLAYER="Gemma 3 270M e4",GAMES_DIR=$GAMES gemma3_270m/play_games_rl.slurm)
J=$(sbatch --parsable --dependency=afterok:$J --export=ALL,GAMES_DIR=$GAMES,PLAYER="Gemma 3 270M e4",POOL_DIR=$POOL gemma3_270m/pool_mate.slurm)
J=$(sbatch --parsable --dependency=afterok:$J --export=ALL,POOL_DIR=$POOL gemma3_270m/rl_train_mate_gate.slurm)
J=$(sbatch --parsable --dependency=afterok:$J --export=ALL,POOL_DIR=$POOL,OUTPUT_DIR=$OUT gemma3_270m/rl_train_mate.slurm)
sbatch --dependency=afterok:$J --export=ALL,POOL_DIR=$POOL,OUTPUT_DIR=$OUT gemma3_270m/eval_mate_gate.slurm

# round 2, from the model above
bash gemma3_270m/submit_r2.sh
```

Benchmark a result with `EXP` set to its base format and `MODEL_DIR=<output>/final`.

## Other analyses

* `compare_sft.py`: why e1, e2 and e3 trail e4, by position and by game. Set the run names in `GAME_RUNS` to your
  own benchmark runs.
* `special_moves.py`: castling, promotion and en passant in the training data and in play.
