# Learning chess without losing language

Training on chess alone (e1) destroys the model's language ability. Two ways to prevent that, both trained on
exactly e1's chess batches (same data, order, recipe) with e1's tokenizer:

| Experiment | Added to every step | Status |
|---|---|---|
| Text mix (`train.slurm`) | the ordinary language-modelling loss on 28 × 512 tokens of FineWeb-Edu (49.5% of all tokens) | full epoch |
| KL penalty (`pilot_kl.slurm`, `train_kl.slurm`) | λ · KL(original model ‖ trained model) on the same text | three pilots of 100,000 steps; a full run at λ = 1 was started and stopped at about 5.6% |

## Results

Language benchmarks are 0-shot (`nl_eval/`). Perplexity is on 2,000 held-out FineWeb-Edu windows.

| | Chance | Gemma 3 270M | e1 (chess only) | Text mix |
|---|---:|---:|---:|---:|
| Chess Elo, move scoring | | — | 1613 | 1402 |
| Chess Elo, move scoring + draw avoidance | | — | 1676 | 1474 |
| HellaSwag | 25% | 41.4% | 26.2% | 40.5% |
| PIQA | 50% | 68.8% | 51.5% | 66.9% |
| ARC-Easy | 25% | 57.1% | 25.1% | 53.3% |
| ARC-Challenge | 25% | 28.0% | 25.3% | 27.4% |
| WinoGrande | 50% | 53.7% | 51.2% | 52.9% |
| LAMBADA | 0% | 43.3% | 0.0% | 36.3% |
| Held-out perplexity | | 40.0 | 3.4 × 10¹² | 26.0 |

KL pilots at step 100,000 (not benchmarked in games):

| λ | Best-move exact match | Held-out perplexity | KL to the original model |
|---:|---:|---:|---:|
| 0.1 | 29.79% | 37.48 | 0.175 |
| 1 | 27.58% | 37.16 | 0.087 |
| 10 | 21.47% | 37.47 | 0.062 |

**Known issue.** The starting state on GPU was not reproducible between launches: at step 0 the λ = 0.1 pilot had
KL ≈ 0, but the λ = 1 and λ = 10 pilots and the mix run had KL 0.77. The cause was not found. Training removes the difference within
about 20,000 steps. `train.py --expect-start-kl-below` stops a run that starts in the wrong state.

## Run

```bash
python gemma3_270m_mix/download_nl.py    # FineWeb-Edu: 52 training files + 1 held-out file, 105 GB, hashes checked
bash gemma3_270m_mix/submit.sh           # hash documents → tokenize → audit → self-test → 2-GPU smoke test → chained training jobs
sbatch gemma3_270m_mix/nl_reference.slurm                               # held-out loss of the original model and e1
```

The KL runs need their own smoke test first (`smoke_test.slurm`; see its header). Then
`sbatch --export=ALL,KL_WEIGHT=1 gemma3_270m_mix/pilot_kl.slurm`. `train_kl.slurm` starts from a saved starting model,
`models/gemma-3-270m-e1init`: e1's initial model, built once on CPU by `build_start_model.py` and checked by its hash.

The text is deduplicated across files. FineWeb-Edu is only deduplicated within each crawl: 14.1% of the training documents
repeated an earlier one, and 19.9% of the held-out documents occurred in training.

The finished mix model has e1's format, so it is benchmarked like e1: gate `check_bench_model.slurm`, then
`EXP=e1_fen_move`, `MODEL_DIR=ckpt/gemma3-270m/e6_e1_nl_mix` and `TAG=e6mix`.
