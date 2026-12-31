# Teaching small language models to play chess

Code for the master's thesis of Pouya Amiri. Gemma language models are fine-tuned on Stockfish-annotated positions
from [ChessBench](https://github.com/google-deepmind/searchless_chess) and then play full games against Stockfish at
calibrated strength levels. The repository covers data preparation, training, reinforcement learning, benchmarking,
error analysis, and experiments on keeping the model's language ability.

Trained weights: [PouyaAmiri/gemma-chess](https://huggingface.co/PouyaAmiri/gemma-chess) on Hugging Face.

## Results

Joint Elo against Stockfish `UCI_Elo` 1320–3190 (17 levels × 100 games, 120 s + 1 s), with bootstrap 95% intervals.
*Move scoring* scores every legal move with the model and plays the best one. *Draw avoidance* also avoids drawing
moves when ahead in material. *Greedy* is free text generation. In the scripts these are `DECODING=legal`, `legalnodraw`
and `greedy`.

| Model | What it predicts | Move scoring | Move scoring + draw avoidance | Greedy |
|---|---|---:|---:|---:|
| 270M e1 | FEN → move, Gemma tokenizer | 1613 (1587–1640) | 1676 (1644–1709) | 1524 (1499–1552) |
| 270M e2 | FEN → top moves with values → move | 1573 (1544–1600) | — | 1535 (1507–1560) |
| 270M e3 | FEN → move → next FEN | 1536 (1507–1567) | — | 1416 (1385–1443) |
| 270M e4 | FEN → move, 2,074-token chess vocabulary | 1809 (1780–1837) | 1947 (1915–1977) | 1796 (1766–1824) |
| **270M e5** | FEN + move → value of the move | 1977 (1947–2006) | **2081** (2050–2112) | — |
| e1 + RL on its own games | as e1 | 1619 (1592–1648) | — | 1571 (1542–1598) |
| e4 + mate-aware RL | as e4 | 1962 (1930–1996) | 2000 (1972–2030) | 1945 (1914–1977) |
| e4 + mate-aware RL + round 2 | as e4 | — | 1989 (1958–2021) | — |
| e1 + web text | as e1, half of the training tokens are web text | 1402 (1372–1432) | 1474 (1446–1505) | 1332 (1301–1358) |
| Gemma 4 E2B e1 | as e1 | pending | pending | pending |

Without chess training, the 270M models score nothing: the instruct model prompted with the board, and the base and
instruct models continuing a PGN record, scored 0 of 1,700 points in every run except one draw.

All games, scores per level and move-quality statistics of these runs are in [results/](results/README.md).

Training on chess alone destroys the model's language ability; mixing in web text keeps most of it at a cost of about
200 Elo. See [gemma3_270m_mix/](gemma3_270m_mix/README.md).

## Repository layout

| Path | Contents |
|---|---|
| [data_pipeline/](data_pipeline/) | ChessBench download, conversion to Parquet, bucketing by position, lookup table of best moves |
| [shared/](shared/) | Position format, train/validation split and base corpus; benchmark core; RL reward and position pools |
| [benchmarks/](benchmarks/) | The 40 fixed openings and their Stockfish balance check |
| [gemma3_270m/](gemma3_270m/README.md) | **Main experiments:** e1–e5, reinforcement learning, the benchmark, error analysis |
| [gemma3_270m_mix/](gemma3_270m_mix/README.md) | Keeping language: web text and KL penalty |
| [gemma4_e1/](gemma4_e1/README.md) | Gemma 4 E2B trained like e1 |
| [nl_eval/](nl_eval/) | Language benchmarks |
| [results/](results/README.md) | All benchmark games (PGN), Elo summaries and move-quality statistics |
| [DATA.md](DATA.md) | Exact versions and licences of all external data, models and code |

## Setup

Needs Linux, Python 3.10, Slurm, and NVIDIA A100/H100 GPUs for training. Run everything from the repository root.

```bash
python3.10 -m venv chess_env && source chess_env/bin/activate
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
# only for nl_eval/: a second environment on top of the first
python -m venv --system-site-packages lmeval_env && lmeval_env/bin/pip install -r requirements-lmeval.txt

# ChessBench code (move list, .bag reader) and Stockfish, at the versions used
git clone https://github.com/google-deepmind/searchless_chess
git -C searchless_chess checkout 90ae0e6b121673fc3079aaeffa047580bb600c0a
git clone https://github.com/official-stockfish/Stockfish
git -C Stockfish checkout 21b0974f8d1603e695aaa8148ba7fcd28bc47704
make -C Stockfish/src -j build

# base model (accept the Gemma terms on Hugging Face first); the others are in DATA.md
hf download google/gemma-3-270m --revision 9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1 --local-dir models/gemma-3-270m

# Slurm does not create log folders
mkdir -p logs/g3_270m/{build,build_e5,games_e1,games_rl,special_moves} logs/g3_mix logs/g4e1/build logs/nl_eval
```

Two things depend on the cluster: [env.sh](env.sh), which every job sources to activate the environment, and the `#SBATCH`
lines (partitions, GPU types), written for Aalto University's Triton. Always submit from the repository root.
RL with endgames also needs Syzygy tables: the 3-piece files in `syzygy3/` and the 3–5-piece files in `syzygy345/`.

## Reproducing the experiments

1. **Data** (CPU; the position buckets alone take 743 GB). Submit each step when the previous one has finished:

   ```bash
   pip install -r searchless_chess/requirements.txt   # for reading the .bag files; a separate environment is safer
   sbatch data_pipeline/download.slurm       # ChessBench → train/
   sbatch data_pipeline/reshard.slurm        # → train_sharded/ (Parquet)
   sbatch data_pipeline/shuffle.slurm        # → buckets/by_fen/ (512 buckets by position)
   sbatch data_pipeline/build_lookup.slurm   # → buckets/lookup/ (one row per position: top moves, values, best move)
   sbatch shared/corpus_prepare_tokenizer.slurm
   sbatch shared/corpus_tokenize.slurm       # → data/base_corpus/, with the train/validation split
   sbatch shared/corpus_index_and_audit.slurm
   ```

2. **Training e1–e4:** `bash gemma3_270m/submit_all.sh` queues tokenizer, data build, audit, GPU smoke tests and
   training. Training refuses to start unless the audit and the smoke test passed.
3. **Benchmark:** `sbatch --export=ALL,EXP=e1_fen_move,DECODING=legal gemma3_270m/bench.slurm`. Results go to
   `logs/g3_270m/bench/<run>/summary.json`.
4. **e5, RL and analyses:** see [gemma3_270m/README.md](gemma3_270m/README.md). **Text experiments:**
   [gemma3_270m_mix/README.md](gemma3_270m_mix/README.md). **Gemma 4:** [gemma4_e1/README.md](gemma4_e1/README.md).
5. **Language benchmarks:** `sbatch --export=ALL,NAME=base,MODEL=models/gemma-3-270m nl_eval/run_lm_eval.slurm`. The job runs
   offline, so download the task data to `data/hf_lmeval` first.

To use the trained weights instead of training, download a model and mark it as complete for the benchmark script:

```bash
hf download PouyaAmiri/gemma-chess --include "270m-e5/*" --local-dir weights
touch weights/270m-e5/TRAINING_COMPLETE
sbatch --export=ALL,EXP=e5_fen_action_value,DECODING=legalnodraw,MODEL_DIR=weights/270m-e5 gemma3_270m/bench.slurm
```

e1–e3 also need their tokenizer: add `TOKENIZER_DIR=weights/270m-e1`.

## Licence

Code: MIT, see [LICENSE](LICENSE). Data and models keep their own licences, listed in [DATA.md](DATA.md). The 270M
weights are derivatives of Gemma 3 and subject to the Gemma Terms of Use; the Gemma 4 weights are under Apache 2.0.
