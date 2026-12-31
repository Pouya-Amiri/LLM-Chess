#!/bin/bash
# bench_selftest.py alone (CPU): run after any bench.py change, before benchmarks use it.
#SBATCH --job-name=st_bench
#SBATCH --output=logs/g3_270m/bench_selftest_%j.out
#SBATCH --error=logs/g3_270m/bench_selftest_%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
sha256sum gemma3_270m/bench.py
python -u gemma3_270m/bench_selftest.py
