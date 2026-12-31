#!/bin/bash
# CPU self-test of the Gemma 4 e1 pipeline (selftest_cpu.py). The GPU smoke test depends on it (afterok).
#SBATCH --job-name=g4e1_selftest
#SBATCH --output=logs/g4e1/selftest_cpu_%j.out
#SBATCH --error=logs/g4e1/selftest_cpu_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
python -u gemma4_e1/selftest_cpu.py
