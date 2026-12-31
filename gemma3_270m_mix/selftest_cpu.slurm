#!/bin/bash
# CPU self-test of the mix trainer (selftest_cpu.py: sampler, loss, end-to-end run on the real data with resume)
#SBATCH --job-name=st_mix
#SBATCH --output=logs/g3_mix/selftest_cpu_%j.out
#SBATCH --error=logs/g3_mix/selftest_cpu_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16
python -u gemma3_270m_mix/selftest_cpu.py
