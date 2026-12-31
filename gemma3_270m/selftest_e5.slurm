#!/bin/bash
# CPU gate before the e5 build: selftest_e5.py (real builder on bucket 0, model surgery, loss).
#SBATCH --job-name=c_e5
#SBATCH --output=logs/g3_270m/selftest_e5_%j.out
#SBATCH --error=logs/g3_270m/selftest_e5_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
python -u gemma3_270m/selftest_e5.py
