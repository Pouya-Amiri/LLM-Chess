#!/bin/bash
# CPU gate before the e4 benchmark: bench.py's Policy vs the finished e4 model on held-out rows.
#SBATCH --job-name=c_e4_bench
#SBATCH --output=logs/g3_270m/check_e4_bench_%j.out
#SBATCH --error=logs/g3_270m/check_e4_bench_%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
python -u gemma3_270m/check_e4_bench.py 300
