#!/bin/bash
# Tables + JSON of compare_sft.py (positions of every model + the benchmark games); CPU only.
#SBATCH --job-name=cmp_sft_rep
#SBATCH --output=logs/g3_270m/compare_sft_report_%j.out
#SBATCH --error=logs/g3_270m/compare_sft_report_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
python -u gemma3_270m/compare_sft.py report --out-dir logs/g3_270m/compare_sft
