#!/bin/bash
# Index + full audit (keys/order vs the base corpus) + totals equal to e1's + sample decode.
#SBATCH --job-name=g4e1_audit
#SBATCH --output=logs/g4e1/audit_%j.out
#SBATCH --error=logs/g4e1/audit_%j.err
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -u gemma4_e1/build_data.py --index-and-audit
