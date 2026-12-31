#!/bin/bash
# Index + full leakage/format audit of the e5 store (keys and order checked against the base corpus).
#SBATCH --job-name=b5_audit
#SBATCH --output=logs/g3_270m/audit_e5_%j.out
#SBATCH --error=logs/g3_270m/audit_e5_%j.err
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -u gemma3_270m/build_data_e5.py --index-and-audit
