#!/bin/bash
# Audit the tokenized FineWeb-Edu windows (index_nl.py) -> data/fineweb_edu/windows512_dedup/NL_AUDIT_OK.json
#SBATCH --job-name=aud_nl
#SBATCH --output=logs/g3_mix/index_nl_%j.out
#SBATCH --error=logs/g3_mix/index_nl_%j.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
python -u gemma3_270m_mix/index_nl.py
