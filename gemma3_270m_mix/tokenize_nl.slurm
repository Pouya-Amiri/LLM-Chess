#!/bin/bash
# Tokenize FineWeb-Edu files for the mix run: array index i = training file i; index 99 = the held-out file.
#   sbatch --array=0-51,99 --export=ALL,EXTRA=--hash-only gemma3_270m_mix/tokenize_nl.slurm   # first pass, all files
#   sbatch --array=0-51,99 gemma3_270m_mix/tokenize_nl.slurm                                 # second pass
#SBATCH --job-name=tok_nl
#SBATCH --output=logs/g3_mix/tokenize_%A_%a.out
#SBATCH --error=logs/g3_mix/tokenize_%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
I=$SLURM_ARRAY_TASK_ID; [[ $I == 99 ]] && I=-1
python -u gemma3_270m_mix/tokenize_nl.py --index "$I" ${EXTRA:-}
