#!/bin/bash
# Mate-aware RL (rl_train_mate.py) on one GPU, A100 or H100 (whichever is free first). Resumes from the newest
# step_* checkpoint; USR1 300 s before the limit makes it save and exit. Writes <OUTPUT_DIR>/final + TRAINING_COMPLETE.
#SBATCH --job-name=rl_mate
#SBATCH --output=logs/g3_270m/rl_mate_%j.out
#SBATCH --error=logs/g3_270m/rl_mate_%j.err
#SBATCH --time=1-00:00:00
#SBATCH --signal=USR1@300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=gpu-a100-80g,gpu-h100-80g
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
srun python -u gemma3_270m/rl_train_mate.py --pool-dir "$POOL_DIR" --output-dir "$OUTPUT_DIR"
