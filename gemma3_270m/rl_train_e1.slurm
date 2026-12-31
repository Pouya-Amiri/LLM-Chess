#!/bin/bash
# Offline KL-regularised RL for the 270M e1 model (rl_train_e1.py). Resumes from the newest step_* checkpoint;
# a USR1 300 s before the time limit makes it save and exit. Writes <OUTPUT_DIR>/final + TRAINING_COMPLETE.
#   sbatch gemma3_270m/rl_train_e1.slurm
#SBATCH --job-name=rl_e1
#SBATCH --output=logs/g3_270m/rl_e1_%j.out
#SBATCH --error=logs/g3_270m/rl_e1_%j.err
#SBATCH --time=1-12:00:00
#SBATCH --signal=USR1@300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=gpu-a100-80g
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUTPUT_DIR="${OUTPUT_DIR:-ckpt/gemma3-270m-rl/e1_onpolicy_r1_lr1e-4}"
test -f ckpt/gemma3-270m/e1_fen_move/TRAINING_COMPLETE
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
srun python -u gemma3_270m/rl_train_e1.py --output-dir "$OUTPUT_DIR" --lr 1e-4 --warmup-steps 500 ${EXTRA_ARGS:-}
