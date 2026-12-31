#!/bin/bash
# One experiment (EXP=...) on one GPU; chained 5-day jobs resume the latest checkpoint.
#SBATCH --job-name=g3s_train
#SBATCH --output=logs/g3_270m/train_%x_%j.out
#SBATCH --error=logs/g3_270m/train_%x_%j.err
#SBATCH --time=5-00:00:00
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --partition=gpu-a100-80g
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
ulimit -n 8192
EXP="${EXP:?set EXP}"
CHOSEN=logs/g3_270m/${EXP}_chosen_micro_batch.txt
OUT=ckpt/gemma3-270m/$EXP
[[ -s "$CHOSEN" ]] || { echo "smoke test for $EXP has not passed; refusing to train" >&2; exit 1; }
[[ -f "$OUT/TRAINING_COMPLETE" ]] && { echo "$EXP already complete"; exit 0; }
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 60 \
    >> "logs/g3_270m/train_${EXP}_${SLURM_JOB_ID}_gpu.csv" &
python -u gemma3_270m/train.py --experiment "$EXP" --micro-batch "$(cat "$CHOSEN")" --output-dir "$OUT"
date -Iseconds > "$OUT/TRAINING_COMPLETE"
