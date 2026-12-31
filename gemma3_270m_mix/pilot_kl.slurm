#!/bin/bash
# Experiment 3 lambda pilot: --nl-loss kl with KL_WEIGHT, 100,000 optimizer steps (cosine schedule over the pilot),
# eval every 10,000 steps (chess move metrics, held-out NL perplexity and KL to the base model). 2 GPUs, A100 or H100.
#   sbatch --export=ALL,KL_WEIGHT=1 gemma3_270m_mix/pilot_kl.slurm
# Resumable: a second submission continues from the newest complete checkpoint; refuses without the KL smoke test.
#SBATCH --job-name=kl_pilot
#SBATCH --output=logs/g3_mix/pilot_kl_%j.out
#SBATCH --error=logs/g3_mix/pilot_kl_%j.err
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --partition=gpu-a100-80g,gpu-h100-80g
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
ulimit -n 8192
NGPU=$(nvidia-smi -L | wc -l)
[[ "$NGPU" -eq 2 ]] || { echo "FAIL: Slurm gave $NGPU GPU(s), this job needs 2" >&2; exit 1; }
CHOSEN=logs/g3_mix/chosen_micro_batch_kl.txt
OUT=ckpt/gemma3-270m/e7_kl_pilot_l${KL_WEIGHT:?set KL_WEIGHT}
[[ -s "$CHOSEN" ]] || { echo "KL smoke test has not passed ($CHOSEN missing); refusing to train" >&2; exit 1; }
if [[ -f "$OUT/TRAINING_COMPLETE" ]]; then echo "pilot already complete"; exit 0; fi
END_ISO=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
export STOP_AT=$(date -d "$END_ISO" +%s)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ARGS=(--nl-loss kl --kl-weight "$KL_WEIGHT" --max-steps 100000 --eval-steps 10000 --save-steps 5000)
mkdir -p "$OUT"
python gemma3_270m_mix/train.py --output-dir "$OUT" --clean-incomplete 2 "${ARGS[@]}"
torchrun --nproc_per_node=2 gemma3_270m_mix/train.py --micro-batch "$(cat "$CHOSEN")" --output-dir "$OUT" "${ARGS[@]}"
