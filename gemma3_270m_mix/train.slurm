#!/bin/bash
# Full run on 2 GPUs (A100 or H100), as chained 5-day jobs (submit.sh queues them with afterany). Each job:
#   refuses to start unless the GPU smoke test passed; exits at once if the run is complete; removes incomplete
#   checkpoints and resumes from the newest complete one; saves and exits 30 min before its time limit.
#SBATCH --job-name=mix_train
#SBATCH --output=logs/g3_mix/train_%j.out
#SBATCH --error=logs/g3_mix/train_%j.err
#SBATCH --time=5-00:00:00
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
CHOSEN=logs/g3_mix/chosen_micro_batch.txt
OUT=ckpt/gemma3-270m/e6_e1_nl_mix
[[ -s "$CHOSEN" ]] || { echo "smoke test has not passed ($CHOSEN missing); refusing to train" >&2; exit 1; }
if [[ -f "$OUT/TRAINING_COMPLETE" ]]; then echo "training already complete; nothing to do"; exit 0; fi
END_ISO=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
export STOP_AT=$(date -d "$END_ISO" +%s)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "job ends $END_ISO; micro-batch $(cat "$CHOSEN") chess rows per GPU"
mkdir -p "$OUT"
python gemma3_270m_mix/train.py --output-dir "$OUT" --clean-incomplete 2
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv -l 60 \
    >> "logs/g3_mix/train_${SLURM_JOB_ID}_gpu.csv" &
torchrun --nproc_per_node=2 gemma3_270m_mix/train.py --micro-batch "$(cat "$CHOSEN")" --output-dir "$OUT"
