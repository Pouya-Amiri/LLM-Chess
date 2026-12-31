#!/bin/bash
# Full run, as chained 5-day jobs (submit.sh queues them with afterany). Each job:
#   * refuses to start unless the GPU smoke test passed; exits at once if the run is complete;
#   * removes incomplete checkpoints (e.g. from a crash during a save) and resumes from the newest complete one
#     (model, optimizer, scheduler, RNG, sample position);
#   * tells train.py its Slurm end time, so all ranks save and exit together 30 min before the limit.
#SBATCH --job-name=g4e1_train
#SBATCH --output=logs/g4e1/train_%j.out
#SBATCH --error=logs/g4e1/train_%j.err
#SBATCH --time=5-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --partition=gpu-a100-80g,gpu-h100-80g
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
ulimit -n 8192
NGPU=$(nvidia-smi -L | wc -l)
[[ "$NGPU" -eq 4 ]] || { echo "FAIL: Slurm gave $NGPU GPU(s), this job needs 4" >&2; exit 1; }
CHOSEN=logs/g4e1/chosen_micro_batch.txt
OUT=ckpt/gemma4-e2b-e1
[[ -s "$CHOSEN" ]] || { echo "smoke test has not passed ($CHOSEN missing); refusing to train" >&2; exit 1; }
if [[ -f "$OUT/TRAINING_COMPLETE" ]]; then echo "training already complete; nothing to do"; exit 0; fi
END_ISO=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
export STOP_AT=$(date -d "$END_ISO" +%s)
echo "job ends $END_ISO; micro-batch $(cat "$CHOSEN") per GPU"
mkdir -p "$OUT"
python gemma4_e1/train.py --output-dir "$OUT" --clean-incomplete 4
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv -l 60 \
    >> "logs/g4e1/train_${SLURM_JOB_ID}_gpu.csv" &
torchrun --nproc_per_node=4 gemma4_e1/train.py --micro-batch "$(cat "$CHOSEN")" --output-dir "$OUT"
