#!/bin/bash
# GPU gate before the long run (4 x A100). Every stage must pass; only then is
# logs/g4e1/chosen_micro_batch.txt written, which train.slurm requires.
#   A. micro-batch search 64/32/16 per GPU (global batch stays 256 via accumulation), 100 steps each;
#      take the largest with rank-0 peak reserved memory <= 88% of the GPU (all startup checks run each time)
#   B. resume: 80 uninterrupted steps vs a restart from the step-40 checkpoint
#   C. reload: the step-80 checkpoint, loaded in bf16, reproduces the logged eval loss and move exact match
#   D. time limit: a run told its time is up saves a complete 4-rank checkpoint at step 10 and marks
#      nothing complete; the next run resumes it and completes (TRAINING_COMPLETE + final model)
#SBATCH --job-name=g4e1_smoke
#SBATCH --output=logs/g4e1/smoke_%j.out
#SBATCH --error=logs/g4e1/smoke_%j.err
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=a100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --partition=gpu-a100-80g
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
ulimit -n 8192
CHOSEN=logs/g4e1/chosen_micro_batch.txt
SMOKE=ckpt/gemma4-e2b-e1-smoke
REPORT=logs/g4e1/smoke_${SLURM_JOB_ID}
rm -f "$CHOSEN"; rm -rf "$SMOKE"; mkdir -p "$SMOKE" "$REPORT"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv -l 10 > "$REPORT/gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
TRAIN="torchrun --nproc_per_node=4 gemma4_e1/train.py --report-to none --logging-steps 10"

echo "=== A. micro-batch search"
MB=""
for TRY in 64 32 16; do
    if $TRAIN --output-dir "$SMOKE/mb$TRY" --no-resume --micro-batch "$TRY" --max-steps 100 \
              --eval-steps 1000000 --save-steps 1000000 --summary-json "$REPORT/mb$TRY.json" \
       && python gemma4_e1/smoke_check.py memory "$REPORT/mb$TRY.json" 0.88; then
        MB=$TRY; break
    fi
    echo "micro-batch $TRY rejected"
done
rm -rf "$SMOKE"/mb*
[[ -n "$MB" ]] || { echo "FAIL: no micro-batch fits"; exit 1; }

echo "=== B. resume test (micro-batch $MB)"
$TRAIN --output-dir "$SMOKE/full" --no-resume --micro-batch "$MB" --max-steps 80 --eval-steps 80 --save-steps 40 --save-total-limit 3
mkdir -p "$SMOKE/resumed"
cp -al "$SMOKE/full/checkpoint-40" "$SMOKE/resumed/checkpoint-40"
cp "$SMOKE/full/run_config.json" "$SMOKE/resumed/run_config.json"
$TRAIN --output-dir "$SMOKE/resumed" --resume --micro-batch "$MB" --max-steps 80 --eval-steps 80 --save-steps 40 --save-total-limit 3
python gemma4_e1/smoke_check.py resume "$SMOKE/full" "$SMOKE/resumed" 40 80

echo "=== C. reload test"
python gemma4_e1/smoke_check.py reload "$SMOKE/full/checkpoint-80" data/gemma4_e1

echo "=== D. stop before the time limit, then resume to completion"
STOP_AT=$(date +%s) G4E1_STOP_CHECK_EVERY=10 $TRAIN --output-dir "$SMOKE/stop" --no-resume --micro-batch "$MB" \
    --max-steps 40 --eval-steps 1000000 --save-steps 20 --save-total-limit 3
python gemma4_e1/smoke_check.py stopped "$SMOKE/stop" 10
python gemma4_e1/train.py --output-dir "$SMOKE/stop" --clean-incomplete 4
$TRAIN --output-dir "$SMOKE/stop" --resume --micro-batch "$MB" --max-steps 40 --eval-steps 1000000 --save-steps 20 --save-total-limit 3
python gemma4_e1/smoke_check.py complete "$SMOKE/stop" 40

cp "$SMOKE/full/checkpoint-80/trainer_state.json" "$REPORT/trainer_state_full.json"
rm -rf "$SMOKE"
echo "$MB" > "$CHOSEN"
echo "ALL SMOKE STAGES PASSED: micro-batch $MB per GPU written to $CHOSEN"
