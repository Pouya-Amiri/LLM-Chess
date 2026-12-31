#!/bin/bash
# GPU gate for one experiment (EXP=...). Every stage must pass; only then is
# logs/g3_270m/<EXP>_chosen_micro_batch.txt written, which train.slurm requires.
#   A. micro-batch search 256/128/64 (global batch stays 256 via accumulation), 200 steps each,
#      peak reserved memory <= 88% of the GPU; startup checks run every time
#   B. resume: 80 uninterrupted steps vs a restart from the step-40 checkpoint
#   C. reload: the step-80 checkpoint, loaded in bf16, reproduces the logged eval loss and move exact match
#SBATCH --job-name=g3s_smoke
#SBATCH --output=logs/g3_270m/smoke_%x_%j.out
#SBATCH --error=logs/g3_270m/smoke_%x_%j.err
#SBATCH --time=02:00:00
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
SMOKE=ckpt/gemma3-270m-smoke/$EXP
REPORT=logs/g3_270m/smoke_${EXP}_${SLURM_JOB_ID}
rm -f "$CHOSEN"; rm -rf "$SMOKE"; mkdir -p "$SMOKE" "$REPORT"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 10 > "$REPORT/gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
TRAIN="python -u gemma3_270m/train.py --experiment $EXP --report-to none --logging-steps 10"

echo "=== A. micro-batch search ($EXP)"
MB=""
for TRY in 256 128 64; do
    if $TRAIN --output-dir "$SMOKE/mb$TRY" --no-resume --micro-batch "$TRY" --max-steps 200 \
              --eval-steps 1000000 --save-steps 1000000 --summary-json "$REPORT/mb$TRY.json" \
       && python gemma3_270m/smoke_check.py memory "$REPORT/mb$TRY.json" 0.88; then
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
$TRAIN --output-dir "$SMOKE/resumed" --resume --micro-batch "$MB" --max-steps 80 --eval-steps 80 --save-steps 40 --save-total-limit 3
python gemma3_270m/smoke_check.py resume "$SMOKE/full" "$SMOKE/resumed" 40 80

echo "=== C. reload test"
python gemma3_270m/smoke_check.py reload "$EXP" "$SMOKE/full/checkpoint-80"

cp "$SMOKE/full/checkpoint-80/trainer_state.json" "$REPORT/trainer_state_full.json"
rm -rf "$SMOKE"
echo "$MB" > "$CHOSEN"
echo "ALL SMOKE STAGES PASSED for $EXP: micro-batch $MB"
