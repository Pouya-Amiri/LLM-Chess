#!/bin/bash
# GPU gate before the long run (2 GPUs, A100 or H100). Every stage must pass; only then is
# logs/g3_mix/chosen_micro_batch.txt written, which train.slurm requires.
#   A. micro-batch search 128 (+14 NL) / 64 (+7 NL, accumulation 2) chess rows per GPU, 100 steps each;
#      take the first with rank-0 peak reserved memory <= 88% of the GPU; prints the epoch length it implies
#   B. resume: 80 uninterrupted steps vs a restart from the step-40 checkpoint; every rank must train on the same
#      micro-batches (per-rank digests) with the same losses (bf16 tolerance)
#   C. reload: the step-80 checkpoint, loaded in bf16, reproduces the logged chess and NL evaluation; bench.py plays it
#   D. time limit: a run told its time is up saves a complete 2-rank checkpoint at step 10 and marks nothing
#      complete; the next run resumes it and completes (TRAINING_COMPLETE + final model + tokenizer)
#SBATCH --job-name=mix_smoke
#SBATCH --output=logs/g3_mix/smoke_%j.out
#SBATCH --error=logs/g3_mix/smoke_%j.err
#SBATCH --time=06:00:00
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
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# VARIANT (optional): e.g. VARIANT=kl MIX_EXTRA="--nl-loss kl --kl-weight 1" for experiment 3; default: experiment 2
VARIANT="${VARIANT:-}"; MIX_EXTRA="${MIX_EXTRA:-}"
CHOSEN=logs/g3_mix/chosen_micro_batch${VARIANT:+_$VARIANT}.txt
SMOKE=ckpt/gemma3-270m/e6_e1_nl_mix_smoke${VARIANT:+_$VARIANT}
REPORT=logs/g3_mix/smoke_${SLURM_JOB_ID}
rm -f "$CHOSEN"; rm -rf "$SMOKE"; mkdir -p "$SMOKE" "$REPORT"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv -l 10 > "$REPORT/gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
TRAIN="torchrun --nproc_per_node=2 gemma3_270m_mix/train.py --report-to none --logging-steps 10 $MIX_EXTRA"
echo "variant '${VARIANT}': extra trainer arguments '$MIX_EXTRA'"

echo "=== A. micro-batch search"
MB=""
for TRY in 128 64; do
    if $TRAIN --output-dir "$SMOKE/mb$TRY" --no-resume --micro-batch "$TRY" --max-steps 100 \
              --eval-steps 1000000 --save-steps 1000000 --summary-json "$REPORT/mb$TRY.json" \
       && python gemma3_270m_mix/smoke_check.py memory "$REPORT/mb$TRY.json" 0.88; then
        MB=$TRY; break
    fi
    echo "micro-batch $TRY rejected"
done
rm -rf "$SMOKE"/mb*
[[ -n "$MB" ]] || { echo "FAIL: no micro-batch fits"; exit 1; }

echo "=== B. resume test (micro-batch $MB)"
MIX_BATCH_LOG=$REPORT/batches_full $TRAIN --output-dir "$SMOKE/full" --no-resume --micro-batch "$MB" --max-steps 80 --eval-steps 80 --save-steps 40 --save-total-limit 3
mkdir -p "$SMOKE/resumed"
cp -al "$SMOKE/full/checkpoint-40" "$SMOKE/resumed/checkpoint-40"
cp "$SMOKE/full/run_config.json" "$SMOKE/resumed/run_config.json"
MIX_BATCH_LOG=$REPORT/batches_resumed $TRAIN --output-dir "$SMOKE/resumed" --resume --micro-batch "$MB" --max-steps 80 --eval-steps 80 --save-steps 40 --save-total-limit 3
python gemma3_270m_mix/smoke_check.py resume "$SMOKE/full" "$SMOKE/resumed" 40 80 "$REPORT/batches_full" "$REPORT/batches_resumed" 2

echo "=== C. reload test"
python gemma3_270m_mix/smoke_check.py reload "$SMOKE/full/checkpoint-80"

echo "=== D. stop before the time limit, then resume to completion"
STOP_AT=$(date +%s) MIX_STOP_CHECK_EVERY=10 $TRAIN --output-dir "$SMOKE/stop" --no-resume --micro-batch "$MB" \
    --max-steps 40 --eval-steps 1000000 --save-steps 20 --save-total-limit 3
python gemma3_270m_mix/smoke_check.py stopped "$SMOKE/stop" 10 2
python gemma3_270m_mix/train.py --output-dir "$SMOKE/stop" --clean-incomplete 2 $MIX_EXTRA
$TRAIN --output-dir "$SMOKE/stop" --resume --micro-batch "$MB" --max-steps 40 --eval-steps 1000000 --save-steps 20 --save-total-limit 3
python gemma3_270m_mix/smoke_check.py complete "$SMOKE/stop" 40

cp "$SMOKE/full/checkpoint-80/trainer_state.json" "$REPORT/trainer_state_full.json"
rm -rf "$SMOKE"
echo "$MB" > "$CHOSEN"
echo "ALL SMOKE STAGES PASSED: micro-batch $MB per GPU written to $CHOSEN"
