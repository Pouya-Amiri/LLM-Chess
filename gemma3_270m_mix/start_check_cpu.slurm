#!/bin/bash
# Before the experiment-3 full run (CPU): two launches of train.py from the fixed starting model with the full run's
# settings (KL, lambda 1) but 2 tiny steps: both must verify the starting-model fingerprint, pass the step-0 KL guard,
# and log identical step-0 evaluations.
#SBATCH --job-name=kl_start
#SBATCH --output=logs/g3_mix/start_check_cpu_%j.out
#SBATCH --error=logs/g3_mix/start_check_cpu_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16
for run in a b; do
    O=tmp/kl_start_${SLURM_JOB_ID}_$run; rm -rf $O
    python -u gemma3_270m_mix/train.py --device cpu --output-dir $O --model-path models/gemma-3-270m-e1init \
        --nl-loss kl --kl-weight 1 --expect-start-kl-below 1e-3 --global-batch 32 --micro-batch 16 --nl-per-step 2 \
        --max-steps 2 --eval-steps 1000 --save-steps 1000 --logging-steps 1 --eval-rows 16 --nl-eval-windows 8 \
        --workers 0 --report-to none 2>&1 | tee $O.log | grep -E "Starting model verified|eval_move_nll|Training complete|Error"
done
python - <<'PY'
import glob
logs = sorted(glob.glob("tmp/kl_start_*_[ab].log"))[-2:]
first = [[l for l in open(f) if "'eval_move_nll'" in l][0] for f in logs]
ok = len(first) == 2 and first[0] == first[1] and all("Starting model verified" in open(f).read() for f in logs)
print("step-0 evaluations:", *first, sep="\n  ")
print("START CHECK " + ("PASSED" if ok else "FAILED"))
raise SystemExit(0 if ok else 1)
PY
