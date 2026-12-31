#!/bin/bash
# CPU gate before the GPU RL run (the GPU job depends on it with afterok): runs rl_train_e1.py end to end on
# 64 positions per split (full pool loading and checks, init check, 4 training steps, eval, merge + merge
# verification), then deletes the last checkpoint and re-runs to check that resume reproduces steps 3-4.
#SBATCH --job-name=c_rl_e1
#SBATCH --output=logs/g3_270m/rl_e1_gate_%j.out
#SBATCH --error=logs/g3_270m/rl_e1_gate_%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
OUT=ckpt/gemma3-270m-rl/_gate_${SLURM_JOB_ID}
ARGS=(--device cpu --output-dir "$OUT" --max-positions 64 --steps 4 --positions-per-step 4 --warmup-steps 1
      --save-every 2 --eval-every 2 --log-every 1 --max-sequences 256)
python -u gemma3_270m/rl_train_e1.py "${ARGS[@]}"
test -f "$OUT/final/TRAINING_COMPLETE" && test -f "$OUT/TRAINING_COMPLETE"
cp "$OUT/train_log.jsonl" "$OUT/train_log.first.jsonl"
rm -rf "$OUT/step_000004" "$OUT/final" "$OUT/TRAINING_COMPLETE"
python -u gemma3_270m/rl_train_e1.py "${ARGS[@]}"
python - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
first = [json.loads(l) for l in open(f"{out}/train_log.first.jsonl")]
both = [json.loads(l) for l in open(f"{out}/train_log.jsonl")]
resumed = both[len(first):]
a = {r["step"]: r["loss"] for r in first if r["step"] >= 3}
b = {r["step"]: r["loss"] for r in resumed}
print("first run steps 3-4:", a, "resumed:", b)
assert sorted(b) == [3, 4] and all(abs(a[s] - b[s]) < 1e-6 for s in (3, 4)), "resume does not reproduce steps 3-4"
merge = json.load(open(f"{out}/final/merge_check.json"))
print("merge check:", merge)
print("RL E1 GATE PASSED")
PY
