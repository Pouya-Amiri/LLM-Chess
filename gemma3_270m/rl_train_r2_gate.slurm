#!/bin/bash
# CPU gate before the GPU run of RL round 2: reward self-tests, then rl_train_r2.py end to end on 64 positions per split
# of the real pool (all pool checks, init check, 4 steps, per-stratum eval, merge + merge verification); a resume from
# step 2 must reproduce steps 3-4 exactly.
#SBATCH --job-name=c_rlr2
#SBATCH --output=logs/g3_270m/rl_r2_gate_%j.out
#SBATCH --error=logs/g3_270m/rl_r2_gate_%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
python -u gemma3_270m/mate_reward.py
python -u gemma3_270m/reward_r2.py
OUT=ckpt/gemma3-270m-rl/_r2_gate_${SLURM_JOB_ID}
ARGS=(--device cpu --pool-dir "$POOL_DIR" --output-dir "$OUT" --max-positions 64 --steps 4 --positions-per-step 8
      --warmup-steps 1 --save-every 2 --eval-every 2 --log-every 1 --greedy-rows 32 --max-sequences 256)
python -u gemma3_270m/rl_train_r2.py "${ARGS[@]}"
test -f "$OUT/final/TRAINING_COMPLETE" && test -f "$OUT/TRAINING_COMPLETE"
cp "$OUT/train_log.jsonl" "$OUT/train_log.first.jsonl"
rm -rf "$OUT/step_000004" "$OUT/final" "$OUT/TRAINING_COMPLETE"
python -u gemma3_270m/rl_train_r2.py "${ARGS[@]}"
python - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
first = [json.loads(l) for l in open(f"{out}/train_log.first.jsonl")]
both = [json.loads(l) for l in open(f"{out}/train_log.jsonl")]
a = {r["step"]: r["loss"] for r in first if r["step"] >= 3}
b = {r["step"]: r["loss"] for r in both[len(first):]}
print("first run steps 3-4:", a, "resumed:", b)
assert sorted(b) == [3, 4] and all(abs(a[s] - b[s]) < 1e-6 for s in (3, 4)), "resume does not reproduce steps 3-4"
v = [json.loads(l)["summary"] for l in open(f"{out}/validation.jsonl")]
groups = sorted(k for k in v[0] if ":" in k)
print("validation groups:", groups)
missing = {"stratum:mistake", "stratum:ordinary", "stratum:endings", "class:tb", "class:other"} - set(groups)
assert not missing, f"validation lacks {missing}"
print("merge check:", json.load(open(f"{out}/final/merge_check.json")))
print("RL R2 GATE PASSED")
PY
