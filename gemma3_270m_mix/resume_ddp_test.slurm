#!/bin/bash
# 2-rank (gloo, CPU) resume test of the mix trainer with per-rank batch digests (MIX_BATCH_LOG): after a resume from
# step 4, every rank must train on exactly the micro-batches of the uninterrupted run's steps 5-8.
#SBATCH --job-name=rs_mix
#SBATCH --output=logs/g3_mix/resume_ddp_test_%j.out
#SBATCH --error=logs/g3_mix/resume_ddp_test_%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
D=tmp/mix_resume_${SLURM_JOB_ID}; rm -rf $D; mkdir -p $D
ARGS=(--device cpu --global-batch 32 --micro-batch 16 --nl-per-step 2 --max-steps 8 --eval-steps 1000 --save-steps 4
      --save-total-limit 5 --logging-steps 1 --eval-rows 16 --nl-eval-windows 4 --workers 2 --report-to none)
MIX_BATCH_LOG=$D/full torchrun --nproc_per_node=2 gemma3_270m_mix/_cpu_test_wrapper.py --output-dir $D/full --no-resume "${ARGS[@]}"
mkdir -p $D/resumed; cp -al $D/full/checkpoint-4 $D/resumed/checkpoint-4; cp $D/full/run_config.json $D/resumed/
MIX_BATCH_LOG=$D/resumed torchrun --nproc_per_node=2 gemma3_270m_mix/_cpu_test_wrapper.py --output-dir $D/resumed --resume "${ARGS[@]}"
python - $D <<'PY'
import json, sys
d = sys.argv[1]
bad = 0
for r in (0, 1):
    full = [json.loads(l)["digest"] for l in open(f"{d}/full.rank{r}")]
    res = [json.loads(l)["digest"] for l in open(f"{d}/resumed.rank{r}")]
    ok = res == full[4:8]
    print(f"rank {r}: full {len(full)} micro-batches, resumed {len(res)}; resumed == full[4:8]: {ok}")
    if not ok:
        bad += 1
        print("  full    ", full)
        print("  resumed ", res)
        print("  resumed batches found at full positions:", [full.index(x) if x in full else None for x in res])
import glob
for f in sorted(glob.glob(f"{d}/*.params.rank*")):
    print(f.split("/")[-1], open(f).read().strip())
for r in (0, 1):
    full = [json.loads(l)["loss"] for l in open(f"{d}/full.rank{r}")]
    res = [json.loads(l)["loss"] for l in open(f"{d}/resumed.rank{r}")]
    print(f"rank {r} losses full[4:8] {full[4:8]}")
    print(f"rank {r} losses resumed  {res}")
    if any(abs(a[k] - b[k]) > 1e-4 for a, b in zip(full[4:8], res) for k in a):
        bad += 1
        print(f"rank {r}: resumed losses differ from the uninterrupted run")
a = {h["step"]: h["loss"] for h in json.load(open(f"{d}/full/checkpoint-8/trainer_state.json"))["log_history"] if "loss" in h}
b = {h["step"]: h["loss"] for h in json.load(open(f"{d}/resumed/checkpoint-8/trainer_state.json"))["log_history"] if "loss" in h}
print("losses steps 5-8 full", [a[s] for s in range(5, 9)], "resumed", [b[s] for s in range(5, 9)])
print("DDP RESUME TEST " + ("PASSED" if not bad else "FAILED"))
sys.exit(1 if bad else 0)
PY
