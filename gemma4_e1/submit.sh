#!/bin/bash
# Queue the whole Gemma 4 e1 pipeline with dependencies:
#   CPU self-test ─┐
#   tokenizer → build (512 tasks, 3 attempts each) → index + audit ─┴→ GPU smoke test → N chained 5-day training jobs
# afterok up to the first training job; afterany between training jobs (resume after the time limit or a crash).
#   bash gemma4_e1/submit.sh 6
set -euo pipefail
N="${1:-6}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs/g4e1/build
S=$(sbatch --parsable gemma4_e1/selftest_cpu.slurm)
P=$(sbatch --parsable gemma4_e1/prepare_tokenizer.slurm)
B=$(sbatch --parsable --dependency=afterok:$P gemma4_e1/build_data.slurm)
A=$(sbatch --parsable --dependency=afterok:$B gemma4_e1/index_and_audit.slurm)
M=$(sbatch --parsable --dependency=afterok:$A:$S gemma4_e1/smoke_test.slurm)
prev=$(sbatch --parsable --dependency=afterok:$M gemma4_e1/train.slurm)
line="selftest $S | tokenizer $P | build $B | audit $A | smoke $M | train $prev"
for _ in $(seq 2 "$N"); do
    prev=$(sbatch --parsable --dependency=afterany:$prev gemma4_e1/train.slurm)
    line="$line $prev"
done
echo "$line" | tee logs/g4e1/submitted_jobs.txt
