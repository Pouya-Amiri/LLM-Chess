#!/bin/bash
# The whole chess + NL mix run: document hashes -> tokenize (53 files) -> audit -> CPU self-test -> 2-GPU smoke test -> 5 chained
# 5-day training jobs. Requires the download (download_nl.py, login node) to have finished.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
test -f data/fineweb_edu/raw/MANIFEST.json
mkdir -p logs/g3_mix
HASH=$(sbatch --parsable --array=0-51,99 --export=ALL,EXTRA=--hash-only gemma3_270m_mix/tokenize_nl.slurm)
TOK=$(sbatch --parsable --dependency=afterok:$HASH --array=0-51,99 gemma3_270m_mix/tokenize_nl.slurm)
AUD=$(sbatch --parsable --dependency=afterok:$TOK gemma3_270m_mix/index_nl.slurm)
ST=$(sbatch --parsable --dependency=afterok:$AUD gemma3_270m_mix/selftest_cpu.slurm)
SM=$(sbatch --parsable --dependency=afterok:$ST gemma3_270m_mix/smoke_test.slurm)
prev=$(sbatch --parsable --dependency=afterok:$SM gemma3_270m_mix/train.slurm)
jobs="$prev"
for i in 2 3 4 5; do prev=$(sbatch --parsable --dependency=afterany:$prev gemma3_270m_mix/train.slurm); jobs="$jobs $prev"; done
echo "hash $HASH | tokenize $TOK | audit $AUD | selftest $ST | smoke $SM | train $jobs" | tee -a logs/g3_mix/submitted_jobs.txt
