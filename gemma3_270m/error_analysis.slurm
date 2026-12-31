#!/bin/bash
# Move-quality analysis of one finished benchmark run (CPU): RUN=logs/g3_270m/bench/<run>
#SBATCH --job-name=ea
#SBATCH --output=logs/g3_270m/error_analysis_%x_%j.out
#SBATCH --error=logs/g3_270m/error_analysis_%x_%j.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export OMP_NUM_THREADS=1
RUN="${RUN:?set RUN}"
test -f "$RUN/summary.json"
python -u gemma3_270m/error_analysis.py --run "$RUN" --nodes 200000 --workers 32
