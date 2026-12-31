#!/bin/bash
#SBATCH --job-name=opening_balance
#SBATCH --output=logs/opening_balance_%j.out
#SBATCH --error=logs/opening_balance_%j.err
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=batch
#SBATCH --mem=2G

set -euo pipefail

source env.sh

PROJECT_DIR=$PWD
STOCKFISH_BIN="$PROJECT_DIR/Stockfish/src/stockfish"
OPENING_SUITE="$PROJECT_DIR/benchmarks/openings_v1.tsv"

cd "$PROJECT_DIR"
mkdir -p logs benchmarks
test -x "$STOCKFISH_BIN"
test -f "$OPENING_SUITE"
test -f benchmarks/audit_opening_balance.py

export PYTHONUNBUFFERED=1

srun python -u benchmarks/audit_opening_balance.py \
    --stockfish-path "$STOCKFISH_BIN" \
    --opening-suite "$OPENING_SUITE" \
    --nodes 5000000 \
    --threads 1 \
    --hash-mb 512 \
    --json-output benchmarks/openings_v1_balance.json \
    --markdown-output benchmarks/openings_v1_balance.md
