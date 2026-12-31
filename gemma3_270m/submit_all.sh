#!/bin/bash
# Queue everything with dependencies:
#   tokenizer -> build (512-task array) -> index+audit (4 tasks, one per experiment)
#   -> per experiment: GPU smoke gate (after its own audit task) -> N chained 5-day training jobs
# Training jobs refuse to run unless their experiment's smoke test passed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs/g3_270m/build
declare -A JOBS=([e1_fen_move]=3 [e2_fen_k_moves]=4 [e3_fen_move_next_fen]=5 [e4_fen_move_chess_vocab]=3)
EXPS=(e1_fen_move e2_fen_k_moves e3_fen_move_next_fen e4_fen_move_chess_vocab)
# BUILD_ARRAY (e.g. "22,24,219") rebuilds only those buckets; finished buckets are skipped anyway.
if [[ -f data/gemma3_270m/tokenizer/tokenizer.json && -f data/gemma3_270m/format.json ]]; then
    P=existing
    B=$(sbatch --parsable ${BUILD_ARRAY:+--array=$BUILD_ARRAY} gemma3_270m/build.slurm)
else
    P=$(sbatch --parsable gemma3_270m/prepare_tokenizer.slurm)
    B=$(sbatch --parsable --dependency=afterok:$P ${BUILD_ARRAY:+--array=$BUILD_ARRAY} gemma3_270m/build.slurm)
fi
A=$(sbatch --parsable --dependency=afterok:$B gemma3_270m/index_and_audit.slurm)
echo "tokenizer $P | build $B | audit $A"
for i in "${!EXPS[@]}"; do
    EXP=${EXPS[$i]}
    S=$(sbatch --parsable --job-name="s_${EXP:0:2}" --export=ALL,EXP=$EXP --dependency=afterok:${A}_$i gemma3_270m/smoke_test.slurm)
    prev=$(sbatch --parsable --job-name="t_${EXP:0:2}" --export=ALL,EXP=$EXP --dependency=afterok:$S gemma3_270m/train.slurm)
    line="$EXP: smoke $S | train $prev"
    for _ in $(seq 2 "${JOBS[$EXP]}"); do
        prev=$(sbatch --parsable --job-name="t_${EXP:0:2}" --export=ALL,EXP=$EXP --dependency=afterany:$prev gemma3_270m/train.slurm)
        line="$line $prev"
    done
    echo "$line"
done
