#!/bin/bash
# RL round 2 on e4 + mate-aware RL, the whole chain with afterok dependencies:
# own games (64 x 125, CPU) -> pool (CPU) -> CPU pipeline gate -> RL (1 GPU) -> post-training gate (CPU)
# -> benchmarks legal + draw avoidance and legal (1 GPU each) -> error analyses (CPU).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
START=ckpt/gemma3-270m-rl/e4_mate_r1/final
GAMES=data/gemma3_270m_rl/e4mate_games_r2
POOL=data/gemma3_270m_rl/pool_e4mate_r2
OUT=ckpt/gemma3-270m-rl/e4_r2
PLAYER="Gemma 3 270M e4mate"
test -f $START/TRAINING_COMPLETE
for d in $GAMES $POOL $OUT; do [[ ! -e $d ]] || { echo "$d exists; refusing to overwrite" >&2; exit 1; }; done
mkdir -p logs/g3_270m/games_rl
G=$(sbatch --parsable --array=0-63 --job-name=g_r2 \
    --export=ALL,EXP=e4_fen_move_chess_vocab,DECODING=legalnodraw,PLAYER="$PLAYER",GAMES_DIR=$GAMES,MODEL_DIR=$START,EXTRA_ARGS="--elo-max 2600 --seed 20261107" \
    gemma3_270m/play_games_rl.slurm)
P=$(sbatch --parsable --dependency=afterok:$G --export=ALL,GAMES_DIR=$GAMES,PLAYER="$PLAYER",POOL_DIR=$POOL gemma3_270m/pool_r2.slurm)
C=$(sbatch --parsable --dependency=afterok:$P --export=ALL,POOL_DIR=$POOL gemma3_270m/rl_train_r2_gate.slurm)
T=$(sbatch --parsable --dependency=afterok:$C --export=ALL,POOL_DIR=$POOL,OUTPUT_DIR=$OUT gemma3_270m/rl_train_r2.slurm)
Q=$(sbatch --parsable --dependency=afterok:$T --export=ALL,POOL_DIR=$POOL,OUTPUT_DIR=$OUT gemma3_270m/eval_r2_gate.slurm)
line="games $G -> pool $P -> CPU gate $C -> RL $T -> post-gate $Q"
for DEC in legalnodraw legal; do
    B=$(sbatch --parsable --partition=gpu-a100-80g,gpu-h100-80g --gpus=1 --job-name=b_e4r2_$DEC --dependency=afterok:$Q \
        --export=ALL,EXP=e4_fen_move_chess_vocab,DECODING=$DEC,MODEL_DIR=$OUT/final,TAG=e4r2 gemma3_270m/bench.slurm)
    E=$(sbatch --parsable --job-name=ea_e4r2_$DEC --dependency=afterok:$B --export=ALL,RUN=logs/g3_270m/bench/e4r2_${DEC}_$B gemma3_270m/error_analysis.slurm)
    line="$line -> bench $DEC $B (EA $E)"
done
echo "$line" | tee -a logs/g3_270m/e4r2_jobs.txt
