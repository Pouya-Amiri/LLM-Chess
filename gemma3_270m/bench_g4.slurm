#!/bin/bash
# Gemma 4 E2B e1 (EXP=g4_e1_fen_move) on 4 GPUs: bench.py spreads its 17 workers (one per level) over the visible
# GPUs, 4-5 model copies of 13.8 GB each per GPU. Otherwise identical to bench.slurm (same protocol, same games).
# Full Stockfish benchmark (protocol gemma3-270m-bench-v3) for one experiment and decoding mode.
#   sbatch --export=ALL,EXP=e1_fen_move,DECODING=legal gemma3_270m/bench.slurm
# Optional: MODEL_DIR (default ckpt/gemma3-270m/$EXP; must contain TRAINING_COMPLETE) and TAG (run-name prefix,
# default $EXP), e.g. MODEL_DIR=ckpt/gemma3-270m-rl/e4_mate_r1/final,TAG=e4mate for a merged RL model.
# 17 worker processes (one per UCI_Elo level), each with its own Stockfish (1 thread, own core)
# and its own fp32 model copy on the single GPU. A 2-game check on the GPU runs first.
#SBATCH --job-name=g3s_bench
#SBATCH --output=logs/g3_270m/bench_%x_%j.out
#SBATCH --error=logs/g3_270m/bench_%x_%j.err
#SBATCH --time=1-00:00:00
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=40
#SBATCH --mem=320G
#SBATCH --partition=gpu-a100-80g,gpu-h100-80g
set -eo pipefail
source env.sh
set -u
NGPU=$(nvidia-smi -L | wc -l)
[[ "$NGPU" -eq 4 ]] || { echo "FAIL: Slurm gave $NGPU GPU(s), this job needs 4" >&2; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # 17 workers share one GPU; avoids cache fragmentation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
EXP="${EXP:?set EXP}"; DECODING="${DECODING:?set DECODING}"
MODEL_DIR="${MODEL_DIR:-ckpt/gemma3-270m/$EXP}"; TAG="${TAG:-$EXP}"
TOKENIZER_DIR="${TOKENIZER_DIR:-data/gemma3_270m/tokenizer}"  # Gemma 4 e1: data/gemma4_e1/tokenizer
OUT=logs/g3_270m/bench/${TAG}_${DECODING}_${SLURM_JOB_ID}
if [[ "$EXP" == e0_instruct_zeroshot ]]; then
    test -f "$MODEL_DIR/REVISION.txt"  # an untrained downloaded model: its pinned hub revision instead of a training marker
elif [[ "$EXP" == e0_pgn_continuation ]]; then
    test -f "$MODEL_DIR/model.safetensors" && sha256sum "$MODEL_DIR/model.safetensors"  # untrained model: record its hash
else
    test -f "$MODEL_DIR/TRAINING_COMPLETE"
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "=== in-job check: 2 games at UCI_Elo 1320"
python -u gemma3_270m/bench.py --experiment "$EXP" --decoding "$DECODING" --model-dir "$MODEL_DIR" --tokenizer-dir "$TOKENIZER_DIR" --elos 1320 \
    --normal-games 2 --paired-games 0 --workers 1 --out "$OUT/precheck"
echo "=== full benchmark"
# WORKERS (optional, default bench.py's 17 = one per level): fewer model copies on the GPU for larger models (17 copies
# of a 4.7 GB model do not fit); levels then run in waves, the games themselves are unchanged
python -u gemma3_270m/bench.py --experiment "$EXP" --decoding "$DECODING" --model-dir "$MODEL_DIR" --tokenizer-dir "$TOKENIZER_DIR" --out "$OUT" ${WORKERS:+--workers $WORKERS}
