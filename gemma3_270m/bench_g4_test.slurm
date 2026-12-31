#!/bin/bash
# Short real test of the Gemma 4 benchmark on 4 GPUs (a copy of an intermediate checkpoint): all 17 workers / levels,
# two games each (the schedule needs an even count), through bench.py's full pipeline (17 model copies spread over 4 GPUs, games, aggregation).
#SBATCH --job-name=t_g4bench
#SBATCH --output=logs/g3_270m/bench_g4_test_%j.out
#SBATCH --error=logs/g3_270m/bench_g4_test_%j.err
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=40
#SBATCH --mem=320G
#SBATCH --partition=gpu-a100-80g,gpu-h100-80g
set -eo pipefail
source env.sh
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
NGPU=$(nvidia-smi -L | wc -l); [[ "$NGPU" -eq 4 ]] || { echo "FAIL: got $NGPU GPUs" >&2; exit 1; }
nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv -l 20 > logs/g3_270m/bench_g4_test_${SLURM_JOB_ID}_gpu.csv &
SMI=$!; trap 'kill $SMI 2>/dev/null || true' EXIT
OUT=tmp/bench_g4_test_${SLURM_JOB_ID}
python -u gemma3_270m/bench.py --experiment g4_e1_fen_move --decoding legal --model-dir tmp/g4_gate_test_ckpt \
    --tokenizer-dir data/gemma4_e1/tokenizer --normal-games 2 --paired-games 0 --out "$OUT"
python - "$OUT" <<'PY'
import json, sys
s = json.load(open(f"{sys.argv[1]}/summary.json"))
print("levels", len(s["levels"]), "games", sum(l["games"] for l in s["levels"]), "model moves", s["model_moves"],
      "fallbacks", s["model_random_fallbacks"], "joint Elo", s["joint_elo"])
assert len(s["levels"]) == 17 and sum(l["games"] for l in s["levels"]) == 34
print("G4 BENCH TEST PASSED")
PY
sort -t, -k3 -n logs/g3_270m/bench_g4_test_${SLURM_JOB_ID}_gpu.csv | tail -4
