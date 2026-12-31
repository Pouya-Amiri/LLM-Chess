#!/bin/bash
# Standard NL benchmarks (lm-evaluation-harness 0.4.13, 0-shot) for one model, CPU, fp32, offline.
#   sbatch --export=ALL,NAME=base,MODEL=models/gemma-3-270m[,LIMIT=10] nl_eval/run_lm_eval.slurm
# Environment: lmeval_env (venv layered on chess_env; chess_env itself unchanged). Datasets pre-downloaded to
# data/hf_lmeval on the login node; the job runs with HF offline flags, so nothing is fetched at run time.
#SBATCH --job-name=nl_eval
#SBATCH --output=logs/nl_eval/%x_%j.out
#SBATCH --error=logs/nl_eval/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HOME=$PWD/data/hf_lmeval HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=32 TOKENIZERS_PARALLELISM=false
TASKS=hellaswag,piqa,arc_easy,arc_challenge,winogrande,lambada_openai
OUT=logs/nl_eval/results/${NAME}${LIMIT:+_limit$LIMIT}
lmeval_env/bin/lm_eval --model hf \
    --model_args pretrained=$MODEL,dtype=float32,add_bos_token=True \
    --tasks $TASKS --num_fewshot 0 --device cpu --batch_size 16 --seed 1234 \
    ${LIMIT:+--limit $LIMIT} --output_path "$OUT" --log_samples
