#!/bin/bash
#SBATCH --job-name=lookup_chess
#SBATCH --array=0-511
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --partition=batch
#SBATCH --output=logs/lookup_%a.out

source env.sh

ulimit -n 2048

python data_pipeline/build_lookup.py $SLURM_ARRAY_TASK_ID
