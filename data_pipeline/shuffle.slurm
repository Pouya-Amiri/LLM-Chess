#!/bin/bash
#SBATCH --job-name=stream_shuffle
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=05-00:00:00
#SBATCH --partition=batch
#SBATCH --output=logs/stream_%j.out

source env.sh

ulimit -n 2048

python data_pipeline/shuffle.py
