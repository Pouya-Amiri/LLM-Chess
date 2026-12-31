#!/bin/bash
#SBATCH --job-name=chess_data_dl
#SBATCH --output=logs/dl_%A_%a.out
#SBATCH --error=logs/dl_%A_%a.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=04:00:00
#SBATCH --array=0-2147%50

set -e

# 1. Create directory structure (only the first task does this)
if [ $SLURM_ARRAY_TASK_ID -eq 0 ]; then
    mkdir -p test train logs
    
    # Download root files
    wget -nc https://storage.googleapis.com/searchless_chess/data/eco_openings.pgn
    wget -nc https://storage.googleapis.com/searchless_chess/data/puzzles.csv
    
    # Download test files
    wget -nc -P test/ https://storage.googleapis.com/searchless_chess/data/test/action_value_data.bag
    wget -nc -P test/ https://storage.googleapis.com/searchless_chess/data/test/behavioral_cloning_data.bag
    wget -nc -P test/ https://storage.googleapis.com/searchless_chess/data/test/state_value_data.bag

    # Download the specific train files that aren't part of the loop
    wget -nc -P train/ https://storage.googleapis.com/searchless_chess/data/train/behavioral_cloning_data.bag
    wget -nc -P train/ https://storage.googleapis.com/searchless_chess/data/train/state_value_data.bag
fi

# 2. Parallel Download for the heavy Training Bags
IDX=$(printf "%05d" $SLURM_ARRAY_TASK_ID)
FILENAME="action_value-$IDX-of-02148_data.bag"

echo "Task $SLURM_ARRAY_TASK_ID: Downloading $FILENAME"

# Download into the train directory
wget -nc -c -P train/ "https://storage.googleapis.com/searchless_chess/data/train/$FILENAME"
