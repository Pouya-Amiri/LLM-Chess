#!/bin/bash
#SBATCH --job-name=global_reshard
#SBATCH --output=logs/reshard_full.out
#SBATCH --error=logs/reshard_full.err
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=96:00:00
#SBATCH --partition=batch

# Load environment
source env.sh

# Pass the number of CPUs to the script
PYTHONPATH=. python data_pipeline/reshard.py --cpus 16
