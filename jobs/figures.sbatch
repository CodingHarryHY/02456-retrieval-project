#!/bin/bash
#SBATCH --job-name=dpr_figures
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8GB
#SBATCH --time=01:00:00
#SBATCH --account=project_tanel_alumae
#SBATCH --output=logs/figures_%j.out
#SBATCH --error=logs/figures_%j.err
set -e
for ds in ${DATASETS:-fiqa squad}; do python -m src.visualization.figures dataset=$ds; done
