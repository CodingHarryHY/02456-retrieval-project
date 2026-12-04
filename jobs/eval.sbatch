#!/bin/bash
#SBATCH --job-name=dpr_eval
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=25GB
#SBATCH --time=01:00:00
#SBATCH --account=project_tanel_alumae
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
set -e
for ds in ${DATASETS:-fiqa squad}; do python -m src.evaluation.evaluate dataset=$ds; done
