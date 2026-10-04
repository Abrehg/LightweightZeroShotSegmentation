#!/bin/bash
#SBATCH --job-name=laion-verify
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --output=laion-verify-slurm-%j.out
#SBATCH --error=laion-verify-slurm-%j.err
#SBATCH --mail-user=surata@rpi.edu
#SBATCH --mail-type=end,fail

# Standalone dataset-only sanity check -- no DDP, no wandb, no GPU, no checkpoint
# I/O. Run this and confirm PASS before spending a real training allocation. See
# data/verify_laion_packed.py for exactly what it checks.

set -euo pipefail

DATA_DIR=${DATA_DIR:-/gpfs/u/scratch/ZSIS/ZSISsrtk/laion}
NUM_SAMPLES=${NUM_SAMPLES:-20000}
VAL_SAMPLES=${VAL_SAMPLES:-2000}
PROJECT_DIR=${PROJECT_DIR:-/gpfs/u/home/ZSIS/ZSISsrtk/barn/img_research}
VENV_NAME=${VENV_NAME:-visEnv}

export PATH="/gpfs/u/home/ZSIS/ZSISsrtk/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
cd "$PROJECT_DIR"

python data/verify_laion_packed.py \
    --data-dir "$DATA_DIR" \
    --num-samples "$NUM_SAMPLES" \
    --val-samples "$VAL_SAMPLES"
