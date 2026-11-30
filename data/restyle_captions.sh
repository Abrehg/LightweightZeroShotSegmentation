#!/bin/bash
#SBATCH --job-name=restyle
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/restyle-slurm-%j.out
#SBATCH --error=logs/restyle-slurm-%j.err
#SBATCH --mail-type=fail

# Applies the short caption style to captions written in the old long style (CPU only, no model). See data/restyle_captions.py.
#   sbatch data/restyle_captions.sh                       # shard 0 (SHARD=0), val and train
#   sbatch --export=ALL,SHARD=3 data/restyle_captions.sh
# Tunables (env): SHARD, DATASET (sa1b|sav), SPLITS, SEG_DIR, PROJECT_DIR, VENV_NAME. Safe to run twice; the original is kept as <split>.approved_style.json.gz.
set -euo pipefail
SEG_DIR=${SEG_DIR:-/gpfs/u/home/ZSIS/ZSISsrtk/scratch/segmentation}
PROJECT_DIR=${PROJECT_DIR:-/gpfs/u/home/ZSIS/ZSISsrtk/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="/gpfs/u/home/ZSIS/ZSISsrtk/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
cd "$PROJECT_DIR"
DIR="$SEG_DIR/captioned/${DATASET:-sa1b}/$(printf 'shard_%02d' "${SHARD:-0}")"
echo "=== $(date) restyling $DIR ==="
python data/restyle_captions.py --dst-dir "$DIR" --splits "${SPLITS:-val,train}"
echo "=== $(date) done ==="
