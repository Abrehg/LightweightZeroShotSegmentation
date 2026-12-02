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
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
cd "$PROJECT_DIR"
DIR="$SEG_DIR/captioned/${DATASET:-sa1b}/$(printf 'shard_%02d' "${SHARD:-0}")"
echo "=== $(date) restyling $DIR ==="
python data/restyle_captions.py --dst-dir "$DIR" --splits "${SPLITS:-val,train}"
echo "=== $(date) done ==="
