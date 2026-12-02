#!/bin/bash
#SBATCH --job-name=sav-prepare
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/sav-prepare-slurm-%j.out
#SBATCH --error=logs/sav-prepare-slurm-%j.err
#SBATCH --mail-type=end,fail

# Merges the five SA-V worker pools (162 GB, 1.65 M videos) into one seeded random sample and deals it into 30 shards, ready for
# captioning like SA-1B. CPU only; reads each file once, memory stays flat. Runs data/prepare_sav.py; read its header.
# Run data/prep_segmentation.sh first (it unpacks and verifies the SA-V zips).
#
#   sbatch --export=ALL,SAMPLE=100000 data/prepare_sav.sh              # about 100k training videos, all validation videos
#   sbatch --export=ALL,FRACTION=0.05,VAL_FRACTION=0.5 data/prepare_sav.sh
#
# One of SAMPLE or FRACTION is required: how much of SA-V to caption is your call (see the captioning-time estimate in
# CHANGES.md 7f). The same SAMPLE/FRACTION and SEED always select the same videos.
#
# Tunables (env): SAMPLE | FRACTION, VAL_FRACTION, SHARDS, SEED, TOLERATE_TRUNCATED, SEG_DIR, PROJECT_DIR, VENV_NAME.

set -euo pipefail

[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"

if [ -z "${SAMPLE:-}" ] && [ -z "${FRACTION:-}" ]; then
    echo "Error: set SAMPLE (about how many training videos) or FRACTION (0 to 1), e.g. --export=ALL,SAMPLE=100000."; exit 1; fi

ARGS=(--seg-dir "$SEG_DIR" --shards "${SHARDS:-30}" --seed "${SEED:-42}" --val-fraction "${VAL_FRACTION:-1.0}")
[ -n "${SAMPLE:-}" ] && ARGS+=(--sample "$SAMPLE")
[ -n "${FRACTION:-}" ] && ARGS+=(--fraction "$FRACTION")
[ "${TOLERATE_TRUNCATED:-0}" = "1" ] && ARGS+=(--tolerate-truncated)

cd "$PROJECT_DIR"
echo "=== $(date) host=$(hostname) ==="
python data/prepare_sav.py "${ARGS[@]}"
echo "=== $(date) done ==="
