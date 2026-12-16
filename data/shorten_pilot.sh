#!/bin/bash
#SBATCH --job-name=shorten-pilot
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/shorten-pilot-slurm-%j.out
#SBATCH --error=logs/shorten-pilot-slurm-%j.err
#SBATCH --mail-type=end,fail

# Shorten the DAM pilot's sentences into short labels (data/shorten_captions.py, CHANGES.md 7zzzn) with the text model already in scratch, and write the page to label
# them. Offline, one GPU, a few minutes. Read-only for the dataset.
#
#   ./submit.sh data/shorten_pilot.sh
#
# Tunables (env): INPUT (default: the newest review/pilot_dam_*/recaption_dam-name.jsonl), MAKE_REVIEW (default review_dam_short), REVIEW_DIR (default review),
# SHORTEN_LOCAL_DIR (default scratch/models/judge-qwen2.5-7b), LIMIT (first N rows only), PROJECT_DIR, VENV_NAME.

set -euo pipefail

[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SCRATCH=${SCRATCH:-$CLUSTER_HOME/scratch}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export OMP_NUM_THREADS=4
export SHORTEN_LOCAL_DIR=${SHORTEN_LOCAL_DIR:-$SCRATCH/models/judge-qwen2.5-7b}
REVIEW_DIR=${REVIEW_DIR:-$PROJECT_DIR/review}
MAKE_REVIEW=${MAKE_REVIEW:-$PROJECT_DIR/review_dam_short}
INPUT=${INPUT:-$(ls -t "$REVIEW_DIR"/pilot_dam_*/recaption_dam-name.jsonl 2>/dev/null | head -n 1 || true)}

python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "Error: no CUDA device visible to torch."; exit 1; }
if [ -z "$INPUT" ] || [ ! -f "$INPUT" ]; then echo "Error: no DAM pilot output found (INPUT='$INPUT'). Run data/dam_pilot.sh first."; exit 1; fi

cd "$PROJECT_DIR"
mkdir -p logs
echo "=== $(date) host=$(hostname) model=$SHORTEN_LOCAL_DIR input=$INPUT ==="

ARGS=(--input "$INPUT" --review-dir "$REVIEW_DIR" --make-review "$MAKE_REVIEW")
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python data/shorten_captions.py "${ARGS[@]}"
echo "=== $(date) done ==="
