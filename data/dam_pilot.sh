#!/bin/bash
#SBATCH --job-name=dam-pilot
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/dam-pilot-slurm-%j.out
#SBATCH --error=logs/dam-pilot-slurm-%j.err
#SBATCH --mail-type=end,fail

# Can a captioner that is given the mask itself (NVIDIA's DAM-3B) write correct captions? (CHANGES.md 7zzzl). One job: fetch the model into scratch (7.1 GB; kept for later runs),
# check and self-test it, then caption the 300 masks you reviewed with three prompts, score them against your corrections and write a review set to label. Read-only for the dataset.
#
#   ./submit.sh data/dam_pilot.sh
#
# Tunables (env): DAM_LOCAL_DIR (default scratch/models/dam-3b), REVIEW_DIR (default review), LABELS (default <review>/review_labels.jsonl), MAKE_REVIEW (default review_dam),
# REVIEW_SETTING (dam-name | dam-what | dam-sentence: whose captions go into the review set), LIMIT (first N rows only), PROJECT_DIR, VENV_NAME.

set -euo pipefail

[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SCRATCH=${SCRATCH:-$CLUSTER_HOME/scratch}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export OMP_NUM_THREADS=4
export DAM_LOCAL_DIR=${DAM_LOCAL_DIR:-$SCRATCH/models/dam-3b}
REVIEW_DIR=${REVIEW_DIR:-$PROJECT_DIR/review}
LABELS=${LABELS:-$REVIEW_DIR/review_labels.jsonl}
MAKE_REVIEW=${MAKE_REVIEW:-$PROJECT_DIR/review_dam}

python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "Error: no CUDA device visible to torch."; exit 1; }
if [ ! -f "$LABELS" ]; then echo "Error: $LABELS not found (the file the labeling page's Download button saved)."; exit 1; fi

cd "$PROJECT_DIR"
mkdir -p logs
echo "=== $(date) host=$(hostname) model=$DAM_LOCAL_DIR labels=$LABELS ==="

# step 1: the model (the only part that needs the network). Files already downloaded are not fetched again.
http_proxy=http://proxy:8888 https_proxy=http://proxy:8888 HTTP_PROXY=http://proxy:8888 HTTPS_PROXY=http://proxy:8888 HF_HUB_HTTP_TIMEOUT=300 HF_HUB_DISABLE_XET=1 \
    python data/fetch_dam.py --dest "$DAM_LOCAL_DIR"

# step 2: the 300 reviewed masks, offline
ARGS=(pilot --backend dam --sweep dam --review-dir "$REVIEW_DIR" --labels "$LABELS" --model-dir "$DAM_LOCAL_DIR"
      --make-review "$MAKE_REVIEW" --review-setting "${REVIEW_SETTING:-dam-name}" --review-strata all)
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python data/recaption_rejected.py "${ARGS[@]}"
echo "=== $(date) done ==="
