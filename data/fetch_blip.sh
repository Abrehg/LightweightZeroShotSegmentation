#!/bin/bash
#SBATCH --job-name=blip-fetch
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/blip-fetch-slurm-%j.out
#SBATCH --error=logs/blip-fetch-slurm-%j.err
#SBATCH --mail-type=end,fail

# One-time local copy of the captioning model (InstructBLIP flan-t5-xl, about 16 GB) with every file checked against
# the Hub's sizes and checksums, then one real caption on CPU. After this the captioner never touches the network.
# Needs a node with outbound access (same proxy settings as train.sh). See data/fetch_blip.py.
#
#   sbatch data/fetch_blip.sh
#   sbatch --export=ALL,SMOKE=0 data/fetch_blip.sh      # skip the CPU caption
#   sbatch --export=ALL,HASH=0 data/fetch_blip.sh       # sizes only (skips re-reading 16 GB for checksums)
#   sbatch --export=ALL,VERIFY_ONLY=1 data/fetch_blip.sh
#
# Needs about 16.1 GB free where it lands, and the quota counts what is already there: the judge copy (15.2 GB) plus this one did not fit in barn together.
# Put it on scratch with BLIP_LOCAL_DIR=$CLUSTER_HOME/scratch/models/instructblip-flan-t5-xl (and pass the same value to caption_segmentation.sh).
# Tunables (env): BLIP_LOCAL_DIR (default scratch/models/instructblip-flan-t5-xl), HASH, SMOKE, VERIFY_ONLY, PROJECT_DIR, VENV_NAME.
# Safe to resubmit: finished downloads are reused.

set -euo pipefail

[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"

export http_proxy=http://proxy:8888 https_proxy=http://proxy:8888 HTTP_PROXY=http://proxy:8888 HTTPS_PROXY=http://proxy:8888
export HF_HUB_HTTP_TIMEOUT=300
export HF_HUB_DISABLE_XET=1      # the Xet downloader keeps a chunk cache under ~/.cache (it grew to 15 GB and hit the home quota); plain HTTP writes only to the target folder

python "$PROJECT_DIR/data/check_env.py" --need blip || {
    echo "Error: $VENV_NAME cannot run the captioner (list above). Fix it as described in CHANGES.md 7g and resubmit."; exit 1; }

ARGS=()
[ "${HASH:-1}" = "0" ] && ARGS+=(--no-hash)
[ "${SMOKE:-1}" = "0" ] && ARGS+=(--no-smoke-test)
[ "${VERIFY_ONLY:-0}" = "1" ] && ARGS+=(--verify-only)
[ -n "${BLIP_LOCAL_DIR:-}" ] && ARGS+=(--dest "$BLIP_LOCAL_DIR")

cd "$PROJECT_DIR"
echo "=== $(date) ==="
python data/fetch_blip.py "${ARGS[@]}"
echo "=== $(date) done ==="
