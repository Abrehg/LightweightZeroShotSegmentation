#!/bin/bash
#SBATCH --job-name=judge-fetch
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/judge-fetch-slurm-%j.out
#SBATCH --error=logs/judge-fetch-slurm-%j.err
#SBATCH --mail-type=end,fail

# One-time local copy of the caption-judge model, every file checked against the Hub's sizes and checksums, then a
# self-check that loads it and confirms it can tell a good caption from a bad one. After this the judge never touches
# the network. Needs a node with outbound access (same proxy settings as train.sh). See data/fetch_judge.py.
# Takes a GPU because the self-check runs the model; a 7B model on CPU would take far too long.
#
#   sbatch data/fetch_judge.sh                                    # qwen2.5-7b (runs in segEnv)
#   sbatch --export=ALL,JUDGE=jev-9b,VENV_NAME=jevEnv data/fetch_judge.sh   # JEV needs Python >= 3.10 and transformers >= 5.16
#   sbatch --export=ALL,JUDGE=qwen2.5-1.5b data/fetch_judge.sh
#   sbatch --export=ALL,VERIFY_ONLY=1 data/fetch_judge.sh         # re-check files and re-run the self-check, no download
#
# Tunables (env): JUDGE (qwen2.5-7b | jev-9b | qwen2.5-1.5b | qwen2.5-0.5b), JUDGE_LOCAL_DIR (default scratch/models/judge-<JUDGE>),
# JUDGE_DTYPES (comma list tried in order, default float16 then bfloat16 on a V100; the first to pass the self-check is recorded in the marker and used by judge_captions.sh),
# HASH, SELFCHECK, VERIFY_ONLY, PROJECT_DIR, VENV_NAME.
# Safe to resubmit: finished downloads are reused. It also prints captions per second for the dtype that passes, i.e. the real judging cost on this GPU.
# A failed self-check exits non-zero and leaves no marker, so data/judge_captions.sh refuses to use that copy.

set -euo pipefail

JUDGE=${JUDGE:-qwen2.5-7b}
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"

export http_proxy=http://proxy:8888 https_proxy=http://proxy:8888 HTTP_PROXY=http://proxy:8888 HTTPS_PROXY=http://proxy:8888
export HF_HUB_HTTP_TIMEOUT=300
export HF_HUB_DISABLE_XET=1      # the plain HTTP path resumed reliably in testing; the xet path stalled on large files

NEED=judge; [ "$JUDGE" = "jev-9b" ] && NEED=jev
python "$PROJECT_DIR/data/check_env.py" --need "$NEED" || {
    echo "Error: $VENV_NAME cannot run the $JUDGE judge (list above). Fix it as described in CHANGES.md 7g."; exit 1; }
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || {
    echo "Error: no CUDA device visible to torch (the self-check needs a GPU)."; exit 1; }

ARGS=(--judge "$JUDGE")
[ "${HASH:-1}" = "0" ] && ARGS+=(--no-hash)
[ "${SELFCHECK:-1}" = "0" ] && ARGS+=(--no-selfcheck)
[ "${VERIFY_ONLY:-0}" = "1" ] && ARGS+=(--verify-only)
[ -n "${JUDGE_LOCAL_DIR:-}" ] && ARGS+=(--dest "$JUDGE_LOCAL_DIR")
[ -n "${JUDGE_DTYPES:-}" ] && ARGS+=(--dtypes "$JUDGE_DTYPES")

cd "$PROJECT_DIR"
echo "=== $(date) JUDGE=$JUDGE host=$(hostname) ==="
python data/fetch_judge.py "${ARGS[@]}"
echo "=== $(date) done ==="
