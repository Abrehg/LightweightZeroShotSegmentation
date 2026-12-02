#!/bin/bash
#SBATCH --job-name=vlm-fetch
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/vlm-fetch-slurm-%j.out
#SBATCH --error=logs/vlm-fetch-slurm-%j.err
#SBATCH --mail-type=end,fail

# One-time local copy of the vision-language captioner (Qwen2-VL-7B-Instruct, about 16.6 GB, Apache-2.0), every file checked against the Hub's sizes and checksums, then a
# self-check that loads it and asks it to name the marked region of three synthetic pictures, and a speed measurement. After this the recaption stage never touches the
# network. Needs a node with outbound access (same proxy settings as train.sh) and one GPU. See data/fetch_vlm.py and data/context_captioner.py.
#
#   sbatch data/fetch_vlm.sh                                   # download to scratch/models/qwen2-vl-7b, verify, self-check (fp16 then bf16)
#   sbatch --export=ALL,VERIFY_ONLY=1 data/fetch_vlm.sh        # re-check the files and re-run the self-check, no download
#
# Tunables (env): VLM_LOCAL_DIR (default scratch/models/qwen2-vl-7b), VLM_DTYPES (comma list, default float16 then bfloat16), HASH=0, SELFCHECK=0, VERIFY_ONLY=1, PROJECT_DIR, VENV_NAME.
# Run it BEFORE data/recaption_pilot.sh. A failed self-check exits non-zero and leaves no marker, so the recaption scripts refuse that copy.

set -euo pipefail

[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export http_proxy=http://proxy:8888 https_proxy=http://proxy:8888 HTTP_PROXY=http://proxy:8888 HTTPS_PROXY=http://proxy:8888
export HF_HUB_HTTP_TIMEOUT=300
export HF_HUB_DISABLE_XET=1      # the plain HTTP path resumed reliably in testing; the xet path stalled on large files
export OMP_NUM_THREADS=4

python "$PROJECT_DIR/data/check_env.py" --need vlm || {
    echo "Error: $VENV_NAME cannot run Qwen2-VL (list above). It needs transformers >= 4.45 (the newer Qwen2.5-VL needs 4.49); segEnv has 4.46. Fix it as described in CHANGES.md 7g."; exit 1; }
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || {
    echo "Error: no CUDA device visible to torch (the self-check needs a GPU)."; exit 1; }

ARGS=()
[ "${HASH:-1}" = "0" ] && ARGS+=(--no-hash)
[ "${SELFCHECK:-1}" = "0" ] && ARGS+=(--no-selfcheck)
[ "${VERIFY_ONLY:-0}" = "1" ] && ARGS+=(--verify-only)
[ -n "${VLM_LOCAL_DIR:-}" ] && ARGS+=(--dest "$VLM_LOCAL_DIR")
[ -n "${VLM_DTYPES:-}" ] && ARGS+=(--dtypes "$VLM_DTYPES")

cd "$PROJECT_DIR"
mkdir -p logs
echo "=== $(date) host=$(hostname) ==="
python data/fetch_vlm.py "${ARGS[@]+"${ARGS[@]}"}"
echo "=== $(date) done ==="
