#!/bin/bash
#SBATCH --job-name=seg-diag-decoder
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/seg-diag-decoder-slurm-%j.out
#SBATCH --error=logs/seg-diag-decoder-slurm-%j.err
#SBATCH --mail-type=end,fail

# What did the trained SAM decoder actually learn? Read-only: runs the decoder checkpoints of job 4919984 on the validation split and compares them with trivial baselines,
# a wrong text, a wrong image, no text, and the CLIP image grid + Prior similarity map (no training). See the header of data/diagnose_decoder.py for the five questions it answers.
# One GPU, about 10 to 15 minutes (1,200 samples, three decoders, about 20 forward passes each).
#
#   sbatch data/diagnose_decoder.sh                                                   # the latest and the best decoder in <scratch>/weights_seg, plus an untrained one
#   sbatch --export=ALL,DECODER=<path>[,<path>] data/diagnose_decoder.sh              # named checkpoints (the file whose name ends in _nan is fine here)
#   sbatch --export=ALL,MAX_SAMPLES=200 data/diagnose_decoder.sh                      # a quick look
#
# Tunables (env): DECODER, CHECKPOINT_DIR (default <scratch>/weights_seg), TEACHER_DIR (default <repo>/weights: CLIP text, CLIP image, Prior), SEG_DIR, MAX_SAMPLES (default 1200),
# NO_CLIP=1 (skip the CLIP-similarity baseline), NO_RANDOM=1, PROJECT_DIR, VENV_NAME. The layer counts come from CLIP_TEXT_LAYERS / CLIP_IMAGE_LAYERS / PRIOR_LAYERS exactly as in train.py
# (defaults 19 / 5 / 12); train_seg.sh does not change them, so leave them alone.
# The result is printed here and written to <repo>/diagnostics/decoder_<time>.json.

set -euo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-$(dirname "$SEG_DIR")/weights_seg}
TEACHER_DIR=${TEACHER_DIR:-$PROJECT_DIR/weights}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export OMP_NUM_THREADS=4

python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "Error: no CUDA device visible to torch."; exit 1; }
ARGS=(--checkpoint-dir "$CHECKPOINT_DIR" --teacher-dir "$TEACHER_DIR" --seg-dir "$SEG_DIR" --max-samples "${MAX_SAMPLES:-1200}")
[ -n "${DECODER:-}" ] && ARGS+=(--decoder "$DECODER")
[ "${NO_CLIP:-0}" = "1" ] && ARGS+=(--no-clip-baseline)
[ "${NO_RANDOM:-0}" = "1" ] && ARGS+=(--no-random)

cd "$PROJECT_DIR"
mkdir -p logs diagnostics
echo "=== $(date) host=$(hostname) checkpoints=$CHECKPOINT_DIR teacher=$TEACHER_DIR seg=$SEG_DIR ==="
ls -la "$CHECKPOINT_DIR" | grep -E "sam_decoder" || echo "(no sam_decoder files listed in $CHECKPOINT_DIR)"
python data/diagnose_decoder.py "${ARGS[@]}"
echo "=== $(date) done ==="
