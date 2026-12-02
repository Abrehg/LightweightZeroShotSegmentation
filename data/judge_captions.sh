#!/bin/bash
#SBATCH --job-name=seg-judge
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --array=0-29
#SBATCH --output=logs/seg-judge-slurm-%A_%a.out
#SBATCH --error=logs/seg-judge-slurm-%A_%a.err
#SBATCH --mail-type=fail

# Checks every generated caption of one SA-1B shard per array task (one V100 each): cheap text rules first, then the judge
# model on whatever passes. A caption that fails becomes null and is dropped later; the reason is kept in caption_audit.
# Reads <seg>/captioned/sa1b/shard_NN, writes <seg>/verified/sa1b/shard_NN. Runs data/judge_captions.py; read its header.
# Offline and resumable. Refuses to start unless the judge copy passed its self-check (data/fetch_judge.sh).
#
#   sbatch data/judge_captions.sh                                     # shards 0-29 with the default thresholds
#   sbatch --array=0 data/judge_captions.sh                           # one shard first, to look at the report
#   sbatch --export=ALL,COHERENT_MIN=0.62,BACKGROUND_MAX=0.35 data/judge_captions.sh     # thresholds from judge_review.py score
#   SA-V:  sbatch --export=ALL,DATASET=sav data/judge_captions.sh                        # captioned/sav/shard_NN -> verified/sav/shard_NN
#
# The thresholds are a first guess until you label a sample (data/judge_review.py). Finished shards are skipped, not
# re-judged, and the model pass is the slow part, so to change thresholds afterwards do NOT re-run the judge: the
# probabilities are stored, so re-apply new thresholds to a new directory on CPU (minutes per shard):
#   sbatch --gres=gpu:0 --mem=16G --export=ALL,RETHRESHOLD=1,DST_ROOT=<seg>/verified_t2/sa1b,COHERENT_MIN=0.62,BACKGROUND_MAX=0.35 data/judge_captions.sh
#
# Tunables (env): JUDGE (qwen2.5-7b | jev-9b | ...), COHERENT_MIN, BACKGROUND_MAX, RETHRESHOLD, DATASET (sa1b|sav), SPLITS, CHECKPOINT_EVERY,
# BATCH_SIZE (prompts per forward pass), JUDGE_WINDOW (records judged together so batches stay full, default 128; speed only),
# JUDGE_DTYPE (use the same value that passed the self-check), SEG_DIR, SRC_ROOT, DST_ROOT, JUDGE_LOCAL_DIR, PROJECT_DIR, VENV_NAME.

set -euo pipefail

JUDGE=${JUDGE:-qwen2.5-7b}
DATASET=${DATASET:-sa1b}
SPLITS=${SPLITS:-val,train}
CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-50}
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4

case "$DATASET" in sa1b|sav) ;; *) echo "Error: DATASET must be sa1b or sav (got '$DATASET')."; exit 1 ;; esac
TASK=${SLURM_ARRAY_TASK_ID:-}
if [ -z "$TASK" ]; then echo "Error: run this as an array task (sbatch --array=...)."; exit 1; fi
NAME=$(printf 'shard_%02d' "$TASK")

# SA-1B captions are written to captioned/sa1b/shard_NN. SA-V is captioned into captioned/sav/shard_NN as well, and
# every dataset's verified copy goes to verified/<dataset>/shard_NN.
if [ "${RETHRESHOLD:-0}" = "1" ]; then
    # No model: re-apply thresholds to the probabilities already stored in verified/. Needs no GPU (submit with --gres=gpu:0).
    SRC_ROOT=${SRC_ROOT:-$SEG_DIR/verified/$DATASET}
    if [ -z "${DST_ROOT:-}" ]; then echo "Error: RETHRESHOLD=1 needs DST_ROOT (a new directory; it never overwrites the verified copy)."; exit 1; fi
    python -c "import PIL" || { echo "Error: $VENV_NAME cannot import pillow."; exit 1; }
    ARGS=(--rethreshold --dataset "$DATASET" --seg-dir "$SEG_DIR" --splits "$SPLITS" --checkpoint-every "$CHECKPOINT_EVERY"
          --src-dir "$SRC_ROOT/$NAME" --dst-dir "$DST_ROOT/$NAME")
else
    SRC_ROOT=${SRC_ROOT:-$SEG_DIR/captioned/$DATASET}
    DST_ROOT=${DST_ROOT:-$SEG_DIR/verified/$DATASET}
    NEED=judge; [ "$JUDGE" = "jev-9b" ] && NEED=jev
    python "$PROJECT_DIR/data/check_env.py" --need "$NEED" || {
        echo "Error: $VENV_NAME cannot run the $JUDGE judge (list above). Fix it as described in CHANGES.md 7g."; exit 1; }
    python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || {
        echo "Error: no CUDA device visible to torch."; exit 1; }
    ARGS=(--judge "$JUDGE" --dataset "$DATASET" --seg-dir "$SEG_DIR" --splits "$SPLITS" --checkpoint-every "$CHECKPOINT_EVERY"
          --src-dir "$SRC_ROOT/$NAME" --dst-dir "$DST_ROOT/$NAME")
    [ -n "${BATCH_SIZE:-}" ] && ARGS+=(--batch-size "$BATCH_SIZE")
    [ -n "${JUDGE_WINDOW:-}" ] && ARGS+=(--window-records "$JUDGE_WINDOW")
    [ -n "${JUDGE_LOCAL_DIR:-}" ] && ARGS+=(--model-dir "$JUDGE_LOCAL_DIR")
fi
[ -n "${COHERENT_MIN:-}" ] && ARGS+=(--coherent-min "$COHERENT_MIN")
[ -n "${BACKGROUND_MAX:-}" ] && ARGS+=(--background-max "$BACKGROUND_MAX")

cd "$PROJECT_DIR"
echo "=== $(date) task=$TASK JUDGE=$JUDGE DATASET=$DATASET host=$(hostname) ==="
python data/judge_captions.py "${ARGS[@]}"
echo "=== $(date) done ==="
