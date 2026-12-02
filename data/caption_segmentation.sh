#!/bin/bash
#SBATCH --job-name=seg-caption
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --array=0-29
#SBATCH --output=logs/seg-caption-slurm-%A_%a.out
#SBATCH --error=logs/seg-caption-slurm-%A_%a.err
#SBATCH --mail-type=fail

# Captions one SA-1B shard per array task (one V100 each). Runs data/caption_segmentation.py; read its header for the
# logic. Offline, resumable, and it refuses to start unless data/prep_segmentation.sh verified the data and
# data/fetch_blip.sh verified the model. Normally submitted through data/submit_segmentation_pipeline.sh.
#
#   sbatch data/caption_segmentation.sh                                   # generate raw captions, shards 0-29
#   sbatch --array=3,7 data/caption_segmentation.sh                       # just some shards
#   sbatch --gres=gpu:0 --mem=16G --export=ALL,MODE=tokenize data/caption_segmentation.sh   # after data/judge_captions.sh; works in place on verified/
#   SA-V (after data/prepare_sav.py):  sbatch --export=ALL,DATASET=sav data/caption_segmentation.sh   # raw/sav_sharded/shard_NN -> captioned/sav/shard_NN
#
# Hitting the 48-hour limit loses at most CHECKPOINT_EVERY records per split. Resubmit the same command to continue;
# finished shards are skipped in seconds without loading the model.
#
# Speed (generate): CAPTION_BATCH_SIZE (masks per model call, default 64), CAPTION_WINDOW (records read ahead, default: enough to fill a batch), CAPTION_BEAMS (approved 3),
# CAPTION_STYLE (short, the default: first sentence only; or approved), CAPTION_MAX_LENGTH (default 32 for the short style, 75 for approved), MAX_MASKS (caption at most this many masks per image) and MASK_PICK (random|largest). Measure first: data/bench_captioner.sh.
# Tunables (env): MODE (generate|tokenize), DATASET (sa1b|sav), PERSONAS, SPLITS, CHECKPOINT_EVERY, SEG_DIR,
# VERIFIED_ROOT (tokenize: which verified/<dataset> directory to work on, e.g. a re-thresholded copy),
# SRC_DIR, DST_DIR, BLIP_LOCAL_DIR, PROJECT_DIR, VENV_NAME.

set -euo pipefail

MODE=${MODE:-generate}
DATASET=${DATASET:-sa1b}
PERSONAS=${PERSONAS:-1}
SPLITS=${SPLITS:-val,train}
CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-50}
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"

# The model is read from disk only. Forbid the network outright so a missing file fails loudly instead of 30 tasks
# trying to download 16 GB at once.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4

case "$MODE" in generate|tokenize) ;; *) echo "Error: MODE must be generate or tokenize (got '$MODE')."; exit 1 ;; esac
case "$DATASET" in sa1b|sav) ;; *) echo "Error: DATASET must be sa1b or sav (got '$DATASET')."; exit 1 ;; esac

NEED=blip; [ "$MODE" = "tokenize" ] && NEED=tokenize
python "$PROJECT_DIR/data/check_env.py" --need "$NEED" || {
    echo "Error: $VENV_NAME cannot run the captioner (list above). Fix it as described in CHANGES.md 7g."; exit 1; }
if [ "$MODE" = "generate" ]; then
    python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || {
        echo "Error: no CUDA device visible to torch (MODE=generate needs a GPU)."; exit 1; }
fi

ARGS=(--mode "$MODE" --dataset "$DATASET" --seg-dir "$SEG_DIR" --personas "$PERSONAS" --splits "$SPLITS" --checkpoint-every "$CHECKPOINT_EVERY")
[ -n "${SRC_DIR:-}" ] && ARGS+=(--src-dir "$SRC_DIR")
if [ -n "${DST_DIR:-}" ]; then
    ARGS+=(--dst-dir "$DST_DIR")
elif [ "$MODE" = "tokenize" ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # Token ids are made from the judged captions, never the unchecked ones: tokenize works in place on verified/.
    ARGS+=(--dst-dir "${VERIFIED_ROOT:-$SEG_DIR/verified/$DATASET}/$(printf 'shard_%02d' "$SLURM_ARRAY_TASK_ID")")
fi
[ -n "${BLIP_LOCAL_DIR:-}" ] && ARGS+=(--model-dir "$BLIP_LOCAL_DIR")
# Speed settings (MODE=generate). Batching changes speed only; beams, length and masks per image change what is produced.
[ -n "${CAPTION_BATCH_SIZE:-}" ] && ARGS+=(--batch-size "$CAPTION_BATCH_SIZE")
[ -n "${CAPTION_WINDOW:-}" ] && ARGS+=(--window-records "$CAPTION_WINDOW")
[ -n "${CAPTION_STYLE:-}" ] && ARGS+=(--caption-style "$CAPTION_STYLE")
[ -n "${CAPTION_BEAMS:-}" ] && ARGS+=(--num-beams "$CAPTION_BEAMS")
[ -n "${CAPTION_MAX_LENGTH:-}" ] && ARGS+=(--max-length "$CAPTION_MAX_LENGTH")
[ -n "${MAX_MASKS:-}" ] && ARGS+=(--max-masks-per-image "$MAX_MASKS")
[ -n "${MASK_PICK:-}" ] && ARGS+=(--mask-pick "$MASK_PICK")
[ -n "${SLURM_ARRAY_TASK_ID:-}" ] && ARGS+=(--shard "$SLURM_ARRAY_TASK_ID")

cd "$PROJECT_DIR"
echo "=== $(date) task=${SLURM_ARRAY_TASK_ID:-none} MODE=$MODE DATASET=$DATASET host=$(hostname) ==="
python data/caption_segmentation.py "${ARGS[@]}"
echo "=== $(date) done ==="
