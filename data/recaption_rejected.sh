#!/bin/bash
#SBATCH --job-name=seg-recaption
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --array=0-29
#SBATCH --output=logs/seg-recaption-slurm-%A_%a.out
#SBATCH --error=logs/seg-recaption-slurm-%A_%a.err
#SBATCH --mail-type=fail

# Captions AGAIN, from the whole picture, the masks of ONE judged shard whose first caption was rejected (by the rules or by the judge). Reads <seg>/verified/sa1b/shard_NN,
# writes the small overlay <seg>/recaptioned/sa1b/shard_NN (one record per record; nothing in verified/ changes). Runs data/recaption_rejected.py shard; read its header.
# Offline and resumable; one writer per shard (a lock); refuses to start unless data/fetch_vlm.sh finished and its self-check passed.
#
# This is the per-shard script; the normal way to run it is ONE job for many shards (the account may run only 2 to 3 jobs at once):
#   sbatch --nodes=5 --export=ALL,STAGE=recaption,SHARDS="0-29" data/run_shards_gpu.sh
# Do the pilot first (data/recaption_pilot.sh): it scores this model against your corrections on the 300 reviewed rows and measures the speed.
#
#   sbatch --array=0 --export=ALL,SPLITS=val data/recaption_rejected.sh        # one shard, the validation part only: a first real look
#
# Tunables (env): REASONS (all | rule | judge: which rejected captions to redo; default all), VIEWS (cutwhole | cut | whole | zoom | both | auto; default cutwhole), STYLE (dim | blur), FILL (magenta | black | gray), SIDE (picture size, default 336), COLOR (red | yellow), DIM (default 0.35), SHAPE (normal | short), TYPED (1: two steps, VIEWS=cut only),
# BATCH_SIZE (default 8), WINDOW (records per window, default 96), EXAMPLES_FILE (a file with one example caption per line; default none), EXAMPLES (';'-separated, overrides it), MODEL_DIR, SPLITS (default val,train), CHECKPOINT_EVERY, STOP_AFTER, SEG_DIR, SRC_ROOT, DST_ROOT, PROJECT_DIR, VENV_NAME.

set -euo pipefail

SPLITS=${SPLITS:-val,train}
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
SRC_ROOT=${SRC_ROOT:-$SEG_DIR/verified/sa1b}
DST_ROOT=${DST_ROOT:-$SEG_DIR/recaptioned/sa1b}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4

TASK=${SLURM_ARRAY_TASK_ID:-}
if [ -z "$TASK" ]; then echo "Error: run this as an array task (sbatch --array=...) or through data/run_shards_gpu.sh (STAGE=recaption)."; exit 1; fi
NAME=$(printf 'shard_%02d' "$TASK")

python "$PROJECT_DIR/data/check_env.py" --need vlm || {
    echo "Error: $VENV_NAME cannot run Qwen2-VL (list above). Fix it as described in CHANGES.md 7g."; exit 1; }
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || {
    echo "Error: no CUDA device visible to torch."; exit 1; }

ARGS=(shard --seg-dir "$SEG_DIR" --splits "$SPLITS" --src-dir "$SRC_ROOT/$NAME" --dst-dir "$DST_ROOT/$NAME" --reasons "${REASONS:-all}"
      --views "${VIEWS:-cutwhole}" --style "${STYLE:-dim}" --fill "${FILL:-magenta}" --side "${SIDE:-336}" --color "${COLOR:-red}" --dim "${DIM:-0.35}" --shape "${SHAPE:-normal}" --batch-size "${BATCH_SIZE:-8}" --window-records "${WINDOW:-96}"
      --checkpoint-every "${CHECKPOINT_EVERY:-50}")
# No example captions by default: with six of them in the prompt the model copied them into about a quarter of the pilot answers (job 4913304). The pilot's old
# review/recaption_examples.txt is therefore NOT picked up any more; name a file (EXAMPLES_FILE=...) or a list (EXAMPLES="a;b") only if you want examples.
EXAMPLES_FILE=${EXAMPLES_FILE:-}
if [ -n "${EXAMPLES:-}" ]; then ARGS+=(--examples "$EXAMPLES"); elif [ -n "$EXAMPLES_FILE" ] && [ -f "$EXAMPLES_FILE" ]; then ARGS+=(--examples-file "$EXAMPLES_FILE"); fi
[ "${TYPED:-0}" = "1" ] && ARGS+=(--typed)
[ -n "${MODEL_DIR:-}" ] && ARGS+=(--model-dir "$MODEL_DIR")
[ -n "${STOP_AFTER:-}" ] && ARGS+=(--stop-after "$STOP_AFTER")

cd "$PROJECT_DIR"
mkdir -p logs
echo "=== $(date) task=$TASK host=$(hostname) reasons=${REASONS:-all} views=${VIEWS:-cutwhole} examples_file=${EXAMPLES_FILE:-none} ==="
python data/recaption_rejected.py "${ARGS[@]}"
echo "=== $(date) done ==="
