#!/bin/bash
#SBATCH --mail-user=surata@rpi.edu
#SBATCH --mail-type=end,fail
#SBATCH --job-name=sam_clip_tuning
#SBATCH --output=tune-slurm-%j.out
#SBATCH --error=tune-slurm-%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --qos=dcs-48hr

# ============================================================
# Sequential Tuning Workflow (tune.py) -- single GPU, no DDP.
# ============================================================
# Each phase depends on trained weights from previous phases.
# Run them in order, updating PHASE and structural args each time:
#
#   1) PHASE="clip"    — no weights needed, tunes from scratch, reads LAION
#      straight from the packed dataset (data/build_laion_packed.py) at
#      LAION_LOCAL_DEFAULT_DIR -- no download, no --token needed.
#      -> best trial's weights land in $WEIGHTS_DIR/tune/clip/trial_NN_loss_X;
#         also usable directly if you've already trained CLIP via train.py
#         (WEIGHTS_DIR defaults to that same "weights" dir).
#
#   2) PHASE="prior"   — needs trained text encoder from step 1.
#      -> set TXT_ENC_LAYERS to best num_text_layers from step 1
#
#   3) PHASE="decoder"  — needs trained text encoder + prior. NOT runnable yet:
#      needs SA-1B/SA-V data under SA1B_RAW_DIR/SAV_RAW_DIR (see
#      data/segmentation.py) or a cached dump under SEG_LOCAL_DIR, same
#      prerequisite as train.py's ENABLE_SEGMENTATION phases -- that data
#      hasn't been generated on this cluster yet.
#      -> set TXT_ENC_LAYERS, IMG_ENC_LAYERS, PRIOR_LAYERS from steps 1-2
#
#   4) PHASE="student"  — needs full trained teacher pipeline. Also blocked on
#      the same missing segmentation data as phase 3. Note:
#      TEACHER_WARMUP_EPOCHS is accepted but not currently wired into
#      objective_student (co-distills from the start, no separate warmup) --
#      see tune.py's argparse comment.
#      -> set every structural param from steps 1-3
# ============================================================

# --- User-configurable ---
PROJECT_DIR="/gpfs/u/home/ZSIS/ZSISsrtk/barn/img_research"
PYTHON_SCRIPT_NAME="tune.py"
VENV_NAME="visEnv"
HF_TOKEN=""   # optional -- only used as a download fallback if the packed
              # LAION dataset isn't at LAION_LOCAL_DEFAULT_DIR yet

# Current phase to tune (change per run)
PHASE="clip"
N_TRIALS=30

# Per-trial training depth (env-read by tune.py, not CLI flags -- see there).
# Defaults there (2500 samples, 1 epoch) gave every "clip" trial only ~15-62
# gradient steps -- not enough for randomly-initialized encoders to show any
# real signal (clip_sim_margin came back ~0 for every trial regardless of
# hyperparameters, so Optuna was just ranking trials by their batch size's
# ln(N) loss baseline). These are raised here for a real sweep; the tradeoff is
# wall-clock -- N_TRIALS samples the hyperparameter space wider, these sample
# the loss curve deep enough per trial to actually tell trials apart. Tune to
# your time budget.
TUNE_TOTAL_SAMPLES=20000
TUNE_EPOCHS=2
TUNE_VAL_RATIO=0.2

# Path to trained weights from previous phases (also where this phase's own
# best trial gets saved, under weights/tune/<phase>/). Defaults to the same
# directory train.py's HYPERPARAMS["CHECKPOINT_DIR"] writes to, so a phase-2+
# run here picks up an actual train.py checkpoint with no manual copying.
WEIGHTS_DIR="$PROJECT_DIR/weights"

# Structural params from previous tuning results (must match saved weights).
# Update these after each phase completes with the best trial's values.
# TXT_ENC_LAYERS/IMG_ENC_LAYERS below are from the completed "clip" sweep's best
# trial (also now train.py's CLIP_TEXT_LAYERS/CLIP_IMAGE_LAYERS default).
TXT_ENC_LAYERS=19
IMG_ENC_LAYERS=5
PRIOR_LAYERS=12
SAM_ENC_LAYERS=1
SAM_DEC_LAYERS=4
SAM_MEMORY=10
TEACHER_WARMUP_EPOCHS=3

# --- Sanity Checks ---
if [ -z "$HF_TOKEN" ]; then
    echo "Note: HF_TOKEN not set -- fine as long as the packed LAION dataset"
    echo "  already exists at LAION_LOCAL_DEFAULT_DIR (data/build_laion_packed.py)."
    echo "  --token is omitted below; it's only needed as a download fallback."
fi

if [ ! -d "$PROJECT_DIR" ]; then
    echo "Error: Project directory $PROJECT_DIR does not exist."
    exit 1
fi

PYTHON_SCRIPT_PATH="$PROJECT_DIR/$PYTHON_SCRIPT_NAME"
if [ ! -f "$PYTHON_SCRIPT_PATH" ]; then
    echo "Error: Python script $PYTHON_SCRIPT_PATH does not exist."
    exit 1
fi

# Auto-create weights dir and warn if empty (tuning will use random init as fallback)
if [ "$PHASE" != "clip" ]; then
    mkdir -p "$WEIGHTS_DIR"
    if [ -z "$(ls -A "$WEIGHTS_DIR" 2>/dev/null)" ]; then
        echo "WARNING: WEIGHTS_DIR '$WEIGHTS_DIR' is empty."
        echo "  Phase '$PHASE' will use random initialization for upstream components."
        echo "  Results are approximate — retune (or run train.py first) for best accuracy."
    fi
fi

# --- Environment Setup ---
echo "Loading modules..."
module purge
module load gcc

export http_proxy=http://proxy:8888
export https_proxy=http://proxy:8888
export HTTP_PROXY=http://proxy:8888
export HTTPS_PROXY=http://proxy:8888

ENV_BIN="/gpfs/u/home/ZSIS/ZSISsrtk/barn/miniconda3/envs/$VENV_NAME/bin"
export PATH="$ENV_BIN:$PATH"

export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# Per-trial depth knobs -- tune.py reads these via os.environ.get, not argparse.
export TUNE_TOTAL_SAMPLES TUNE_EPOCHS TUNE_VAL_RATIO

echo "Python executable: $(which python)"
echo "CUDA devices: $CUDA_VISIBLE_DEVICES"

cd "$PROJECT_DIR"

# --- Pre-download HuggingFace assets (fail fast/clearly before the trial loop
# if HF Hub access is broken, rather than mid-trial) ---
echo "Pre-downloading HuggingFace cache..."
python -c "
import os, socket, warnings
os.environ['HF_HUB_HTTP_TIMEOUT'] = '300'
socket.setdefaulttimeout(300)
warnings.filterwarnings('ignore')

from models.clip_model import create_text_encoder, create_image_encoder

print('Downloading CLIP Base models...')
create_text_encoder()
create_image_encoder()

print('Pre-download complete.')
"

# --- Build the command with phase-appropriate args ---
echo "Starting Optuna hyperparameter sweep: phase=$PHASE, trials=$N_TRIALS, " \
     "samples=$TUNE_TOTAL_SAMPLES, epochs=$TUNE_EPOCHS"

CMD="python $PYTHON_SCRIPT_PATH --phase $PHASE --trials $N_TRIALS --weights_dir $WEIGHTS_DIR"

if [ -n "$HF_TOKEN" ]; then
    CMD="$CMD --token $HF_TOKEN"
fi

# Add weight-loading/structural args for phases that depend on previous phases
if [ "$PHASE" != "clip" ]; then
    CMD="$CMD --txt_enc_layers $TXT_ENC_LAYERS --img_enc_layers $IMG_ENC_LAYERS"
fi

if [ "$PHASE" = "decoder" ] || [ "$PHASE" = "student" ]; then
    CMD="$CMD --prior_layers $PRIOR_LAYERS"
fi

if [ "$PHASE" = "student" ]; then
    CMD="$CMD \
    --sam_enc_layers $SAM_ENC_LAYERS \
    --sam_dec_layers $SAM_DEC_LAYERS \
    --sam_memory $SAM_MEMORY \
    --teacher_warmup_epochs $TEACHER_WARMUP_EPOCHS"
fi

echo "Running: $CMD"
eval $CMD

EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    echo "Tuning completed successfully."
else
    echo "Tuning exited with error code $EXIT_CODE."
fi

echo "Job finished."
