#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=sam_clip_training
#SBATCH --output=train-slurm-%A.%a.out
#SBATCH --error=train-slurm-%A.%a.err
#SBATCH --nodes=5
#SBATCH --gres=gpu:6
#SBATCH --time=48:00:00
#SBATCH --qos=dcs-48hr

# --- User-configurable ---
PROJECT_DIR="/gpfs/u/home/ZSIS/ZSISsrtk/barn/img_research"
PYTHON_SCRIPT_NAME="train.py"
VENV_NAME="visEnv"
HF_TOKEN="_"
WANDB_API_KEY="_"

# Real credentials belong in $PROJECT_DIR/.secrets.env (git-ignored; see .secrets.env.example), not in this file: non-empty values there override the two above.
[ -f "$PROJECT_DIR/load_secrets.sh" ] && . "$PROJECT_DIR/load_secrets.sh" && load_secrets

# --- Sanity Checks ---
if [ -z "$HF_TOKEN" ] || [ "$HF_TOKEN" = "_" ]; then
    echo "Error: Set HF_TOKEN to your actual HuggingFace token."
    exit 1
fi

if [ -z "$WANDB_API_KEY" ] || [ "$WANDB_API_KEY" = "_" ]; then
    echo "Error: Set WANDB_API_KEY to your actual Weights & Biases API key."
    exit 1
fi

# wandb.login() rejects any key that isn't exactly 40 characters, and that failure
# previously wasn't caught (see train.py main()) -- it took down the whole DDP job
# with confusing NCCL errors on every other rank instead of one clear message.
# Catching it here fails in ~1s on the login node instead of after a full node
# allocation + DDP rendezvous.
if [ ${#WANDB_API_KEY} -ne 40 ]; then
    echo "Error: WANDB_API_KEY must be exactly 40 characters (got ${#WANDB_API_KEY})." \
         "Get the current one from https://wandb.ai/authorize."
    exit 1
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

# --- Environment Setup ---
echo "Loading modules..."
module purge
module load gcc

export http_proxy=http://proxy:8888
export https_proxy=http://proxy:8888
export HTTP_PROXY=http://proxy:8888
export HTTPS_PROXY=http://proxy:8888
export WANDB_CORE=false

export OMP_NUM_THREADS=4

# --- LAION data location & size ---
# The extracted 40-shard corpus (~40M pairs) plus the packed dataset (pack/) and
# val.jsonl.gz live here. Canonical scratch path; data/custom400m.py's default
# (/gpfs/u/home/ZSIS/ZSISsrtk/scratch/laion) resolves to the same place via the
# ~/scratch symlink, but set it explicitly so the run doesn't depend on that.
export LAION_LOCAL_DIR=/gpfs/u/scratch/ZSIS/ZSISsrtk/laion
# 0 = train on the entire packed corpus (mmap'd, no per-rank RAM blowup). Build
# pack/ first (the LAION packer was retired; see README). A positive value truncates -- handy
# for a smoke test: sbatch --export=ALL,LAION_TOTAL_SAMPLES=50000 train.sh
export LAION_TOTAL_SAMPLES=${LAION_TOTAL_SAMPLES:-0}
# Validation records (held-out shard 39). The LAION packer wrote up to 40k;
# keep this <= that.
export LAION_VAL_SIZE=${LAION_VAL_SIZE:-40000}

# Segmentation/SAM-decoder/student phases are skipped by default -- that dataset
# is trained by train_seg.sh (see README), not by this launcher. To run it from
# here anyway, re-enable with:
#   sbatch --export=ALL,ENABLE_SEGMENTATION=1 train.sh
export ENABLE_SEGMENTATION=${ENABLE_SEGMENTATION:-0}

# CLIP/Prior experimentation knobs (train.py HYPERPARAMS) -- no train.sh edit
# needed to use these, sbatch --export=ALL,VAR=value already reaches
# os.environ.get(...) in train.py; these exports just document the defaults.
# LR_SCALE_EXPONENT: 1.0 (default) = linear-scale the tuned base LR by DDP world
#   size, 0.5 = gentler sqrt scaling, 0.0 = no scaling. CLIP_LR/PRIOR_LR/etc.
#   pin an exact value instead, bypassing scaling entirely. CLIP_BATCH_SIZE/
#   PRIOR_BATCH_SIZE override the per-phase batch size (tune.py searched
#   {32,64,128}/{16,32,64} -- a larger CLIP batch gives more in-batch negatives,
#   which is a likelier fix for representation collapse than LR tuning alone).
#   e.g.: sbatch --export=ALL,LR_SCALE_EXPONENT=0.5,CLIP_BATCH_SIZE=128 train.sh
export LR_SCALE_EXPONENT=${LR_SCALE_EXPONENT:-1.0}

# CLIP_EPOCHS/PRIOR_EPOCHS: run phases separately across deployments instead of
# always training the whole pipeline in one job. main() already skips any phase
# whose saved checkpoint has reached its target epoch count, so e.g. a first
# submission with PRIOR_EPOCHS=0 trains+verifies CLIP alone; a later submission
# with the real PRIOR_EPOCHS then trains Prior from that checkpoint, skipping
# CLIP entirely (no wasted recompute). Also handy for iterating on Prior in
# isolation while its val-loss-going-nonfinite issue is being tracked down --
# each retry only pays Prior's own (much shorter) training time.
#   e.g.: sbatch --export=ALL,PRIOR_EPOCHS=0 train.sh                 # CLIP only
#         sbatch --export=ALL,CLIP_EPOCHS=0,PRIOR_EPOCHS=4 train.sh   # Prior only, once CLIP's checkpoint exists
export CLIP_EPOCHS=${CLIP_EPOCHS:-10}
# Prior is off by default while CLIP is being trained at full scale. Set PRIOR_EPOCHS
# explicitly to run it.
export PRIOR_EPOCHS=${PRIOR_EPOCHS:-0}

# Checkpoints for this run. Keep one directory per experiment: resume and pruning
# act on whatever directory is configured, so sharing one can overwrite another run.
export CHECKPOINT_DIR=${CHECKPOINT_DIR:-$PROJECT_DIR/weights_clip_full}
# Prior reads its CLIP teacher from TEACHER_DIR (the ground-truth CLIP weights) and writes
# its own checkpoints to PRIOR_CHECKPOINT_DIR, so Prior output never mixes into the teacher folder.
export TEACHER_DIR=${TEACHER_DIR:-$PROJECT_DIR/weights}
export PRIOR_CHECKPOINT_DIR=${PRIOR_CHECKPOINT_DIR:-$PROJECT_DIR/weights/prior}

# Full-scale CLIP takes longer than one 48-hour allocation. Chain jobs with
# dependencies; each one resumes from the latest checkpoint, including AdamW state:
#   sbatch train.sh
#   sbatch --dependency=afterany:<jobid> train.sh   # same env, resubmit until CLIP_EPOCHS is done

ENV_BIN="/gpfs/u/home/ZSIS/ZSISsrtk/barn/miniconda3/envs/$VENV_NAME/bin"
export PATH="$ENV_BIN:$PATH"

# Verify Python and pip are from the venv
echo "Python executable: $(which python)"

# Navigate to the project directory
echo "Changing to project directory: $PROJECT_DIR"
cd "$PROJECT_DIR"

# --- Running the Training Script ---
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)

export MASTER_IP=$(srun --nodes=1 --ntasks=1 -w "$MASTER_ADDR" hostname -I | awk '{print $1}')
export MASTER_PORT=29500 

export NO_PROXY="localhost,127.0.0.1,.ccni.rpi.edu,$MASTER_ADDR,$MASTER_IP"
export no_proxy=$NO_PROXY

export NCCL_SOCKET_IFNAME=^docker,lo
export GLOO_SOCKET_IFNAME=^docker,lo
export NCCL_DEBUG=WARN

export NCCL_TIMEOUT=5400000
export NCCL_IB_TIMEOUT=23
export NCCL_IB_RETRY_CNT=7

echo "Pre-downloading HuggingFace cache to prevent DDP race conditions"

export HF_HUB_HTTP_TIMEOUT=300
export REQUESTS_TIMEOUT=300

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

# LAION train/val data itself is handled by train.py at startup (the global main
# process downloads to LAION_LOCAL_DEFAULT_DIR -- see data/custom400m.py -- if it
# isn't already there; every other rank just waits on it) — nothing to pre-stage here.

# --- Running the Training Script with torchrun ---
echo "Starting distributed training script..."
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_IP: $MASTER_IP"

srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 \
    python -m torch.distributed.run \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=6 \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_IP:$MASTER_PORT \
    "$PYTHON_SCRIPT_PATH" \
    --token "$HF_TOKEN"\
    --wandb_key "$WANDB_API_KEY"


EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    echo "Python script completed successfully."
else
    echo "Python script exited with error code $EXIT_CODE."
fi

echo "Job finished."