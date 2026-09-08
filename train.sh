#!/bin/bash
#SBATCH --mail-user=surata@rpi.edu
#SBATCH --mail-type=end,fail
#SBATCH --job-name=sam_clip_training
#SBATCH --output=slurm-%A.%a.out
#SBATCH --error=slurm-%A.%a.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:6
#SBATCH --time=48:00:00
#SBATCH --qos=dcs-48hr

# --- User-configurable ---
PROJECT_DIR="/gpfs/u/home/ZSIS/ZSISsrtk/barn/img_research"
PYTHON_SCRIPT_NAME="train.py"
VENV_NAME="visEnv"
HF_TOKEN=""
WANDB_API_KEY=""

# --- Sanity Checks ---
if [ -z "$HF_TOKEN" ] || [ "$HF_TOKEN" = "_" ]; then
    echo "Error: Set HF_TOKEN to your actual HuggingFace token."
    exit 1
fi

if [ -z "$WANDB_API_KEY" ] || [ "$WANDB_API_KEY" = "_" ]; then
    echo "Error: Set WANDB_API_KEY to your actual Weights & Biases API key."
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

# --- LAION data location & subset size ---
# The extracted 40-shard corpus (~40M pairs) plus the assembled train.jsonl.gz /
# val.jsonl.gz live here. This is the canonical scratch path; data/custom400m.py's
# default (/gpfs/u/home/ZSIS/ZSISsrtk/scratch/laion) resolves to the same place via
# the ~/scratch symlink, but set it explicitly so the run doesn't depend on that.
export LAION_LOCAL_DIR=/gpfs/u/scratch/ZSIS/ZSISsrtk/laion
# Records loaded into RAM per rank (reader is not lazy yet); must be <= the count
# in train.jsonl.gz. Build it with data/assemble_laion_subset.sh first. Raise once
# an indexed/lazy LAIONDataset lands and full-40M training is wanted.
export LAION_TOTAL_SAMPLES=1000000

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