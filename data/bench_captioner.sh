#!/bin/bash
#SBATCH --job-name=bench-caption
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/bench-caption-slurm-%j.out
#SBATCH --error=logs/bench-caption-slurm-%j.err
#SBATCH --mail-type=end,fail

# Measures the real captioner on one V100: captions per second for several batch sizes and generation settings, where the time goes,
# and what each means for a shard and for the whole 500K sample. About 20 to 30 minutes. See data/bench_captioner.py.
#
#   sbatch --export=ALL,VENV_NAME=segEnv,BLIP_LOCAL_DIR=$CLUSTER_HOME/scratch/models/instructblip-flan-t5-xl data/bench_captioner.sh
#   sbatch --export=ALL,...,BATCH_SIZES=1,16,64,SETTINGS=approved data/bench_captioner.sh        # a shorter run
#
# Uses 4 CPUs like the real captioning tasks, because on these nodes the CPU is part of what is being measured.
set -euo pipefail

[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4

python "$PROJECT_DIR/data/check_env.py" --need blip || { echo "Error: $VENV_NAME cannot run the captioner."; exit 1; }
ARGS=(--src "${SRC:-$SEG_DIR/raw/sa1b/gpu_shards/shard_00/val.json.gz}" --batch-sizes "${BATCH_SIZES:-1,8,16,32,64}" --settings "${SETTINGS:-approved,short75,short32,short32_greedy}"
      --out "$PROJECT_DIR/bench_captioner_${SLURM_JOB_ID:-local}.json")
[ -n "${BLIP_LOCAL_DIR:-}" ] && ARGS+=(--model-dir "$BLIP_LOCAL_DIR")

cd "$PROJECT_DIR"
echo "=== $(date) host=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python data/bench_captioner.py "${ARGS[@]}"
echo "=== $(date) done ==="
