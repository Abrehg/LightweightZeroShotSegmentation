#!/bin/bash
#SBATCH --job-name=sam3-export
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sam3-export-slurm-%j.out
#SBATCH --error=logs/sam3-export-slurm-%j.err
#SBATCH --mail-type=end,fail

# Step 1 of 3 for the SAM 3 teacher arm (CHANGES.md 7zzr): writes the TRANSFER PACK that is copied to a machine that can run SAM 3 (the cluster cannot: Python 3.9, torch 2.0.1, CUDA 11.8).
# No GPU, no model. Each entry = image + caption text + a key into the training chain (+ the dataset's mask, used afterwards only to measure agreement). Finished shards are skipped on a resubmit.
#
#   sbatch data/sam3_export.sh                                                   # the PILOT: 20,000 main + 20,000 distillation-only entries, about 2 GB, a few minutes
#   sbatch --export=ALL,MAIN_COUNT=0,REJECTED_COUNT=0,OUT=$CLUSTER_HOME/scratch/sam3_input_full data/sam3_export.sh     # everything: 11.2 M entries, about 590 GB (hours)
#
# Tunables (env): MAIN_COUNT (default 20000; 0 = all), REJECTED_COUNT (default 20000; 0 = all), OUT (default <scratch>/sam3_input_pilot), SEG_DIR, SHARD_SIZE (default 5000), WORKERS (default 8),
# PROJECT_DIR, VENV_NAME. Changing MAIN_COUNT / REJECTED_COUNT / SHARD_SIZE for an existing OUT is refused (use a new OUT).

set -uo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SCRATCH=${SCRATCH:-$CLUSTER_HOME/scratch}
SEG_DIR=${SEG_DIR:-$SCRATCH/segmentation}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
cd "$PROJECT_DIR"
mkdir -p logs
OUT=${OUT:-$SCRATCH/sam3_input_pilot}
MAIN_COUNT=${MAIN_COUNT:-20000}
REJECTED_COUNT=${REJECTED_COUNT:-20000}
SHARD_SIZE=${SHARD_SIZE:-5000}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-4}}
echo "=== $(date) export -> $OUT (main $MAIN_COUNT, rejected $REJECTED_COUNT, shard $SHARD_SIZE, $WORKERS workers) ==="

run_worker() {
    python data/sam3_labels.py export --seg-dir "$SEG_DIR" --out "$OUT" --main-count "$MAIN_COUNT" --rejected-count "$REJECTED_COUNT" --shard-size "$SHARD_SIZE" --worker "$1" --workers "$WORKERS"
}
# worker 0 writes export_meta.json first (and refuses a different plan); the others start once it exists
run_worker 0 &
PIDS=($!)
for _ in $(seq 1 120); do [ -e "$OUT/export_meta.json" ] && break; sleep 1; done
for ((w = 1; w < WORKERS; w++)); do
    run_worker "$w" &
    PIDS+=($!)
done
RC=0
for p in "${PIDS[@]}"; do wait "$p" || RC=1; done
if [ "$RC" -ne 0 ]; then echo "=== $(date) a worker failed; resubmit to redo only the unfinished shards ==="; exit 1; fi
echo "=== $(date) done: $(ls -d "$OUT"/shard_* | wc -l) shards, $(du -sh "$OUT" | cut -f1) ==="
echo "Next: copy $OUT to the SAM 3 machine (rsync -av) and run data/sam3_labels.py check, then label (see the header of data/sam3_labels.py)."
