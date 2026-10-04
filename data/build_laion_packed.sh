#!/bin/bash
#SBATCH --job-name=laion-pack
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --output=laion-pack-slurm-%A_%a.out
#SBATCH --error=laion-pack-slurm-%A_%a.err
#SBATCH --mail-user=surata@rpi.edu
#SBATCH --mail-type=end,fail

# Packs the full sharded LAION corpus into data/build_laion_packed.py's mmap
# binary format so LAIONDataset can train on all ~40M pairs without loading them
# into RAM. See that file's header.
#
#   Phase 1 -- pack shards (pass the array on the command line):
#       sbatch --array=0-38%8 data/build_laion_packed.sh
#
#   Phase 2 -- manifest + perm + val + .done markers (NO --array; single task):
#       sbatch --export=ALL,FINALIZE=1 data/build_laion_packed.sh
#       # add FORCE=1 to also rebuild val.jsonl.gz:
#       sbatch --export=ALL,FINALIZE=1,FORCE=1 data/build_laion_packed.sh
#
# Do NOT pass --array with FINALIZE=1. If you do, this script still only lets
# array task 0 run finalize (the rest exit 0 immediately) -- but just omit it.
#
# Disk: the pack/ tree is ~560-580 GB (roughly the size of the gzip shards).
# The gzip shards are only read, never modified.
#
# Tunables (env): DATA_DIR, VAL_SHARD, VAL_RECORDS, FORCE=1

set -euo pipefail

DATA_DIR=${DATA_DIR:-/gpfs/u/scratch/ZSIS/ZSISsrtk/laion}
VAL_SHARD=${VAL_SHARD:-39}
VAL_RECORDS=${VAL_RECORDS:-40000}
PROJECT_DIR=${PROJECT_DIR:-/gpfs/u/home/ZSIS/ZSISsrtk/barn/img_research}
VENV_NAME=${VENV_NAME:-visEnv}

export PATH="/gpfs/u/home/ZSIS/ZSISsrtk/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
FORCE_FLAG=""
[ "${FORCE:-0}" = "1" ] && FORCE_FLAG="--force"

cd "$PROJECT_DIR"
echo "=== $(date) DATA_DIR=$DATA_DIR ==="

if [ "${FINALIZE:-0}" = "1" ]; then
    # Guard against an accidental `sbatch --array=... --export=...,FINALIZE=1`:
    # 39 concurrent finalizers racing on train.perm / manifest.json is not wanted.
    if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [ "${SLURM_ARRAY_TASK_ID}" != "0" ]; then
        echo "FINALIZE=1 with array task ${SLURM_ARRAY_TASK_ID} != 0 -- nothing to do"
        exit 0
    fi
    echo "phase 2: finalize (force=${FORCE:-0})"
    python data/build_laion_packed.py --data-dir "$DATA_DIR" --finalize \
        --val-shard "$VAL_SHARD" --val-records "$VAL_RECORDS" $FORCE_FLAG
    echo "=== resulting files ==="
    ls -la "$DATA_DIR/pack" "$DATA_DIR"/val.jsonl.gz*
else
    SHARD="${SLURM_ARRAY_TASK_ID:-${SHARD:?pass --array=0-38%8 (phase 1) or --export=ALL,FINALIZE=1 (phase 2)}}"
    echo "phase 1: pack shard $SHARD"
    python data/build_laion_packed.py --data-dir "$DATA_DIR" --shard "$SHARD" \
        --val-shard "$VAL_SHARD" $FORCE_FLAG
fi
echo "=== $(date) done ==="
