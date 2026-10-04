#!/bin/bash
#SBATCH --job-name=seg-subset
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=seg-subset-slurm-%j.out
#SBATCH --error=seg-subset-slurm-%j.err
#SBATCH --mail-user=surata@rpi.edu
#SBATCH --mail-type=end,fail

# Builds train.json.gz / val.json.gz for the segmentation loader from the full
# pool.jsonl.gz, via data/build_seg_subset.py (one streaming pass, reservoir-
# sampled, damaged gzip members skipped). CPU only -- no GPU needed.
#
#   sbatch data/build_seg_subset.sh
#   sbatch --export=ALL,TRAIN_SIZE=50000,VAL_SIZE=5000 data/build_seg_subset.sh
#   sbatch --export=ALL,POOL="/path/a.jsonl.gz /path/b.jsonl.gz" data/build_seg_subset.sh
#   sbatch --export=ALL,STRICT=1 data/build_seg_subset.sh   # abort on any damaged member
#
# Tunables (env): POOL (space-separated list), OUT_DIR, TRAIN_SIZE, VAL_SIZE, SEED,
# STRICT=1, PROJECT_DIR, VENV_NAME.

set -euo pipefail

POOL=${POOL:-/gpfs/u/scratch/ZSIS/ZSISsrtk/FINAL_pool.jsonl.gz}
OUT_DIR=${OUT_DIR:-/gpfs/u/home/ZSIS/ZSISsrtk/scratch/segmentation}
TRAIN_SIZE=${TRAIN_SIZE:-20000}
VAL_SIZE=${VAL_SIZE:-2000}
SEED=${SEED:-42}
STRICT=${STRICT:-0}
PROJECT_DIR=${PROJECT_DIR:-/gpfs/u/home/ZSIS/ZSISsrtk/barn/img_research}
VENV_NAME=${VENV_NAME:-visEnv}

export PATH="/gpfs/u/home/ZSIS/ZSISsrtk/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"

read -ra POOL_FILES <<< "$POOL"
for f in "${POOL_FILES[@]}"; do
    [ -f "$f" ] || { echo "Error: pool file not found: $f"; exit 1; }
done

STRICT_FLAG=""
[ "$STRICT" = "1" ] && STRICT_FLAG="--strict"

cd "$PROJECT_DIR"
echo "=== $(date) pool: ${POOL_FILES[*]} ==="
echo "=== out: $OUT_DIR  train=$TRAIN_SIZE val=$VAL_SIZE seed=$SEED strict=$STRICT ==="

python data/build_seg_subset.py \
    --pool "${POOL_FILES[@]}" \
    --out-dir "$OUT_DIR" \
    --train-size "$TRAIN_SIZE" --val-size "$VAL_SIZE" --seed "$SEED" \
    $STRICT_FLAG

echo "=== resulting files ==="
ls -la "$OUT_DIR"/train.json.gz "$OUT_DIR"/val.json.gz
echo "=== $(date) done ==="
