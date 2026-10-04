#!/bin/bash
#SBATCH --job-name=seg-caption
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=seg-caption-slurm-%j.out
#SBATCH --error=seg-caption-slurm-%j.err
#SBATCH --mail-user=surata@rpi.edu
#SBATCH --mail-type=end,fail

# Captions the train/val split files built by data/build_seg_subset.sh, using
# populate_segmentation_dataset.py's InstructBLIP caption pass (4 personas per
# mask). Expect several GPU-days for the default subset, so this is meant to be
# resubmitted: each run resumes from the last checkpoint.
#
# Workflow (review happens between stages, by you):
#   1. Generate raw captions. Resubmit until the job reports both files done:
#        sbatch data/caption_seg_subset.sh
#        sbatch --export=ALL,MODE=generate data/caption_seg_subset.sh   # same thing
#      Check progress any time with:
#        python data/populate_segmentation_dataset.py --data-dir "$DATA_DIR" --status
#   2. Review the raw caption text inside train.json.gz / val.json.gz.
#   3. Tokenize the reviewed text (fast, no model load):
#        sbatch --export=ALL,MODE=tokenize data/caption_seg_subset.sh
#
# MODE=generate never tokenizes, so a resumed job can't touch captions you haven't
# reviewed yet. CHECKPOINT_EVERY bounds how much work a walltime cutoff can lose.
#
# Tunables (env): DATA_DIR, MODE (generate|tokenize), CHECKPOINT_EVERY,
# MAX_MASKS_PER_IMAGE (0 = every mask; K = largest K per image), PROJECT_DIR, VENV_NAME.
#   e.g. sbatch --export=ALL,MAX_MASKS_PER_IMAGE=1 data/caption_seg_subset.sh

set -euo pipefail

DATA_DIR=${DATA_DIR:-/gpfs/u/home/ZSIS/ZSISsrtk/scratch/segmentation}
MODE=${MODE:-generate}
CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-500}
MAX_MASKS_PER_IMAGE=${MAX_MASKS_PER_IMAGE:-0}   # 0 = caption every mask
PROJECT_DIR=${PROJECT_DIR:-/gpfs/u/home/ZSIS/ZSISsrtk/barn/img_research}
VENV_NAME=${VENV_NAME:-visEnv}

export PATH="/gpfs/u/home/ZSIS/ZSISsrtk/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"

case "$MODE" in
    generate|tokenize) ;;
    *) echo "Error: MODE must be generate or tokenize (got '$MODE')."; exit 1 ;;
esac

for f in train.json.gz val.json.gz; do
    [ -f "$DATA_DIR/$f" ] || { echo "Error: $DATA_DIR/$f not found. Run build_seg_subset.sh first."; exit 1; }
done

# Preflight: fail fast on a missing dependency or no GPU, not hours in.
python -c "import torch, transformers, pycocotools, torchvision" || {
    echo "Error: required packages missing in $VENV_NAME. Install data/requirements-segmentation.txt."; exit 1; }
if [ "$MODE" != "tokenize" ]; then
    python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || {
        echo "Error: no CUDA device visible to torch (MODE=$MODE needs a GPU)."; exit 1; }
fi

cd "$PROJECT_DIR"
echo "=== $(date) DATA_DIR=$DATA_DIR MODE=$MODE CHECKPOINT_EVERY=$CHECKPOINT_EVERY ==="

python data/populate_segmentation_dataset.py \
    --data-dir "$DATA_DIR" \
    --device cuda \
    --caption-mode "$MODE" \
    --checkpoint-every "$CHECKPOINT_EVERY" \
    --max-masks-per-image "$MAX_MASKS_PER_IMAGE" \
    --no-zip

echo "=== status ==="
python data/populate_segmentation_dataset.py --data-dir "$DATA_DIR" --status
echo "=== $(date) done ==="
