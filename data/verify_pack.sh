#!/bin/bash
#SBATCH --job-name=seg-verify
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/seg-verify-slurm-%j.out
#SBATCH --error=logs/seg-verify-slurm-%j.err
#SBATCH --mail-type=end,fail

# Verifies <seg>/pack (every record of both splits, a sample of images decoded, every training image tested against the validation images) and, with the
# default FIX_OVERLAP=1, drops from the VALIDATION split any image that also appears in training (the 400 GB training pack is not touched; the original
# validation pack is kept as pack/val_before_overlap_fix.*). About 20 minutes on 16 CPUs for 7 million records.
#   sbatch data/verify_pack.sh
# Tunables (env): SEG_DIR, FIX_OVERLAP (1 default, 0 = fail instead), JOBS (default 16), PROJECT_DIR, VENV_NAME.

set -uo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export OMP_NUM_THREADS=1
cd "$PROJECT_DIR"
mkdir -p logs
ARGS=(--data-dir "$SEG_DIR" --jobs "${JOBS:-${SLURM_CPUS_PER_TASK:-4}}")
[ "${FIX_OVERLAP:-1}" = "1" ] && ARGS+=(--fix-overlap)
echo "=== $(date) verifying $SEG_DIR/pack ==="
python data/verify_segmentation_dataset.py "${ARGS[@]}"
rc=$?
echo "=== $(date) exit code $rc ==="
exit $rc
