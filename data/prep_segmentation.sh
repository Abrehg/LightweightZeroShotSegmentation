#!/bin/bash
#SBATCH --job-name=seg-prep
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/seg-prep-slurm-%j.out
#SBATCH --error=logs/seg-prep-slurm-%j.err
#SBATCH --mail-type=end,fail

# Unpacks SA1B_transfer.zip (653 GB: the full pool, 11,257,988 images in 30 shards) and SAV_transfer.zip (162 GB) from scratch into the
# layout the later stages expect, checking every file's CRC as it is written. CPU only. See data/prep_segmentation.py.
#
#   sbatch data/prep_segmentation.sh
#   sbatch --export=ALL,ONLY=sa1b data/prep_segmentation.sh     # just one zip (SA-V is already unpacked and verified)
#   sbatch --export=ALL,DEEP=1 data/prep_segmentation.sh        # also gunzip-test every file (reads it all again; data/check_raw_segmentation.sh does this better)
#
# Needs about 653 GB free in scratch for SA-1B (815 GB for both) on top of the zips. Safe to resubmit if it is cut off: finished files are
# skipped and partial ones rewritten. The zips are left in place; delete them yourself after a successful run if you want the space back.
# The 'verified' flag for a dataset in MANIFEST.json is cleared when extraction starts and set again only after the files validate, so
# the caption step cannot start on a half-unpacked dataset. It extracts into raw/sa1b (and raw/sav), so move any older raw/sa1b aside first.
#
# Tunables (env): SEG_DIR, SA1B_ZIP, SAV_ZIP, ONLY (sa1b|sav|all), DEEP=1, PROJECT_DIR, VENV_NAME.

set -euo pipefail

[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
ONLY=${ONLY:-all}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}

export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"

case "$ONLY" in
    sa1b|sav|all) ;;
    *) echo "Error: ONLY must be sa1b, sav, or all (got '$ONLY')."; exit 1 ;;
esac

ARGS=(--seg-dir "$SEG_DIR" --only "$ONLY")
[ -n "${SA1B_ZIP:-}" ] && ARGS+=(--sa1b-zip "$SA1B_ZIP")
[ -n "${SAV_ZIP:-}" ] && ARGS+=(--sav-zip "$SAV_ZIP")
[ "${DEEP:-0}" = "1" ] && ARGS+=(--deep)

cd "$PROJECT_DIR"
echo "=== $(date) SEG_DIR=$SEG_DIR ONLY=$ONLY DEEP=${DEEP:-0} ==="
python data/prep_segmentation.py "${ARGS[@]}"
echo "=== resulting top level ==="
ls -la "$SEG_DIR"
echo "=== $(date) done ==="
