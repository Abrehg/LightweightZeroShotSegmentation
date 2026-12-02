#!/bin/bash
#SBATCH --job-name=seg-rawcheck
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/seg-rawcheck-slurm-%j.out
#SBATCH --error=logs/seg-rawcheck-slurm-%j.err
#SBATCH --mail-type=end,fail

# Reads every extracted SA-1B / SA-V file end to end (gzip integrity), checks each JSON array is closed, and compares the record
# counts with AIMOS_HANDOFF_V2.md (SA-1B: 11,255,988 train + 2,000 val in 30 shards; SA-V: 1,647,732 records in five worker files).
# data/prep_segmentation.sh only proves the files match the zips; this proves what is inside them.
# CPU only; the full read needs only the standard library. Exits non-zero on any problem.
# About 30 MB/s of compressed data per core was measured on AiMOS (job 4858939), so the SA-1B part (653 GB in 60 files) takes about
# 653 GB / (16 x 30 MB/s) = 23 minutes at JOBS=16, plus the structure sample; SA-V (162 GB in 10 files, five of them 28 to 34 GB) is paced by its
# largest files, about 20 minutes. Allow 1.5 hours for both.
# A run with ONLY=sav or ONLY=sa1b writes RAW_CHECK_sav.json / RAW_CHECK_sa1b.json and leaves RAW_CHECK.json alone. The first delivery's
# report is RAW_CHECK_sample500k.json.
#
#   sbatch --export=ALL,ONLY=sa1b data/check_raw_segmentation.sh       # the new full pool (SA-V was already checked: RAW_CHECK_sav.json)
#   sbatch data/check_raw_segmentation.sh                              # both
#   sbatch --export=ALL,ONLY=sa1b,SA1B_TRAIN=500000 data/check_raw_segmentation.sh     # a different delivery, with its own counts
#
# It also parses the first SAMPLE records (default 100) of every file and checks their structure; Pillow (in segEnv) lets it decode images and masks too.
#
# Tunables (env): ONLY (sa1b|sav|all), JOBS (default 16), SAMPLE (default 100, 0 = skip), SA1B_TRAIN / SA1B_VAL / SA1B_SHARDS (expected counts),
# SEG_DIR, PROJECT_DIR, VENV_NAME.

set -euo pipefail

[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"

cd "$PROJECT_DIR"
echo "=== $(date) host=$(hostname) SEG_DIR=$SEG_DIR ==="
ARGS=(--seg-dir "$SEG_DIR" --only "${ONLY:-all}" --jobs "${JOBS:-16}" --sample "${SAMPLE:-100}")
[ -n "${SA1B_TRAIN:-}" ] && ARGS+=(--sa1b-train "$SA1B_TRAIN")
[ -n "${SA1B_VAL:-}" ] && ARGS+=(--sa1b-val "$SA1B_VAL")
[ -n "${SA1B_SHARDS:-}" ] && ARGS+=(--sa1b-shards "$SA1B_SHARDS")
python data/check_raw_segmentation.py "${ARGS[@]}"
echo "=== $(date) done ==="
