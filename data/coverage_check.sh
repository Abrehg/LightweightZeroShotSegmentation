#!/bin/bash
#SBATCH --job-name=seg-coverage
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/seg-coverage-slurm-%j.out
#SBATCH --error=logs/seg-coverage-slurm-%j.err
#SBATCH --mail-type=end,fail

# Is there a COVERAGE gap? Scores the decoder of job 4923716 on the 300 masks you labeled in the first review (100 ordinary 'kept' masks, 200 that the first captioner's rules or judge rejected, 167 of
# which also have a review_v3 recaption), with your gold captions, the original captions, the recaptions and a wrong caption as the control; see the header of data/coverage_check.py for the why and for
# how to read it (CHANGES.md 7zzj / 7zzk). One GPU. Streaming the records out of five verified shards is most of the time (about 8 minutes a shard over a laptop's network mount, minutes here); the
# decoded records are kept in <scratch>/probe_cache/coverage_records.pt so that a rerun reads nothing. Read-only apart from that file and one small JSON under diagnostics/.
#
#   sbatch data/coverage_check.sh
#
# Tunables (env): CHECKPOINT_DIR (the finished decoder run, default <scratch>/weights_seg_v2), SAM_VARIANT (default grid28), SEG_DIR, TEACHER_DIR (CLIP text and Prior), PROJECT_DIR, VENV_NAME.

set -uo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
SCRATCH=$(dirname "$SEG_DIR")
CHECKPOINT_DIR=${CHECKPOINT_DIR:-$SCRATCH/weights_seg_v2}
TEACHER_DIR=${TEACHER_DIR:-$PROJECT_DIR/weights}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export OMP_NUM_THREADS=4
cd "$PROJECT_DIR"
mkdir -p logs diagnostics "$SCRATCH/probe_cache"

python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "Error: no CUDA device visible to torch."; exit 1; }
echo "=== $(date) host=$(hostname) decoder=$CHECKPOINT_DIR (${SAM_VARIANT:-grid28}) seg=$SEG_DIR ==="
python -u data/coverage_check.py --device cuda --seg-dir "$SEG_DIR" --teacher-dir "$TEACHER_DIR" --checkpoint-dir "$CHECKPOINT_DIR" --variant "${SAM_VARIANT:-grid28}" \
    --records-cache "$SCRATCH/probe_cache/coverage_records.pt"
echo "=== $(date) done (exit $?) ==="
