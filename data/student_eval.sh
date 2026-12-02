#!/bin/bash
#SBATCH --job-name=student-eval
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/student-eval-slurm-%j.out
#SBATCH --error=logs/student-eval-slurm-%j.err
#SBATCH --mail-type=end,fail

# Is the teacher's influence on the distilled student real? (CHANGES.md 7zzy; data/student_eval.py has the full description.) Quality against the truth, how closely each student follows the teacher
# beyond the truth (including whether they share the teacher's ERRORS), use of the text (a wrong caption), and the Prior readout, on the 1,200 validation frames, from the saved checkpoints. One GPU,
# about 10 minutes; read-only. Writes diagnostics/student_eval_<time>.json.
#
#   sbatch data/student_eval.sh                                                     # the best checkpoints of scratch/weights_seg_v2
#   sbatch --export=ALL,WHICH=final data/student_eval.sh                            # the last checkpoints instead
#   sbatch --export=ALL,CHECKPOINT_DIR=<folder of another run> data/student_eval.sh
#
# Tunables (env): CHECKPOINT_DIR (default <scratch>/weights_seg_v2), WHICH (best | final), MAX_SAMPLES (default 1200), SAM_VARIANT (default grid28: must be the training run's), SEG_DIR, TEACHER_DIR,
# PROJECT_DIR, VENV_NAME.

set -uo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SCRATCH=${SCRATCH:-$CLUSTER_HOME/scratch}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export SAM_VARIANT=${SAM_VARIANT:-grid28} OMP_NUM_THREADS=4
cd "$PROJECT_DIR" || exit 1
mkdir -p logs diagnostics
echo "=== $(date) student_eval: checkpoints ${CHECKPOINT_DIR:-$SCRATCH/weights_seg_v2} (${WHICH:-best}), SAM_VARIANT=$SAM_VARIANT ==="
python data/student_eval.py --checkpoint-dir "${CHECKPOINT_DIR:-$SCRATCH/weights_seg_v2}" --teacher-dir "${TEACHER_DIR:-$PROJECT_DIR/weights}" \
    --seg-dir "${SEG_DIR:-$SCRATCH/segmentation}" --which "${WHICH:-best}" --max-samples "${MAX_SAMPLES:-1200}"
echo "=== $(date) done (exit $?) ==="
