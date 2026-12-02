#!/bin/bash
#SBATCH --job-name=seg-student-probe3
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=03:00:00
#SBATCH --output=logs/seg-student-probe3-slurm-%j.out
#SBATCH --error=logs/seg-student-probe3-slurm-%j.err
#SBATCH --mail-type=end,fail

# ROUND 3 of the student probe: does the teacher influence the student now? (ROUND3 block of data/student_probe.py, CHANGES.md 7zzm.) Round 2 found no difference between the distilled student and the
# no-teacher ablation. Twelve runs of 12,000 steps x batch 32, two per GPU, about 50 to 70 minutes (round 2 took 45): the padding mask on every run; the no-teacher control (two seeds) against the
# original L1 teacher term, the new Prior readout (two seeds), the readout alone, a soft-label mask term, both, readout weights 0.3 / 1 / 3, and the readout recipe and its control at lr 5e-5. The report
# ends with a TEACHER INFLUENCE table (gain over the control, the step at which the plateau ended, gradient strength and direction of the teacher's terms against the truth term). The Prior grids come
# from the sample cache that is on scratch already and the teacher masks from the teacher cache of round 1 (a no-op check here).
#
#   sbatch data/student_probe_round3.sh
#
# Same tunables as data/student_probe.sh (CHECKPOINT_DIR is the finished decoder run, default <scratch>/weights_seg_v2).
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
export CONFIGS=${CONFIGS:-round3}
export STEPS=${STEPS:-12000}
export EVAL_AT=${EVAL_AT:-1000,2000,4000,6000,8000,10000}
export OUT_DIR=${OUT_DIR:-$PROJECT_DIR/diagnostics/student_probe3_$(date +%m%d_%H%M)}
exec bash "$PROJECT_DIR/data/student_probe.sh"
