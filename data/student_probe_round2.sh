#!/bin/bash
#SBATCH --job-name=seg-student-probe2
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=03:00:00
#SBATCH --output=logs/seg-student-probe2-slurm-%j.out
#SBATCH --error=logs/seg-student-probe2-slurm-%j.err
#SBATCH --mail-type=end,fail

# ROUND 2 of the student probe (see the ROUND2 block of data/student_probe.py and CHANGES.md 7zzj / 7zzk): after round 1 only AdamW at lr 1e-4 left the position-prior plateau and the lowest rate
# tried won. Twelve runs of 12,000 steps x batch 32 (384,000 samples, about 6% of an epoch), two per GPU: AdamW (decay on the matrices only, 0.01) at lr 2e-4, 1e-4, 5e-5, 3e-5 and 1e-5; lr 1e-4 with no
# decay, with ten times the decay, and with a second seed; the NO-TEACHER ablation at lr 1e-4 and 5e-5; and a PROBE-ONLY initialisation of the token/position embeddings (std 0.02 instead of 1) at lr 1e-4 and
# 3e-4. The teacher masks are cached already (a no-op check here), so the job is about 50 to 70 minutes (a round-1 run of 6,000 steps took 11 to 13 minutes).
#
#   sbatch data/student_probe_round2.sh
#   sbatch --export=ALL,STEPS=6000 data/student_probe_round2.sh       # the same runs at round 1's horizon (comparable one to one with round 1)
#
# Same tunables as data/student_probe.sh (CHECKPOINT_DIR is the finished decoder run, default <scratch>/weights_seg_v2). The report ends with the STUDENT_OPT / STUDENT_LR /
# STUDENT_WEIGHT_DECAY of the best distilled and ablation runs.
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
export CONFIGS=${CONFIGS:-round2}
export STEPS=${STEPS:-12000}
export EVAL_AT=${EVAL_AT:-1000,2000,4000,6000,8000,10000}
export OUT_DIR=${OUT_DIR:-$PROJECT_DIR/diagnostics/student_probe2_$(date +%m%d_%H%M)}
exec bash "$PROJECT_DIR/data/student_probe.sh"
