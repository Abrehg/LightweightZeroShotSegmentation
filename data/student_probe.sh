#!/bin/bash
#SBATCH --job-name=seg-student-probe
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=logs/seg-student-probe-slurm-%j.out
#SBATCH --error=logs/seg-student-probe-slurm-%j.err
#SBATCH --mail-type=end,fail

# Probes the STUDENT's optimizer (Adam with L2 decay at lr 0.00925 today) on the real data, ONE job on ONE node (six V100). See the header of data/student_probe.py for the why.
#   1. sample cache  (seconds: it is the cache of data/decoder_probe.sh, already on scratch; built here only if it is missing, 15 to 25 minutes)
#   2. teacher cache (about 5 to 10 minutes, once per teacher checkpoint): the finished decoder (the best checkpoint in CHECKPOINT_DIR) run over the 64,000 + 1,200 cached samples, six
#      shards in parallel; its masks are stored next to the samples (about 6.5 GB) and reused by every configuration and every later run
#   3. run           (about 15 to 30 minutes): twelve configurations of 6,000 steps x batch 32 (192,000 samples), two per GPU, plus three reference rows (the teacher on the same inputs, a
#      position prior, an untrained student); every configuration sees the same samples in the same order
#   4. report: one table, written to <repo>/diagnostics/student_probe_<time>/report.txt and printed at the end of this job's log, ending with the STUDENT_OPT / STUDENT_LR /
#      STUDENT_WEIGHT_DECAY of the best distilled configuration
#
#   sbatch data/student_probe.sh
#   sbatch --export=ALL,CONFIGS=d-adam-l2-current,d-adamw-lr1e-3,s-adamw-lr1e-3 data/student_probe.sh       # only some of them
#   sbatch --export=ALL,STEPS=12000 data/student_probe.sh                                                   # longer
#
# Tunables (env): CONFIGS (default all = round 1; round2 = data/student_probe_round2.sh), STEPS (6000), EVAL_AT (500,1000,2000,4000), BATCH (32), CHECKPOINT_DIR (the finished decoder run, default <scratch>/weights_seg_v2),
# SAM_VARIANT (the teacher's design, default grid28: it must be the one that run used), CACHE_DIR, OUT_DIR, TEACHER_DIR (CLIP text and Prior, only used if the sample cache must be built),
# SEG_DIR, PROJECT_DIR, VENV_NAME. Reads the pack and the weights; writes only under CACHE_DIR (the two teacher files and their markers) and OUT_DIR.

set -uo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
CACHE_DIR=${CACHE_DIR:-$(dirname "$SEG_DIR")/probe_cache}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-$(dirname "$SEG_DIR")/weights_seg_v2}
TEACHER_DIR=${TEACHER_DIR:-$PROJECT_DIR/weights}
SAM_VARIANT=${SAM_VARIANT:-grid28}
OUT_DIR=${OUT_DIR:-$PROJECT_DIR/diagnostics/student_probe_$(date +%m%d_%H%M)}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export OMP_NUM_THREADS=4
cd "$PROJECT_DIR"
mkdir -p logs diagnostics "$OUT_DIR"

python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "Error: no CUDA device visible to torch."; exit 1; }
if ! ls "$CHECKPOINT_DIR"/sam_decoder_best_epoch_* >/dev/null 2>&1 && ! ls "$CHECKPOINT_DIR"/sam_decoder_epoch_* >/dev/null 2>&1; then
    echo "Error: no sam_decoder checkpoint in $CHECKPOINT_DIR (the finished decoder run, the teacher). Set CHECKPOINT_DIR."; exit 1
fi
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=',' read -ra DEVS <<< "$CUDA_VISIBLE_DEVICES"
elif [ -n "${SLURM_GPUS_ON_NODE:-}" ]; then DEVS=($(seq 0 $((SLURM_GPUS_ON_NODE - 1))))
else DEVS=(0 1 2 3 4 5); fi
G=${#DEVS[@]}
echo "=== $(date) host=$(hostname) $G GPU(s); cache=$CACHE_DIR teacher=$CHECKPOINT_DIR ($SAM_VARIANT) out=$OUT_DIR ==="
TARGS=(--cache-dir "$CACHE_DIR" --checkpoint-dir "$CHECKPOINT_DIR" --teacher-variant "$SAM_VARIANT")

echo "=== $(date) 1/4 sample cache ==="
CUDA_VISIBLE_DEVICES=${DEVS[0]} python data/decoder_probe.py cache --cache-dir "$CACHE_DIR" --seg-dir "$SEG_DIR" --teacher-dir "$TEACHER_DIR" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" || { echo "=== sample cache failed ==="; exit 1; }

echo "=== $(date) 2/4 teacher cache ==="
if CUDA_VISIBLE_DEVICES=${DEVS[0]} python data/student_probe.py teacher-cache "${TARGS[@]}" --check; then
    echo "teacher masks already cached for this checkpoint"
else
    CUDA_VISIBLE_DEVICES=${DEVS[0]} python data/student_probe.py teacher-cache "${TARGS[@]}" --init-only --shards "$G" || { echo "=== teacher cache init failed ==="; exit 1; }
    PIDS=()
    for ((g = 0; g < G; g++)); do
        CUDA_VISIBLE_DEVICES=${DEVS[$g]} python data/student_probe.py teacher-cache "${TARGS[@]}" --shard "$g" --shards "$G" \
            > "logs/seg-student-probe-slurm-${SLURM_JOB_ID:-local}.teacher$g.log" 2>&1 &
        PIDS+=($!)
    done
    TFAIL=0
    for k in "${!PIDS[@]}"; do wait "${PIDS[$k]}" || { echo "teacher shard $k FAILED (see logs/seg-student-probe-slurm-${SLURM_JOB_ID:-local}.teacher$k.log)"; TFAIL=1; }; done
    [ "$TFAIL" = "0" ] || { echo "=== teacher cache failed ==="; exit 1; }
fi

echo "=== $(date) 3/4 run: ${CONFIGS:-all} on $G worker(s) ==="
PIDS=()
for ((g = 0; g < G; g++)); do
    CUDA_VISIBLE_DEVICES=${DEVS[$g]} python data/student_probe.py run "${TARGS[@]}" --out-dir "$OUT_DIR" --configs "${CONFIGS:-all}" --worker "$g" --workers "$G" \
        --steps "${STEPS:-6000}" --batch "${BATCH:-32}" --eval-at "${EVAL_AT:-500,1000,2000,4000}" > "logs/seg-student-probe-slurm-${SLURM_JOB_ID:-local}.gpu$g.log" 2>&1 &
    PIDS+=($!)
done
FAIL=0
for k in "${!PIDS[@]}"; do wait "${PIDS[$k]}" || { echo "worker $k FAILED (see logs/seg-student-probe-slurm-${SLURM_JOB_ID:-local}.gpu$k.log)"; FAIL=1; }; done

echo "=== $(date) 4/4 report ==="
python data/student_probe.py report --out-dir "$OUT_DIR" | tee "$OUT_DIR/report.txt"
echo "=== $(date) done (exit $FAIL): $OUT_DIR ==="
exit $FAIL
