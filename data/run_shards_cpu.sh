#!/bin/bash
#SBATCH --job-name=seg-shards-cpu
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/seg-shards-cpu-slurm-%j.out
#SBATCH --error=logs/seg-shards-cpu-slurm-%j.err
#SBATCH --mail-type=end,fail

# CPU stages for many shards inside ONE job, WORKERS shards at a time (the account may run only 2 to 3 jobs at once, so a 30-task array ran 2 at a time).
#
#   sbatch --export=ALL,TASK=tokenize,SHARDS="0-29" data/run_shards_cpu.sh           # token ids in place on verified/sa1b/shard_NN (about 30 min a shard, 16 at a time)
#   sbatch --export=ALL,TASK=rethreshold,SHARDS="0-29",COHERENT_MIN=0.6,BACKGROUND_MAX=0.4,DST_ROOT=$CLUSTER_HOME/scratch/segmentation/verified_t2/sa1b \
#          data/run_shards_cpu.sh       # new thresholds from the stored probabilities into a NEW folder (no model); tokenize THAT folder next (VERIFIED_ROOT=...)
#
# Per-shard logs: logs/seg-shards-cpu-slurm-<jobid>.shard<NN>.log. Exit status is non-zero if any shard failed; resubmit the same command to continue
# (finished work is skipped). Tunables (env): TASK (tokenize | rethreshold), SHARDS (required), WORKERS (default: the job's CPUs, at most 16), VERIFIED_ROOT
# (tokenize: which verified folder to work on), DST_ROOT / COHERENT_MIN / BACKGROUND_MAX (rethreshold), SEG_DIR, VENV_NAME, PROJECT_DIR.

set -uo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
cd "$PROJECT_DIR"
mkdir -p logs
TASK=${TASK:-tokenize}
case "$TASK" in
    tokenize)    export MODE=tokenize; PER_SHARD="$PROJECT_DIR/data/caption_segmentation.sh" ;;
    rethreshold) export RETHRESHOLD=1; PER_SHARD="$PROJECT_DIR/data/judge_captions.sh"
                 [ -n "${DST_ROOT:-}" ] || { echo "Error: TASK=rethreshold needs DST_ROOT (a new folder; it never overwrites the verified copy)."; exit 1; } ;;
    *) echo "Error: TASK must be tokenize or rethreshold (got '$TASK')."; exit 1 ;;
esac
if [ -z "${SHARDS:-}" ]; then echo "Error: set SHARDS, e.g. --export=ALL,TASK=$TASK,SHARDS=\"0-29\"."; exit 1; fi
LIST=()
for tok in $SHARDS; do
    if [[ "$tok" =~ ^([0-9]+)-([0-9]+)$ ]]; then for ((s = ${BASH_REMATCH[1]}; s <= ${BASH_REMATCH[2]}; s++)); do LIST+=("$s"); done
    elif [[ "$tok" =~ ^[0-9]+$ ]]; then LIST+=("$tok")
    else echo "Error: SHARDS entry '$tok' is not a number or a range like 3-8."; exit 1; fi
done
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-4}}
[ "$WORKERS" -le 16 ] || WORKERS=16
[ "$WORKERS" -le "${#LIST[@]}" ] || WORKERS=${#LIST[@]}
export OMP_NUM_THREADS=1
LOGBASE="logs/seg-shards-cpu-slurm-${SLURM_JOB_ID:-local}"
echo "=== $(date) TASK=$TASK: ${#LIST[@]} shard(s), $WORKERS at a time ==="

run_one() {
    s=$1
    echo "=== $(date) shard $s starting ==="
    SLURM_ARRAY_TASK_ID=$s bash "$PER_SHARD" > "$LOGBASE.shard$(printf '%02d' "$s").log" 2>&1
    rc=$?
    echo "=== $(date) shard $s exit code $rc ==="
    return $rc
}
export -f run_one
export PER_SHARD LOGBASE
printf '%s\n' "${LIST[@]}" | xargs -P "$WORKERS" -I{} bash -c 'run_one {}'
rc=$?
echo "=== $(date) finished, exit code $rc (xargs exits 123 when any shard failed; see the shard logs) ==="
exit $rc
