#!/bin/bash
#SBATCH --job-name=seg-shards-gpu
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=48:00:00
#SBATCH --output=logs/seg-shards-gpu-slurm-%j.out
#SBATCH --error=logs/seg-shards-gpu-slurm-%j.err
#SBATCH --mail-type=end,fail

# Runs the GPU stage (judging or captioning) for MANY shards inside ONE job, one worker process per GPU, on one node or several.
#
# Why: this account may run only 2 to 3 jobs at once. A 30-task array therefore ran 2 tasks at a time (captioning took 7 days instead of 10 hours),
# while a single job may use many GPUs. So the unit of work is a job that owns whole nodes: --nodes=N gives 6N workers, each worker takes shards
# SHARDS[g], SHARDS[g+6N], ... and runs them one after the other through the usual per-shard script (data/judge_captions.sh or
# data/caption_segmentation.sh), so thresholds, windows, dtype, checkpoints and resuming behave exactly as in the array.
#
#   sbatch --nodes=5 --export=ALL,STAGE=judge,SHARDS="0 2-29" data/run_shards_gpu.sh     # 29 shards on 30 GPUs: one round, about 17 h
#   sbatch --nodes=2 --export=ALL,STAGE=judge,SHARDS="19-29" data/run_shards_gpu.sh      # 11 shards on 12 GPUs
#   sbatch --nodes=1 --gres=gpu:2 --export=ALL,STAGE=caption,SHARDS="0-3" data/run_shards_gpu.sh    # SA-V or a re-run: 4 shards on 2 GPUs, 2 rounds
#   sbatch --nodes=5 --export=ALL,STAGE=recaption,SHARDS="0-29" data/run_shards_gpu.sh                # the whole-picture captioner on the rejected masks (data/recaption_rejected.sh)
#
# Fewer nodes start sooner but need more rounds: a judge round takes about 17 h and a caption round about 10 h; the job limit is 48 h, and the plan printed
# at the start warns if the rounds will not fit. Finished shards are skipped in seconds, so SHARDS may list shards that are done. A shard another
# process is working on right now is refused by the lock in the per-shard python script (never list a shard that an old array task still has).
# A worker whose shard fails stops; the others carry on and the job exits non-zero, listing which workers failed. Resubmit the same command to continue.
# Each worker logs to logs/seg-shards-gpu-slurm-<jobid>.n<node>.gpu<k>.log.
#
# Tunables (env): STAGE (judge | caption | recaption), SHARDS (required), plus everything the per-shard script reads (JUDGE, COHERENT_MIN, JUDGE_WINDOW, MAX_MASKS,
# CAPTION_BATCH_SIZE, SPLITS, SEG_DIR, VENV_NAME, ...), PER_ROUND_HOURS (override the round-length estimate).

set -uo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
cd "$PROJECT_DIR"
SELF="$PROJECT_DIR/data/run_shards_gpu.sh"      # not $0: on a multi-node job $0 is a spool copy that exists on the first node only
STAGE=${STAGE:-judge}
case "$STAGE" in
    judge)   PER_SHARD="$PROJECT_DIR/data/judge_captions.sh";       ROUND_H=${PER_ROUND_HOURS:-17.5} ;;
    caption) PER_SHARD="$PROJECT_DIR/data/caption_segmentation.sh"; ROUND_H=${PER_ROUND_HOURS:-10.5} ;;
    # recaption: NOT MEASURED. Qwen2-VL-7B on the rejected 37% of a shard (about 139,000 masks); data/recaption_pilot.sh and data/fetch_vlm.sh print captions/s and the hours.
    # 12 is a placeholder: set PER_ROUND_HOURS from those numbers so that the plan line below warns correctly.
    recaption) PER_SHARD="$PROJECT_DIR/data/recaption_rejected.sh"; ROUND_H=${PER_ROUND_HOURS:-12} ;;
    *) echo "Error: STAGE must be judge, caption or recaption (got '$STAGE')."; exit 1 ;;
esac

if [ "${PACK_WORKER:-0}" != "1" ]; then
    # ---- launcher (first node): check the arguments once, print the plan, start one manager per node ----
    if [ -z "${SHARDS:-}" ]; then echo "Error: set SHARDS, e.g. --export=ALL,STAGE=judge,SHARDS=\"0 2-29\"."; exit 1; fi
    LIST=()
    for tok in $SHARDS; do
        if [[ "$tok" =~ ^([0-9]+)-([0-9]+)$ ]]; then for ((s = ${BASH_REMATCH[1]}; s <= ${BASH_REMATCH[2]}; s++)); do LIST+=("$s"); done
        elif [[ "$tok" =~ ^[0-9]+$ ]]; then LIST+=("$tok")
        else echo "Error: SHARDS entry '$tok' is not a number or a range like 3-8."; exit 1; fi
    done
    NNODES=${SLURM_NNODES:-1}
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=',' read -ra _D <<< "$CUDA_VISIBLE_DEVICES"; GPN=${#_D[@]}
    elif [ -n "${SLURM_GPUS_ON_NODE:-}" ]; then GPN=$SLURM_GPUS_ON_NODE; else GPN=6; fi
    WORKERS=$((NNODES * GPN))
    ROUNDS=$(( (${#LIST[@]} + WORKERS - 1) / WORKERS ))
    echo "=== $(date) job ${SLURM_JOB_ID:-local}: STAGE=$STAGE, ${#LIST[@]} shard(s) on $NNODES node(s) x $GPN GPU = $WORKERS worker(s), $ROUNDS round(s) of about ${ROUND_H} h ==="
    awk -v r="$ROUNDS" -v h="$ROUND_H" 'BEGIN { t = r * h; if (t > 46) printf "WARNING: %d rounds x %.1f h = %.0f h does not fit the 48 h limit; use more nodes or fewer shards.\n", r, h, t }'
    export PACK_WORKER=1 SHARD_LIST="${LIST[*]}" PACK_PER_SHARD="$PER_SHARD" PACK_STAGE="$STAGE"
    srun --ntasks="$NNODES" --ntasks-per-node=1 bash "$SELF"
    rc=$?
    echo "=== $(date) all nodes finished, exit code $rc ==="
    exit $rc
fi

# ---- manager (one per node): one worker per GPU of this node ----
mkdir -p logs
NODE=${SLURM_NODEID:-0}
NNODES=${SLURM_NNODES:-1}
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=',' read -ra DEVS <<< "$CUDA_VISIBLE_DEVICES"
elif [ -n "${SLURM_GPUS_ON_NODE:-}" ]; then DEVS=($(seq 0 $((SLURM_GPUS_ON_NODE - 1))))
else DEVS=(0 1 2 3 4 5); fi
GPN=${#DEVS[@]}
TOTAL=$((NNODES * GPN))
read -ra LIST <<< "$SHARD_LIST"
LOGBASE="logs/seg-shards-gpu-slurm-${SLURM_JOB_ID:-local}"
PIDS=(); WID=()
for ((w = 0; w < GPN; w++)); do
    g=$((NODE * GPN + w))
    MINE=()
    for ((i = g; i < ${#LIST[@]}; i += TOTAL)); do MINE+=("${LIST[$i]}"); done
    [ ${#MINE[@]} -gt 0 ] || continue
    (
        for s in "${MINE[@]}"; do
            echo "=== $(date) node $NODE worker $w (GPU ${DEVS[$w]}) starting $PACK_STAGE shard $s ==="
            CUDA_VISIBLE_DEVICES=${DEVS[$w]} SLURM_ARRAY_TASK_ID=$s bash "$PACK_PER_SHARD"
            rc=$?
            echo "=== $(date) node $NODE worker $w shard $s exit code $rc ==="
            [ "$rc" -eq 0 ] || exit "$rc"
        done
    ) > "$LOGBASE.n$NODE.gpu$w.log" 2>&1 &
    PIDS+=($!); WID+=("$w")
    echo "node $NODE ($(hostname -s)) worker $w -> GPU ${DEVS[$w]}: shards ${MINE[*]}"
done
FAIL=0
for k in "${!PIDS[@]}"; do
    wait "${PIDS[$k]}" || { echo "node $NODE worker ${WID[$k]} FAILED (see $LOGBASE.n$NODE.gpu${WID[$k]}.log)"; FAIL=1; }
done
exit $FAIL
