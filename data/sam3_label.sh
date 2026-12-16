#!/bin/bash
#SBATCH --job-name=sam3-label
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:6
#SBATCH --time=12:00:00
#SBATCH --output=logs/sam3-label-slurm-%j.out
#SBATCH --error=logs/sam3-label-slurm-%j.err
#SBATCH --mail-type=end,fail

# Step 2 of 3 for the SAM 3 teacher arm (CHANGES.md 7zzs): SAM 3 sees the IMAGE and the CAPTION TEXT of every entry of the transfer pack and never the dataset's mask; its top instance, score and a
# diagnostic IoU are stored (see data/sam3_labels.py). One process per GPU, every process takes every Nth shard; nothing is shared between them. Needs the environment of data/sam3_env.sh (run it
# first: it also tells you how fast one V100 is, so you can size this job). Finished shards are skipped on a resubmit; a shard cut short (time limit) is redone from its start.
#
#   sbatch data/sam3_label.sh                                       # the pilot: 8 shards of 5,000 = 40,000 entries (20,000 main + 20,000 distillation-only) on the 6 GPUs of one node
#   sbatch --nodes=3 data/sam3_label.sh                             # 18 GPUs
#   sbatch --dependency=afterany:<jobid> data/sam3_label.sh         # continue after a time limit
#   sbatch --export=ALL,INPUT=<scratch>/sam3_input_full,OUT=<scratch>/sam3_labels_full --nodes=5 data/sam3_label.sh     # everything, from a transfer pack
#
# DIRECT FROM THE TRAINING PACKS (CHANGES.md 7zzy; no export, no 660 GB transfer copy: the images are read from scratch/segmentation/pack and rejected_parts as the trainer reads them):
#   sbatch --nodes=5 --time=48:00:00 --export=ALL,SEG_DIR=<scratch>/segmentation,OUT=<scratch>/sam3_labels data/sam3_label.sh      # ALL 11.2 M entries (SHARD_SIZE 5000 = 2,242 shards)
#   sbatch --export=ALL,SEG_DIR=<scratch>/segmentation,OUT=<scratch>/sam3_labels_test,MAIN_COUNT=20000,REJECTED_COUNT=20000 data/sam3_label.sh        # the 40,000-entry pilot, same entries as before
#   SHARDS=0,4 LIMIT=300 (a trial: only these shard numbers, at most 300 entries of each; such shards are PARTIAL and redone by a full run into the same OUT)
# The selection of entries is written to OUT/label_plan.json; another selection into the same OUT is refused.
# A MASK FOR EVERY ENTRY (CHANGES.md 7zzzj): FILL_FROM=<finished labels> writes a complete copy to OUT (default <scratch>/sam3_labels_full): entries that have a mask are copied, for the others SAM 3 is run
# again and its top candidate is kept whatever its score (marked `forced`). Give the same SEG_DIR / counts / SHARD_SIZE as the labels being completed. LIMIT_NEW=1000 SHARDS=300+1800: a trial on 2,000
# of the missing ones (sbatch --export cannot carry a comma: SHARDS takes + between numbers). Then train with STUDENT_SAM3_LABELS=<OUT> STUDENT_SAM3_MIN_SCORE=0.
#
# Tunables (env): INPUT (default <scratch>/sam3_input_pilot; ignored when SEG_DIR is set), SEG_DIR, MAIN_COUNT / REJECTED_COUNT (default 0 = all), SHARD_SIZE (default 5000), SHARDS, LIMIT,
# OUT (default <scratch>/sam3_labels_pilot, or <scratch>/sam3_labels with SEG_DIR), SAM3_CKPT (default <scratch>/models/sam3/sam3.pt), DTYPE (auto = fp32 on a V100; fp16 only
# after data/sam3_env.sh showed it agrees with fp32), CONFIDENCE (default 0.05), BACKEND (sam3 | mock, mock = a test), GPUS_PER_NODE, VENV_NAME (default sam3Env), PROJECT_DIR.
# The shard count should be a multiple of the number of GPUs (otherwise some GPUs idle at the end): the pilot's 8 shards on 6 GPUs keep two of them busy for a second round.

set -uo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SCRATCH=${SCRATCH:-$CLUSTER_HOME/scratch}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-sam3Env}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
SEG_DIR=${SEG_DIR:-}
INPUT=${INPUT:-$SCRATCH/sam3_input_pilot}
FILL_FROM=${FILL_FROM:-}
SHARDS=${SHARDS:-}; SHARDS=${SHARDS//+/,}
if [ -n "$FILL_FROM" ]; then OUT=${OUT:-$SCRATCH/sam3_labels_full}; elif [ -n "$SEG_DIR" ]; then OUT=${OUT:-$SCRATCH/sam3_labels}; else OUT=${OUT:-$SCRATCH/sam3_labels_pilot}; fi
[ -z "$FILL_FROM" ] || [ -f "$FILL_FROM/label_plan.json" ] || { echo "Error: FILL_FROM=$FILL_FROM has no label_plan.json"; exit 1; }
MAIN_COUNT=${MAIN_COUNT:-0}
REJECTED_COUNT=${REJECTED_COUNT:-0}
SHARD_SIZE=${SHARD_SIZE:-5000}
CKPT=${SAM3_CKPT:-$SCRATCH/models/sam3/sam3.pt}
DTYPE=${DTYPE:-auto}
CONFIDENCE=${CONFIDENCE:-0.05}
BACKEND=${BACKEND:-sam3}
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
cd "$PROJECT_DIR" || exit 1
mkdir -p logs
if [ -n "$SEG_DIR" ]; then
    [ -e "$SEG_DIR/pack/train.bin" ] || { echo "Error: $SEG_DIR/pack/train.bin not found"; exit 1; }
else
    [ -d "$INPUT" ] || { echo "Error: $INPUT not found (data/sam3_export.sh), or give SEG_DIR to read the training packs directly"; exit 1; }
fi
if [ "$BACKEND" = "sam3" ]; then
    [ -s "$CKPT" ] || { echo "Error: $CKPT not found: run data/sam3_env.sh first (it downloads the weights)."; exit 1; }
    # (not `import sam3`: that needs the compatibility layer of data/sam3_compat.py, which the label processes apply themselves)
    python -c "import importlib.util, torch; assert importlib.util.find_spec('sam3') and torch.cuda.is_available()" 2>/dev/null || { echo "Error: $VENV_NAME has no sam3 package or sees no GPU: run data/sam3_env.sh first."; exit 1; }
fi

# GPUs per node: what SLURM allocated (never nvidia-smi, which may list the whole node)
if [ -z "${GPUS_PER_NODE:-}" ]; then
    if [ -n "${SLURM_GPUS_ON_NODE:-}" ]; then GPUS_PER_NODE=$SLURM_GPUS_ON_NODE
    elif [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=',' read -ra _D <<< "$CUDA_VISIBLE_DEVICES"; GPUS_PER_NODE=${#_D[@]}
    else GPUS_PER_NODE=6; fi
fi
NNODES=${SLURM_NNODES:-1}
TOTAL=$((NNODES * GPUS_PER_NODE))
LOGBASE="logs/sam3-label-slurm-${SLURM_JOB_ID:-local}"
DEVS=()
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=',' read -ra DEVS <<< "$CUDA_VISIBLE_DEVICES"; else for ((i = 0; i < GPUS_PER_NODE; i++)); do DEVS+=("$i"); done; fi
echo "=== $(date) ${SEG_DIR:-$INPUT} -> $OUT: $NNODES node(s) x $GPUS_PER_NODE GPU(s) = $TOTAL worker(s), backend $BACKEND, dtype $DTYPE, $([ -n "$SEG_DIR" ] && echo "direct from the training packs, shard size $SHARD_SIZE" || echo "$(ls -d "$INPUT"/shard_* | wc -l) shards") ==="
node_workers() {
    local rank=${SLURM_NODEID:-0} pids=() args=() i w rc=0
    # One device per worker, or nothing starts: a worker without a device dies at once while the others run on, and the job then crawls to its time limit with most GPUs idle (job 4967623).
    if [ "${#DEVS[@]}" -lt "$GPUS_PER_NODE" ]; then
        echo "Error: node $rank has ${#DEVS[@]} usable device id(s) (${DEVS[*]:-none}) for $GPUS_PER_NODE workers (CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}')" >&2
        return 1
    fi
    for ((i = 0; i < GPUS_PER_NODE; i++)); do
        w=$((rank * GPUS_PER_NODE + i))
        args=(label --backend "$BACKEND" --out "$OUT" --worker "$w" --workers "$TOTAL" --dtype "$DTYPE" --confidence "$CONFIDENCE")
        if [ -n "$SEG_DIR" ]; then args+=(--seg-dir "$SEG_DIR" --main-count "$MAIN_COUNT" --rejected-count "$REJECTED_COUNT" --shard-size "$SHARD_SIZE"); else args+=(--input "$INPUT"); fi
        [ -n "${SHARDS:-}" ] && args+=(--shards "$SHARDS")
        [ -n "${LIMIT:-}" ] && args+=(--limit "$LIMIT")
        [ -n "${FILL_FROM:-}" ] && args+=(--fill-from "$FILL_FROM")
        [ -n "${LIMIT_NEW:-}" ] && args+=(--limit-new "$LIMIT_NEW")
        if [ "$BACKEND" = sam3 ]; then args+=(--device cuda --checkpoint "$CKPT"); else args+=(--device cpu); fi
        CUDA_VISIBLE_DEVICES=${DEVS[$i]} python data/sam3_labels.py "${args[@]}" > "$LOGBASE.worker$w.log" 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    return $rc
}
export -f node_workers
export INPUT SEG_DIR MAIN_COUNT REJECTED_COUNT SHARD_SIZE SHARDS LIMIT LIMIT_NEW FILL_FROM OUT CKPT DTYPE CONFIDENCE BACKEND GPUS_PER_NODE TOTAL LOGBASE PROJECT_DIR
export DEVS_CSV="$(IFS=,; echo "${DEVS[*]}")"

if command -v srun >/dev/null 2>&1 && [ -n "${SLURM_JOB_ID:-}" ]; then
    srun --ntasks="$NNODES" --ntasks-per-node=1 bash -c 'cd "$PROJECT_DIR"; IFS=, read -ra DEVS <<< "${CUDA_VISIBLE_DEVICES:-$DEVS_CSV}"; node_workers'
else
    node_workers
fi
RC=$?
echo "=== $(date) workers finished (exit $RC); worker logs: $LOGBASE.worker*.log ==="
grep -h "worker .* done" "$LOGBASE".worker*.log 2>/dev/null | sort | head -40
python data/sam3_labels.py report --out "$OUT" || true
[ "$RC" -ne 0 ] && { echo "Error: at least one worker failed (see its log); resubmit to continue: finished shards are skipped."; exit 1; }
echo "=== done: $OUT. Next: the training side (CHANGES.md 7zzs) reads these masks by key. ==="
