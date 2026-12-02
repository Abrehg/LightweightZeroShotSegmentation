#!/bin/bash
#SBATCH --job-name=seg-decoder-probe
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=03:00:00
#SBATCH --output=logs/seg-decoder-probe-slurm-%j.out
#SBATCH --error=logs/seg-decoder-probe-slurm-%j.err
#SBATCH --mail-type=end,fail

# Probes the decoder's optimizer and design on the real data, ONE job on ONE node (six V100). See the header of data/decoder_probe.py for the why.
#   1. cache  (about 15 to 25 minutes, the first time only): 64,000 training samples spread over all 30 shards and the 1,200 validation samples, resized to 224 x 224, with the Prior's grid
#      for every caption, written under <scratch>/probe_cache (about 32 GB; later runs reuse it)
#   2. run    (about 20 to 40 minutes): ten configurations of 6,000 steps x batch 32 (192,000 samples), two or so per GPU, plus two reference rows (the first run's step-30,000 decoder and an
#      untrained one, evaluated the same way); every configuration sees the same samples in the same order
#   3. report: one table, written to <repo>/diagnostics/probe_<time>/report.txt and printed at the end of this job's log
#
#   sbatch data/decoder_probe.sh
#   sbatch --export=ALL,CONFIGS=grid-adamw,legacy-adam-l2,grid28-adamw data/decoder_probe.sh       # only some of them
#   sbatch --export=ALL,STEPS=3000 data/decoder_probe.sh                                           # shorter
#
# Tunables (env): CONFIGS (default all: see data/decoder_probe.py CONFIGS), STEPS (6000), BATCH (32), N_TRAIN (64000), CACHE_DIR, OUT_DIR, CHECKPOINT_DIR (the first run's decoders, default
# <scratch>/weights_seg), TEACHER_DIR (default <repo>/weights), SEG_DIR, PROJECT_DIR, VENV_NAME. Reads the pack and the weights, writes only under CACHE_DIR and OUT_DIR.
# The layer counts of the frozen text encoder and Prior come from CLIP_TEXT_LAYERS / PRIOR_LAYERS exactly as in train.py (defaults 19 / 12); leave them alone.

set -uo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
CACHE_DIR=${CACHE_DIR:-$(dirname "$SEG_DIR")/probe_cache}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-$(dirname "$SEG_DIR")/weights_seg}
TEACHER_DIR=${TEACHER_DIR:-$PROJECT_DIR/weights}
OUT_DIR=${OUT_DIR:-$PROJECT_DIR/diagnostics/probe_$(date +%m%d_%H%M)}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export OMP_NUM_THREADS=4
cd "$PROJECT_DIR"
mkdir -p logs diagnostics "$OUT_DIR"

python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "Error: no CUDA device visible to torch."; exit 1; }
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=',' read -ra DEVS <<< "$CUDA_VISIBLE_DEVICES"
elif [ -n "${SLURM_GPUS_ON_NODE:-}" ]; then DEVS=($(seq 0 $((SLURM_GPUS_ON_NODE - 1))))
else DEVS=(0 1 2 3 4 5); fi
G=${#DEVS[@]}
echo "=== $(date) host=$(hostname) $G GPU(s); seg=$SEG_DIR cache=$CACHE_DIR out=$OUT_DIR ==="

echo "=== $(date) 1/3 cache ==="
CUDA_VISIBLE_DEVICES=${DEVS[0]} python data/decoder_probe.py cache --cache-dir "$CACHE_DIR" --seg-dir "$SEG_DIR" --teacher-dir "$TEACHER_DIR" \
    --n-train "${N_TRAIN:-64000}" --workers "${SLURM_CPUS_PER_TASK:-8}" || { echo "=== cache failed ==="; exit 1; }

echo "=== $(date) 2/3 run: ${CONFIGS:-all} on $G worker(s) ==="
PIDS=()
for ((g = 0; g < G; g++)); do
    CUDA_VISIBLE_DEVICES=${DEVS[$g]} python data/decoder_probe.py run --cache-dir "$CACHE_DIR" --out-dir "$OUT_DIR" --configs "${CONFIGS:-all}" --worker "$g" --workers "$G" \
        --steps "${STEPS:-6000}" --batch "${BATCH:-32}" --checkpoint-dir "$CHECKPOINT_DIR" > "logs/seg-decoder-probe-slurm-${SLURM_JOB_ID:-local}.gpu$g.log" 2>&1 &
    PIDS+=($!)
done
FAIL=0
for k in "${!PIDS[@]}"; do wait "${PIDS[$k]}" || { echo "worker $k FAILED (see logs/seg-decoder-probe-slurm-${SLURM_JOB_ID:-local}.gpu$k.log)"; FAIL=1; }; done

echo "=== $(date) 3/3 report ==="
python data/decoder_probe.py report --out-dir "$OUT_DIR" | tee "$OUT_DIR/report.txt"
echo "=== $(date) done (exit $FAIL): $OUT_DIR ==="
exit $FAIL
