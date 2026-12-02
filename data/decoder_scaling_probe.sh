#!/bin/bash
#SBATCH --job-name=seg-scaling-probe
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=02:30:00
#SBATCH --output=logs/seg-scaling-probe-slurm-%j.out
#SBATCH --error=logs/seg-scaling-probe-slurm-%j.err
#SBATCH --mail-type=end,fail

# Is a SECOND EPOCH of the decoder run (about 17 hours on 30 GPUs) worth it? ONE job on ONE node (six V100). The decoder of job 4923716 reached ranked IoU 0.512 after one pass over 7.08 million
# samples with its loss still falling slowly (the learning rate had decayed to 1e-6). This probe trains the best configuration of the first probe (14 x 14 grid decoder, AdamW, lr 1e-4) for longer, and for
# the same time on fewer unique samples, on the cache of 64,000 samples that is already on scratch, so that "more compute" and "more repetition" can be told apart. See the SCALE_CONFIGS block of
# data/decoder_probe.py for the design and the end of the report for how to read it, CHANGES.md 7zzk for what it can and cannot say.
#   steps series  6,000 / 12,000 / 24,000 steps on all 64,000 samples (3 / 6 / 12 passes)
#   data series   6,000 steps on 64,000 / 32,000 / 16,000 / 8,000 unique samples (3 / 6 / 12 / 24 passes)
#   extras        lr 3e-4 at 24,000 steps; the 28 x 28 grid at lr 1e-4 (6,000 steps)
# Fourteen runs (two seeds per point except the extras), two or three per GPU; a 6,000-step run took 7 to 16 minutes in the earlier probes (the first run on a cold cache is the slow one), the 24,000-step ones
# about four times that and the 28 x 28 grid about three times: about 50 to 80 minutes in all.
#
#   sbatch data/decoder_scaling_probe.sh
#   sbatch --export=ALL,CONFIGS=scale-s6k-s1,scale-s12k-s1,scale-s24k-s1 data/decoder_scaling_probe.sh        # only some (names: data/decoder_probe.py SCALE_CONFIGS)
#
# Tunables (env): CONFIGS (default scale), BATCH (32), CACHE_DIR, OUT_DIR, TEACHER_DIR (CLIP text and Prior, only used if the cache must be built), SEG_DIR, PROJECT_DIR, VENV_NAME. Reads the cache and
# the pack; writes only under OUT_DIR (and CACHE_DIR if the cache has to be built). Results: <repo>/diagnostics/scaling_probe_<time>/report.txt

set -uo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
CACHE_DIR=${CACHE_DIR:-$(dirname "$SEG_DIR")/probe_cache}
TEACHER_DIR=${TEACHER_DIR:-$PROJECT_DIR/weights}
OUT_DIR=${OUT_DIR:-$PROJECT_DIR/diagnostics/scaling_probe_$(date +%m%d_%H%M)}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export OMP_NUM_THREADS=4
cd "$PROJECT_DIR"
mkdir -p logs diagnostics "$OUT_DIR"

python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "Error: no CUDA device visible to torch."; exit 1; }
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=',' read -ra DEVS <<< "$CUDA_VISIBLE_DEVICES"
elif [ -n "${SLURM_GPUS_ON_NODE:-}" ]; then DEVS=($(seq 0 $((SLURM_GPUS_ON_NODE - 1))))
else DEVS=(0 1 2 3 4 5); fi
G=${#DEVS[@]}
echo "=== $(date) host=$(hostname) $G GPU(s); cache=$CACHE_DIR out=$OUT_DIR ==="

echo "=== $(date) 1/3 sample cache ==="
CUDA_VISIBLE_DEVICES=${DEVS[0]} python data/decoder_probe.py cache --cache-dir "$CACHE_DIR" --seg-dir "$SEG_DIR" --teacher-dir "$TEACHER_DIR" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" || { echo "=== cache failed ==="; exit 1; }

echo "=== $(date) 2/3 run: ${CONFIGS:-scale} on $G worker(s) ==="
PIDS=()
for ((g = 0; g < G; g++)); do
    CUDA_VISIBLE_DEVICES=${DEVS[$g]} python data/decoder_probe.py run --cache-dir "$CACHE_DIR" --out-dir "$OUT_DIR" --configs "${CONFIGS:-scale}" --worker "$g" --workers "$G" \
        --batch "${BATCH:-32}" --no-reference > "logs/seg-scaling-probe-slurm-${SLURM_JOB_ID:-local}.gpu$g.log" 2>&1 &
    PIDS+=($!)
done
FAIL=0
for k in "${!PIDS[@]}"; do wait "${PIDS[$k]}" || { echo "worker $k FAILED (see logs/seg-scaling-probe-slurm-${SLURM_JOB_ID:-local}.gpu$k.log)"; FAIL=1; }; done

echo "=== $(date) 3/3 report ==="
python data/decoder_probe.py report --out-dir "$OUT_DIR" | tee "$OUT_DIR/report.txt"
echo "=== $(date) done (exit $FAIL): $OUT_DIR ==="
exit $FAIL
