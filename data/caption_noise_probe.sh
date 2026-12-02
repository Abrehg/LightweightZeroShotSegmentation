#!/bin/bash
#SBATCH --job-name=seg-noise-probe
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=01:30:00
#SBATCH --output=logs/seg-noise-probe-slurm-%j.out
#SBATCH --error=logs/seg-noise-probe-slurm-%j.err
#SBATCH --mail-type=end,fail

# How much do wrong training captions cost the decoder? ONE job on ONE node (six V100). The best configuration of the first decoder probe (14 x 14 grid decoder, AdamW, lr 1e-4) is trained with
# 0, 5, 10, 20, 35 and 50% of its training captions replaced by another sample's caption (a wrong caption for that mask), two seeds per level, 6,000 steps x batch 32 each, and judged on the
# 1,200 validation images WITH their true captions by ranked IoU. The pack's own captions are already about a third wrong (first review), and the recaption review (CHANGES.md 7zzh) found the
# new captions 45% good: this measures what such noise is worth, so that the choice between recaptioning the rejected masks, cleaning the pack's captions or neither can rest on a number.
# See the header of data/decoder_probe.py for the harness, CHANGES.md 7zzi for what the result can and cannot say.
#   1. sample cache: the decoder probe's cache, already on scratch (seconds; built here, 15 to 25 minutes, only if it is missing)
#   2. run: twelve configurations, two per GPU, about 8 to 12 minutes each (the plain grid decoder took 6 to 10 minutes in the first probe): about 20 to 25 minutes
#   3. report: the usual table plus a CAPTION NOISE summary (mean over the seeds, the spread between seeds, the scenarios), written to <repo>/diagnostics/noise_probe_<time>/report.txt
#
#   sbatch data/caption_noise_probe.sh
#   sbatch --export=ALL,STEPS=12000 data/caption_noise_probe.sh              # a longer schedule (noise may matter more, or less, the longer the decoder trains)
#   sbatch --export=ALL,CONFIGS=noise-p00-s1,noise-p10-s1 data/caption_noise_probe.sh   # only some (names: data/decoder_probe.py NOISE_CONFIGS)
#
# Tunables (env): CONFIGS (default noise), STEPS (6000), BATCH (32), CACHE_DIR, OUT_DIR, TEACHER_DIR (CLIP text and Prior, only used if the cache must be built), SEG_DIR, PROJECT_DIR,
# VENV_NAME. Reads the cache and the pack; writes only under OUT_DIR (and CACHE_DIR if the cache has to be built).

set -uo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
CACHE_DIR=${CACHE_DIR:-$(dirname "$SEG_DIR")/probe_cache}
TEACHER_DIR=${TEACHER_DIR:-$PROJECT_DIR/weights}
OUT_DIR=${OUT_DIR:-$PROJECT_DIR/diagnostics/noise_probe_$(date +%m%d_%H%M)}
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

echo "=== $(date) 2/3 run: ${CONFIGS:-noise} on $G worker(s) ==="
PIDS=()
for ((g = 0; g < G; g++)); do
    CUDA_VISIBLE_DEVICES=${DEVS[$g]} python data/decoder_probe.py run --cache-dir "$CACHE_DIR" --out-dir "$OUT_DIR" --configs "${CONFIGS:-noise}" --worker "$g" --workers "$G" \
        --steps "${STEPS:-6000}" --batch "${BATCH:-32}" --no-reference > "logs/seg-noise-probe-slurm-${SLURM_JOB_ID:-local}.gpu$g.log" 2>&1 &
    PIDS+=($!)
done
FAIL=0
for k in "${!PIDS[@]}"; do wait "${PIDS[$k]}" || { echo "worker $k FAILED (see logs/seg-noise-probe-slurm-${SLURM_JOB_ID:-local}.gpu$k.log)"; FAIL=1; }; done

echo "=== $(date) 3/3 report ==="
python data/decoder_probe.py report --out-dir "$OUT_DIR" | tee "$OUT_DIR/report.txt"
echo "=== $(date) done (exit $FAIL): $OUT_DIR ==="
exit $FAIL
