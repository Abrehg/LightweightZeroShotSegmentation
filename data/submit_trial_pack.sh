#!/bin/bash
# Builds a SMALL packed dataset from one shard that is already judged, so the decoder/student training (train_seg.sh) can be tried on real data
# while the full pool is still being unpacked and captioned. Nothing here touches the shard it copies or the real pack/.
#
#   bash data/submit_trial_pack.sh                              # copies the judged 500K-sample shard 0 (about 20,700 kept captions)
#   SMOKE_TRAIN=1 bash data/submit_trial_pack.sh                # ... and also queues the 40-step training smoke test on one node when the pack is ready
#   SRC=<seg>/verified/sa1b/shard_00 TRIAL_DIR=<seg>/trial_new bash data/submit_trial_pack.sh      # a shard of the new pool, once it is judged
#
# The steps (each starts only if the previous one succeeded):
#   1. copy the judged shard (about 1 GB) to <TRIAL_DIR>/src/shard_00      2. tokenize the copy (CPU)      3. finalize it into <TRIAL_DIR>/pack and verify it (CPU)
#   4. optional: the training smoke test  =  sbatch --nodes=1 --time=01:30:00 --export=ALL,SMOKE=1,SEG_DIR=<TRIAL_DIR> train_seg.sh
# The smoke test is the check that matters before the real run: it runs both phases for 40 steps on the real weights and the real data format,
# writes and prunes checkpoints under <scratch>/weights_seg_smoke/, and prints the speed (steps/s) the real run's length can be planned from.

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs          # SLURM does not create the folder the #SBATCH --output lines point into
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SEG=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
SRC=${SRC:-$SEG/verified/sa1b_sample500k/shard_00}
TRIAL=${TRIAL_DIR:-$SEG/trial}

[ -f "$SRC/train.json.gz" ] && [ -f "$SRC/val.json.gz" ] || { echo "Error: $SRC has no train.json.gz and val.json.gz (it must be a judged shard)."; exit 1; }
if [ -e "$TRIAL/pack/train.bin" ]; then echo "Error: $TRIAL/pack already exists. Remove $TRIAL (or pick another TRIAL_DIR) and run again."; exit 1; fi
mkdir -p "$TRIAL/src/shard_00"
for f in train.json.gz val.json.gz; do
    if [ ! -f "$TRIAL/src/shard_00/$f" ]; then
        cp "$SRC/$f" "$TRIAL/src/shard_00/$f.tmp"
        mv "$TRIAL/src/shard_00/$f.tmp" "$TRIAL/src/shard_00/$f"
    fi
done
echo "copied $SRC -> $TRIAL/src/shard_00"

. "$(dirname "${BASH_SOURCE[0]}")/../load_secrets.sh"      # sbatch_mail: sbatch with --mail-user from NOTIFY_EMAIL in .secrets.env
TOK=$(sbatch_mail --parsable --array=0 --gres=gpu:0 --mem=16G --time=04:00:00 --job-name=trial-tokenize \
      --export=ALL,MODE=tokenize,DST_DIR="$TRIAL/src/shard_00" data/caption_segmentation.sh)
echo "tokenize: $TOK"
FIN=$(sbatch_mail --parsable --dependency=afterok:"$TOK" --kill-on-invalid-dep=yes --cpus-per-task=4 --mem=16G --time=04:00:00 --job-name=trial-finalize \
      --export=ALL,INPUTS="$TRIAL/src/shard_00",OUT_DIR="$TRIAL" data/finalize_segmentation.sh)
echo "finalize + verify: $FIN"
SMOKE_ARGS=(--nodes=1 --time=01:30:00 --job-name=seg_smoke --export=ALL,SMOKE=1,SEG_DIR="$TRIAL" train_seg.sh)
if [ "${SMOKE_TRAIN:-0}" = "1" ]; then
    echo "smoke train: $(sbatch_mail --parsable --dependency=afterok:"$FIN" --kill-on-invalid-dep=yes "${SMOKE_ARGS[@]}")"
else
    echo "When that succeeds, run the training smoke test with:"
    echo "  sbatch ${SMOKE_ARGS[*]}"
fi
