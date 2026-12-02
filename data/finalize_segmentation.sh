#!/bin/bash
#SBATCH --job-name=seg-finalize
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --output=logs/seg-finalize-slurm-%j.out
#SBATCH --error=logs/seg-finalize-slurm-%j.err
#SBATCH --mail-type=end,fail

# Last step before decoder training: merges the verified, tokenized shards into the packed dataset the loader reads
# (<seg>/pack/{val,train}.bin), dropping every record with no usable caption. CPU only; memory stays flat because records
# stream through one at a time. Runs data/finalize_segmentation.py; read its header for what is kept and dropped.
# Time: one process builds the pack record by record (about 3 ms a record on a fast laptop, several hours on a cluster core for the ~7 million records
# of one mask per image), then the verification step reads every record again on all 16 CPUs (data/verify_segmentation_dataset.py --jobs).
#
#   sbatch data/finalize_segmentation.sh                               # all SA-1B shards in <seg>/verified/sa1b
#   sbatch --export=ALL,INPUTS="/p/verified/sa1b/shard_* /p/verified/sav/shard_*" data/finalize_segmentation.sh
#   sbatch --export=ALL,DROP_RAW=1 data/finalize_segmentation.sh        # drop masks whose caption was never tokenized
#
# Tunables (env): INPUTS (space-separated shard dirs), OUT_DIR, DROP_RAW, WRITE_JSON, SEG_DIR, PROJECT_DIR, VENV_NAME.
# The run is all-or-nothing: on any error no partial pack is left behind, so the loader never sees half a dataset.

set -euo pipefail

[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"

ARGS=(--seg-dir "$SEG_DIR")
# INPUTS is deliberately left unquoted: it is a space-separated list the caller wrote, possibly with globs.
[ -n "${INPUTS:-}" ] && ARGS+=(--inputs $INPUTS)
[ -n "${OUT_DIR:-}" ] && ARGS+=(--out-dir "$OUT_DIR")
[ "${DROP_RAW:-0}" = "1" ] && ARGS+=(--drop-raw)
[ "${WRITE_JSON:-0}" = "1" ] && ARGS+=(--json)

cd "$PROJECT_DIR"
echo "=== $(date) host=$(hostname) ==="
python data/finalize_segmentation.py "${ARGS[@]}"
echo "=== $(date) verifying the result ==="
python data/verify_segmentation_dataset.py --data-dir "${OUT_DIR:-$SEG_DIR}"
echo "=== $(date) done ==="
