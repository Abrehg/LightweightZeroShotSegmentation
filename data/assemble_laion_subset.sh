#!/bin/bash
#SBATCH --job-name=laion-subset
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --time=06:00:00
#SBATCH --output=laion-subset-slurm-%j.out
#SBATCH --error=laion-subset-slurm-%j.err
#SBATCH --mail-user=surata@rpi.edu
#SBATCH --mail-type=end,fail

# Builds <DATA_DIR>/train.jsonl.gz and <DATA_DIR>/val.jsonl.gz (plus .done markers)
# from the extracted laion_data_shard00..39/ directories, so data/custom400m.py's
# LAIONDataset has the single-file layout it expects. See assemble_laion_subset.py.
#
# Tunables (env or edit here):
#   NUM_RECORDS  records in train.jsonl.gz          (default 3,000,000)
#   VAL_RECORDS  records in val.jsonl.gz            (default 15,000)
#   VAL_SHARD    shard reserved for val, 0-39       (default 39)
# Re-run with FORCE=1 to overwrite existing outputs.

set -euo pipefail

DATA_DIR=${DATA_DIR:-/gpfs/u/scratch/ZSIS/ZSISsrtk/laion}
NUM_RECORDS=${NUM_RECORDS:-3000000}
VAL_RECORDS=${VAL_RECORDS:-15000}
VAL_SHARD=${VAL_SHARD:-39}
PROJECT_DIR=${PROJECT_DIR:-/gpfs/u/home/ZSIS/ZSISsrtk/barn/img_research}
VENV_NAME=${VENV_NAME:-visEnv}

ENV_BIN="/gpfs/u/home/ZSIS/ZSISsrtk/barn/miniconda3/envs/$VENV_NAME/bin"
export PATH="$ENV_BIN:$PATH"

FORCE_FLAG=""
[ "${FORCE:-0}" = "1" ] && FORCE_FLAG="--force"

echo "=== assemble start $(date) ==="
echo "DATA_DIR=$DATA_DIR NUM_RECORDS=$NUM_RECORDS VAL_RECORDS=$VAL_RECORDS VAL_SHARD=$VAL_SHARD"
python "$PROJECT_DIR/data/assemble_laion_subset.py" \
    --data-dir "$DATA_DIR" \
    --num-records "$NUM_RECORDS" \
    --val-records "$VAL_RECORDS" \
    --val-shard "$VAL_SHARD" \
    $FORCE_FLAG
echo "=== assemble done $(date) ==="

echo "=== resulting files ==="
ls -la "$DATA_DIR"/train.jsonl.gz* "$DATA_DIR"/val.jsonl.gz*
