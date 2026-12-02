#!/bin/bash
#SBATCH --job-name=seg-finalize-par
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/seg-finalize-par-slurm-%j.out
#SBATCH --error=logs/seg-finalize-par-slurm-%j.err
#SBATCH --mail-type=end,fail

# Builds the packed dataset the trainer reads from the judged shards in ONE job, in parallel (a single-process finalize would take most of a day):
#   1. one process per shard (16 at a time): re-decide the captions from the stored judge probabilities (if COHERENT_MIN/BACKGROUND_MAX are given),
#      tokenize them (CLIP, 77 ids), drop what is unusable, write <seg>/pack_parts/shard_NN/pack     (about 25 min a shard; the judged shards are only read)
#   2. data/merge_packs.py joins the parts into <seg>/pack  (a sequential copy of about 400 GB)
#   3. data/verify_segmentation_dataset.py on the result, on all 16 CPUs (every record, and every training image against the validation images; an image that
#      is in both splits is removed from the validation split, see data/verify_pack.sh)
# Because nothing is rewritten in verified/, you can run this again with other thresholds in a couple of hours. Finished parts are skipped when you resubmit, but only if they were made with the same thresholds (a changed threshold rebuilds them).
#
#   sbatch data/finalize_parallel.sh                                                          # thresholds as the judge used them (0.5 / 0.5)
#   sbatch --export=ALL,COHERENT_MIN=0.6,BACKGROUND_MAX=0.4 data/finalize_parallel.sh          # thresholds from `judge_review.py score`
# Refuses to replace an existing <seg>/pack (move it away, or OVERWRITE=1). The parts (about 400 GB) are kept unless DELETE_PARTS=1, which removes them only after
# the merged pack passed verification.
#
# RECAPTION_ROOT=<seg>/recaptioned/sa1b also reads the overlay of data/recaption_rejected.py (second captions, from the whole picture, for the masks whose first caption was
# rejected) and fills those masks; it is part of a part's settings, so adding or removing it rebuilds the parts.
#
# Tunables (env): COHERENT_MIN + BACKGROUND_MAX, RECAPTION_ROOT, SHARDS (default 0-29), VERIFIED_ROOT (default <seg>/verified/sa1b), SEG_DIR, WORKERS (default 16), OVERWRITE,
# DELETE_PARTS, PROJECT_DIR, VENV_NAME.

set -uo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
cd "$PROJECT_DIR"
mkdir -p logs
ROOT=${VERIFIED_ROOT:-$SEG_DIR/verified/sa1b}
PARTS=$SEG_DIR/pack_parts
SHARDS=${SHARDS:-0-29}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-4}}
LOGBASE="logs/seg-finalize-par-slurm-${SLURM_JOB_ID:-local}"

if [ -e "$SEG_DIR/pack/train.bin" ] && [ "${OVERWRITE:-0}" != "1" ]; then
    echo "Error: $SEG_DIR/pack already exists. Move it away (mv $SEG_DIR/pack $SEG_DIR/pack_old) or run with OVERWRITE=1."; exit 1; fi
if { [ -n "${COHERENT_MIN:-}" ] && [ -z "${BACKGROUND_MAX:-}" ]; } || { [ -z "${COHERENT_MIN:-}" ] && [ -n "${BACKGROUND_MAX:-}" ]; }; then
    echo "Error: COHERENT_MIN and BACKGROUND_MAX go together."; exit 1; fi
LIST=()
for tok in $SHARDS; do
    if [[ "$tok" =~ ^([0-9]+)-([0-9]+)$ ]]; then for ((s = ${BASH_REMATCH[1]}; s <= ${BASH_REMATCH[2]}; s++)); do LIST+=("$s"); done
    elif [[ "$tok" =~ ^[0-9]+$ ]]; then LIST+=("$tok"); else echo "Error: bad SHARDS entry '$tok'."; exit 1; fi
done
THR=(); [ -n "${COHERENT_MIN:-}" ] && THR=(--coherent-min "$COHERENT_MIN" --background-max "$BACKGROUND_MAX")
[ -n "${RECAPTION_ROOT:-}" ] && THR+=(--recaptioned "$RECAPTION_ROOT")       # part of the settings string below, so a part made without it is rebuilt
echo "=== $(date) ${#LIST[@]} shard(s) from $ROOT -> $PARTS, $WORKERS at a time; thresholds and overlay: ${THR[*]:-as judged, no recaptions} ==="

part_one() {
    s=$1; n=$(printf '%02d' "$s"); out="$PARTS/shard_$n"
    # A finished part is reused only if it was made from the same judged folder with the same thresholds; otherwise it is rebuilt.
    want="root=$ROOT thresholds=${THR[*]:-as judged}"      # includes --recaptioned <root> when given
    if [ -e "$out/pack/manifest.json" ] && [ -e "$out/pack/train.bin" ] && [ -e "$out/pack/val.bin" ] && [ "$(cat "$out/SETTINGS" 2>/dev/null)" = "$want" ]; then
        echo "shard $n: part already complete with the same settings, skipped"; return 0; fi
    rm -rf "$out"
    python data/finalize_segmentation.py --inputs "$ROOT/shard_$n" --out-dir "$out" --tokenize "${THR[@]}" > "$LOGBASE.shard$n.log" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] && echo "$want" > "$out/SETTINGS"
    echo "shard $n: exit code $rc"; return $rc
}
export -f part_one
export ROOT PARTS LOGBASE THR_STR="${THR[*]:-}"
# the array cannot be exported, so the function rebuilds it from the string
part_wrap() { IFS=' ' read -ra THR <<< "$THR_STR"; part_one "$1"; }
export -f part_wrap
printf '%s\n' "${LIST[@]}" | xargs -P "$WORKERS" -I{} bash -c 'part_wrap {}'
if [ $? -ne 0 ]; then echo "=== $(date) at least one shard failed; see $LOGBASE.shard*.log. Resubmit to redo only the failed ones. ==="; exit 1; fi

echo "=== $(date) merging ==="
PARTLIST=(); for s in "${LIST[@]}"; do PARTLIST+=("$PARTS/shard_$(printf '%02d' "$s")"); done
MERGE_ARGS=(--parts "${PARTLIST[@]}" --out-dir "$SEG_DIR"); [ "${OVERWRITE:-0}" = "1" ] && MERGE_ARGS+=(--overwrite)
python data/merge_packs.py "${MERGE_ARGS[@]}" || { echo "=== merge failed ==="; exit 1; }

echo "=== $(date) verifying ==="
python data/verify_segmentation_dataset.py --data-dir "$SEG_DIR" --jobs "$WORKERS" --fix-overlap || { echo "=== verification FAILED; the pack is in $SEG_DIR/pack but should not be trained on ==="; exit 1; }

if [ "${DELETE_PARTS:-0}" = "1" ]; then rm -r "$PARTS" && echo "removed $PARTS"; else echo "kept $PARTS (about 400 GB); remove it with: rm -r $PARTS"; fi
echo "=== $(date) done: $SEG_DIR/pack is ready for train_seg.sh ==="
