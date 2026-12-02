#!/bin/bash
#SBATCH --job-name=seg-rejected-pack
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/seg-rejected-pack-slurm-%j.out
#SBATCH --error=logs/seg-rejected-pack-slurm-%j.err
#SBATCH --mail-type=end,fail

# Builds the DISTILLATION-ONLY pack (CHANGES.md 7zzn): a record for every mask whose caption the first captioner's rules or judge rejected (4,174,803 of the 11,255,988), with that ORIGINAL caption,
# tokenized (CLIP, 77 ids), marked "distill_only": true. No GPU, no model, no new captions: the text is in each verified record's caption_audit. Masks whose caption was kept are not in it (they
# are in the main pack); captions that are not usable prompts (reasons repetition, non_ascii, too_short: about 1%) are left out. One CPU process per shard, 16 at a time (about 25 minutes a
# shard, as for data/finalize_parallel.sh: each shard's 21 GB of judged records are read once; nothing in verified/ is changed). The result is NOT merged: the trainer reads the 30 parts
# one after another (data/segmentation_pack.py ChainedRecords), so the disk need is the parts alone, about 220 GB, not twice that.
#
#   sbatch data/rejected_pack.sh
#   sbatch --export=ALL,SHARDS=0-3 data/rejected_pack.sh                 # only some shards (a trial)
#
# Then run the student phase with  STUDENT_REJECTED_DIR=<seg>/rejected_parts  (see train_seg.sh). Finished parts are skipped on a resubmit (same settings only).
# Tunables (env): SHARDS (default 0-29), VERIFIED_ROOT (default <seg>/verified/sa1b), REJECTED_DIR (default <seg>/rejected_parts), SEG_DIR, WORKERS (default 16), PROJECT_DIR, VENV_NAME.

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
PARTS=${REJECTED_DIR:-$SEG_DIR/rejected_parts}
SHARDS=${SHARDS:-0-29}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-4}}
LOGBASE="logs/seg-rejected-pack-slurm-${SLURM_JOB_ID:-local}"

LIST=()
for tok in $SHARDS; do
    if [[ "$tok" =~ ^([0-9]+)-([0-9]+)$ ]]; then for ((s = ${BASH_REMATCH[1]}; s <= ${BASH_REMATCH[2]}; s++)); do LIST+=("$s"); done
    elif [[ "$tok" =~ ^[0-9]+$ ]]; then LIST+=("$tok"); else echo "Error: bad SHARDS entry '$tok'."; exit 1; fi
done
for s in "${LIST[@]}"; do
    n=$(printf '%02d' "$s")
    [ -e "$ROOT/shard_$n/train.json.gz" ] || { echo "Error: $ROOT/shard_$n/train.json.gz not found (is that shard judged?)"; exit 1; }
done
echo "=== $(date) ${#LIST[@]} shard(s) from $ROOT -> $PARTS, $WORKERS at a time ==="

part_one() {
    s=$1; n=$(printf '%02d' "$s"); out="$PARTS/shard_$n"
    want="root=$ROOT rejected-originals v1"
    if [ -e "$out/pack/manifest.json" ] && [ -e "$out/pack/train.bin" ] && [ "$(cat "$out/SETTINGS" 2>/dev/null)" = "$want" ]; then
        echo "shard $n: part already complete, skipped"; return 0; fi
    rm -rf "$out"                      # an unfinished or differently-made part of THIS script's own output; nothing in verified/ or pack/ is touched
    python data/finalize_segmentation.py --inputs "$ROOT/shard_$n" --out-dir "$out" --tokenize --rejected-originals --splits train > "$LOGBASE.shard$n.log" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] && echo "$want" > "$out/SETTINGS"
    echo "shard $n: exit code $rc"; return $rc
}
export -f part_one
export ROOT PARTS LOGBASE
printf '%s\n' "${LIST[@]}" | xargs -P "$WORKERS" -I{} bash -c 'part_one {}'
if [ $? -ne 0 ]; then echo "=== $(date) at least one shard failed; see $LOGBASE.shard*.log. Resubmit to redo only the failed ones. ==="; exit 1; fi

echo "=== $(date) summary ==="
python - "$PARTS" <<'PYEOF'
import collections, glob, json, os, sys
root = sys.argv[1]
tot, rec = collections.Counter(), 0
parts = sorted(glob.glob(os.path.join(root, "shard_*", "pack", "manifest.json")))
for mp in parts:
    m = json.load(open(mp))
    rec += int(m.get("splits", {}).get("train", {}).get("count", 0))
    for k, v in (m.get("rejected_originals") or {}).items():
        tot[k] += int(v)
size = sum(os.path.getsize(f) for f in glob.glob(os.path.join(root, "shard_*", "pack", "train.bin")))
print(f"{len(parts)} parts, {rec:,} distillation-only records, {size / 1e9:.0f} GB")
for k, v in sorted(tot.items()):
    print(f"  {k:42s} {v:>12,}")
PYEOF
echo "=== $(date) done: use STUDENT_REJECTED_DIR=$PARTS ==="
