#!/bin/bash
#SBATCH --job-name=seg-review
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/seg-review-slurm-%j.out
#SBATCH --error=logs/seg-review-slurm-%j.err

# Prepares what you need to look at the captions while the pool is still being judged. CPU only, a few minutes (it reads about 3000 records per shard).
#   1. data/caption_stats.py   how many captions pass the rules, how varied they are, what they start with, from the first records of finished shards
#   2. data/judge_review.py sample + html   300 captions (a third kept, a third rejected by the rules, a third by the judge) with the picture the captioner saw,
#      as ONE page: review/index.html. Open it in a browser, press G (good) or B (bad) for each, click "Download labels", save the file as review/labels.jsonl,
#      then:  python data/judge_review.py score --labels review/labels.jsonl --target-precision 0.95
#
#   bash data/review_sample.sh                       # run it on the login node (light enough), or:  sbatch data/review_sample.sh
#   SHARDS="1 2" bash data/review_sample.sh          # judged or part-judged shards to draw the 300 from (their finished records are used)
#
# Tunables (env): SHARDS (default 1), N (300), MAX_RECORDS (3000 per shard), OUT (review), STATS_SHARDS ("0 7 14 21 28"), STATS_RECORDS (2000), SEG_DIR, PROJECT_DIR, VENV_NAME.

set -euo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
cd "$PROJECT_DIR"
SHARDS=${SHARDS:-1}; N=${N:-300}; MAX_RECORDS=${MAX_RECORDS:-3000}; OUT=${OUT:-review}
STATS_SHARDS=${STATS_SHARDS:-"0 7 14 21 28"}; STATS_RECORDS=${STATS_RECORDS:-2000}

echo "=== $(date) captions of finished shards: $STATS_SHARDS ==="
python data/caption_stats.py --seg-dir "$SEG_DIR" --shards $STATS_SHARDS --records "$STATS_RECORDS" --out "$OUT.caption_stats.json" || echo "(caption stats failed; continuing)"

SRC=()
for s in $SHARDS; do SRC+=("$SEG_DIR/verified/sa1b/shard_$(printf '%02d' "$s")"); done
echo "=== $(date) sampling $N captions from ${SRC[*]} ==="
python data/judge_review.py sample --src "${SRC[@]}" --n "$N" --max-records "$MAX_RECORDS" --out "$OUT"
python data/judge_review.py html --out "$OUT"
echo "=== $(date) done: open $PROJECT_DIR/$OUT/index.html ==="
