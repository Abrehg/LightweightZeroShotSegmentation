#!/bin/bash
# Submits the segmentation caption chain for SA-1B in order, each step starting only if the previous one succeeded.
#
# THE ACCOUNT MAY RUN ONLY 2 TO 3 JOBS AT ONCE, so every step here is ONE job that owns many GPUs (or CPUs), not an array with one task per shard
# (the 30-task caption array ran 2 tasks at a time and took 7 days). A GPU job asks for NODES whole nodes of 6 V100: NODES=5 is 30 workers, one per shard.
#
#   1. prep_segmentation.sh     unpack SA1B_transfer.zip (653 GB, 30 shards, 11,255,988 images), check every CRC                    (CPU, 1 job)
#      check_raw_segmentation.sh  read every shard to the end and compare the record counts with the handoff                         (CPU, 1 job)
#   2. fetch_blip.sh / fetch_judge.sh   local copies of the captioner and the judge (already on scratch/models, so usually skipped)
#   3. run_shards_gpu.sh STAGE=caption   one job, 6*NODES workers, one shard per worker (about 10 h a shard)
#   4. run_shards_gpu.sh STAGE=judge     rules + judge model on every caption (about 17 h a shard), after 2 and 3
#   5. run_shards_cpu.sh TASK=tokenize   token ids in place on verified/, 16 shards at a time                                       (THROUGH=tokenize)
#   6. finalize_segmentation.sh          merge into the packed dataset the trainer reads, then verify it                            (THROUGH=finalize)
#
#   bash data/submit_segmentation_pipeline.sh                      # steps 1-4 for all 30 shards (default: stop after judging), one mask per image, NODES=5
#   NODES=3 bash data/submit_segmentation_pipeline.sh              # fewer nodes start sooner but need more rounds (30 shards on 18 GPUs = 2 rounds)
#   NODES=3 GPU_JOB_TIME=40:00:00 ...                              # ask for less than 48 h (rounds x 17.5 h + margin): fits into gaps in the queue sooner
#   MAX_MASKS=2 bash data/submit_segmentation_pipeline.sh          # two masks per image: twice the captions, twice the time   (0 = every mask, ~7.4 per image)
#   SHARDS="0 2-29" SKIP_PREP=1 SKIP_FETCH=1 SKIP_FETCH_JUDGE=1 SKIP_CAPTION=1 bash data/submit_segmentation_pipeline.sh    # judge only, shard 1 being done elsewhere
#   AFTER_JOBS=4884922 ...                                         # also wait for these jobs (e.g. a caption array that is still finishing)
#   THROUGH=caption|judge|tokenize|finalize ...                    # where to stop;  DRY_RUN=1 prints the sbatch commands and submits nothing
#
# Why it stops after judging by default: the accept/reject thresholds are a first guess until a person has labeled a sample (data/judge_review.py,
# data/review_sample.sh). The probabilities are stored, so afterwards new thresholds are applied on CPU with no second model pass, then tokenize and finalize:
#   sbatch --export=ALL,TASK=rethreshold,SHARDS="0-29",COHERENT_MIN=0.6,BACKGROUND_MAX=0.4,DST_ROOT=<seg>/verified_t2/sa1b data/run_shards_cpu.sh
#   sbatch --export=ALL,TASK=tokenize,SHARDS="0-29",VERIFIED_ROOT=<seg>/verified_t2/sa1b data/run_shards_cpu.sh
#   sbatch --export=ALL,INPUTS="<seg>/verified_t2/sa1b/shard_*" data/finalize_segmentation.sh
# SA-V is not part of this chain: it needs a sampling decision first (data/prepare_sav.sh); then use SHARDS and the sav paths of those scripts.

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs          # SLURM does not create the folder the #SBATCH --output lines point into
SHARDS=${SHARDS:-0-29}
NODES=${NODES:-5}
# Wall-time request of the GPU jobs. A shorter request backfills into gaps in the queue sooner than the default 48 h; leave room for the rounds
# (a judge round is about 17.5 h, a caption round about 10.5 h) plus the 2 minutes it takes to load the model. Empty = the script's 48 h.
GPU_JOB_TIME=${GPU_JOB_TIME:-}
TIME_ARG=(); if [ -n "$GPU_JOB_TIME" ]; then TIME_ARG=(--time="$GPU_JOB_TIME"); fi
# Masks captioned per image. One mask on each of the 11.26M images gives the most different images for the captioning budget (the masks of one
# image are alike, the images are not). 0 = caption every mask.
MAX_MASKS=${MAX_MASKS:-1}
if [ "$MAX_MASKS" = "0" ]; then unset MAX_MASKS; else export MAX_MASKS; fi
export CAPTION_BATCH_SIZE=${CAPTION_BATCH_SIZE:-64}
THROUGH=${THROUGH:-judge}
JUDGE=${JUDGE:-qwen2.5-7b}
JUDGE_VENV=${JUDGE_VENV:-${VENV_NAME:-segEnv}}
case "$THROUGH" in caption|judge|tokenize|finalize) ;; *) echo "Error: THROUGH must be caption, judge, tokenize or finalize (got '$THROUGH')."; exit 1 ;; esac

. "$(dirname "${BASH_SOURCE[0]}")/../load_secrets.sh"      # sbatch_mail: sbatch with --mail-user from NOTIFY_EMAIL in .secrets.env
submit() {   # prints the command in a dry run, otherwise echoes the job id
    if [ "${DRY_RUN:-0}" = "1" ]; then echo "[dry run] sbatch $*" >&2; echo "JOB$((RANDOM % 9000 + 1000))"; else sbatch_mail --parsable "$@"; fi
}

# The plan, from the measurements (CHANGES.md 7x, 7zf): 10 h to caption a shard of 375,200 images at one mask each, 17 h to judge it.
COUNT=0
for tok in $SHARDS; do
    if [[ "$tok" =~ ^([0-9]+)-([0-9]+)$ ]]; then COUNT=$((COUNT + BASH_REMATCH[2] - BASH_REMATCH[1] + 1)); else COUNT=$((COUNT + 1)); fi
done
WORKERS=$((NODES * 6)); ROUNDS=$(( (COUNT + WORKERS - 1) / WORKERS ))
awk -v k="${MAX_MASKS:-7.4}" -v n=375200 -v c="$COUNT" -v w="$WORKERS" -v r="$ROUNDS" 'BEGIN { caps = k * n; ch = caps / 10.5 / 3600; jh = caps / 6.22 / 3600;
  printf "Plan: %d shard(s) on %d worker(s) = %d round(s); %s mask(s) per image, about %d captions a shard. Captioning ~%.0f h, judging ~%.0f h per round (measured: 10.5 captions/s, 6.2 records/s), so about %.0f h and %.0f h in all.\n",
         c, w, r, (k == 7.4 ? "every" : k), caps, ch, jh, r * ch, r * jh }'

DEPS=()
if [ "${SKIP_PREP:-0}" != "1" ]; then
    # SA-V is already unpacked and verified (RAW_CHECK_sav.json), so only the SA-1B zip is extracted here.
    PREP=$(submit --export="ALL,ONLY=${PREP_ONLY:-sa1b}" data/prep_segmentation.sh); echo "prep:         $PREP"; DEPS+=("$PREP")
    if [ "${SKIP_RAWCHECK:-0}" != "1" ]; then
        RAWCHECK=$(submit --kill-on-invalid-dep=yes --dependency="afterok:$PREP" --export="ALL,ONLY=sa1b" data/check_raw_segmentation.sh); echo "raw check:    $RAWCHECK"; DEPS+=("$RAWCHECK")
    fi
fi
if [ "${SKIP_FETCH:-0}" != "1" ]; then FETCH=$(submit data/fetch_blip.sh); echo "fetch blip:   $FETCH"; DEPS+=("$FETCH"); fi
JUDGE_FETCH=""
if [ "$THROUGH" != "caption" ] && [ "${SKIP_FETCH_JUDGE:-0}" != "1" ]; then
    JUDGE_FETCH=$(submit --export="ALL,JUDGE=$JUDGE,VENV_NAME=$JUDGE_VENV" data/fetch_judge.sh); echo "fetch judge:  $JUDGE_FETCH ($JUDGE)"
fi
for j in ${AFTER_JOBS:-}; do DEPS+=("$j"); done

# ${arr[@]+"${arr[@]}"} is the form that stays valid for an empty array under `set -u` on older bash.
# --kill-on-invalid-dep cancels the waiting job if something it needs fails, instead of leaving it queued forever.
DEP_ARG=()
if [ ${#DEPS[@]} -gt 0 ]; then DEP_ARG=(--dependency="afterok:$(IFS=:; echo "${DEPS[*]}")"); fi
LAST=""
if [ "${SKIP_CAPTION:-0}" != "1" ]; then
    CAPT=$(submit --nodes="$NODES" ${TIME_ARG[@]+"${TIME_ARG[@]}"} --kill-on-invalid-dep=yes ${DEP_ARG[@]+"${DEP_ARG[@]}"} --export="ALL,STAGE=caption,SHARDS=$SHARDS" data/run_shards_gpu.sh); echo "caption:      $CAPT ($NODES node(s))"
    LAST=$CAPT
else
    LAST=$(IFS=:; echo "${DEPS[*]:-}")      # the judge waits for whatever was named in AFTER_JOBS (a caption job that is still finishing)
fi

if [ "$THROUGH" != "caption" ]; then
    JDEPS=()
    [ -n "$LAST" ] && JDEPS+=("afterok:$LAST")
    [ -n "$JUDGE_FETCH" ] && JDEPS+=("afterok:$JUDGE_FETCH")
    JDEP_ARG=(); if [ ${#JDEPS[@]} -gt 0 ]; then JDEP_ARG=(--dependency="$(IFS=,; echo "${JDEPS[*]}")"); fi
    JUDGED=$(submit --nodes="$NODES" ${TIME_ARG[@]+"${TIME_ARG[@]}"} --kill-on-invalid-dep=yes ${JDEP_ARG[@]+"${JDEP_ARG[@]}"} --export="ALL,STAGE=judge,SHARDS=$SHARDS,JUDGE=$JUDGE,VENV_NAME=$JUDGE_VENV" data/run_shards_gpu.sh); echo "judge:        $JUDGED ($NODES node(s))"
    LAST=$JUDGED
    if [ "$THROUGH" = "tokenize" ] || [ "$THROUGH" = "finalize" ]; then
        TOK=$(submit --kill-on-invalid-dep=yes --dependency="afterok:$JUDGED" --export="ALL,TASK=tokenize,SHARDS=$SHARDS" data/run_shards_cpu.sh); echo "tokenize:     $TOK"
        LAST=$TOK
    fi
    if [ "$THROUGH" = "finalize" ]; then
        FIN=$(submit --kill-on-invalid-dep=yes --dependency="afterok:$LAST" data/finalize_segmentation.sh); echo "finalize:     $FIN"
    fi
fi
echo "Submitted. Per shard: captioned/sa1b/shard_NN (text) -> verified/sa1b/shard_NN (checked) -> token ids in place -> <seg>/pack"
