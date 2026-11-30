#!/bin/bash
# Queues everything after judging, each step starting only if the one before it succeeded, so nothing waits for you to submit it:
#   finalize   data/finalize_parallel.sh: re-decide captions at your thresholds (optional), tokenize, write per-shard packs in parallel, merge, verify   (CPU, ~2 to 3 h)
#   train      train_seg.sh, the SAM decoder and student phases on 5 nodes                                                        only with THROUGH=train
# Pending jobs do not count against the running-job limit, so both can be queued at once.
#
#   bash data/submit_after_judge.sh                                                    # finalize at the thresholds the judge used (0.5 / 0.5)
#   COHERENT_MIN=0.6 BACKGROUND_MAX=0.4 bash data/submit_after_judge.sh                # thresholds from `judge_review.py score`
#   COHERENT_MIN=0.6 BACKGROUND_MAX=0.4 THROUGH=train bash data/submit_after_judge.sh  # ... and start training when the pack is verified
#   JUDGE_JOBS="1234 5678" ...                                                         # first wait for these judging jobs (omit when judging is finished)
#   RECAPTION_ROOT=<seg>/recaptioned/sa1b ...                                          # also fill the rejected masks from the recaption overlay (data/recaption_rejected.py)
#   OVERWRITE=1 ...                                                                    # replace an existing <seg>/pack;  DRY_RUN=1 prints the sbatch commands only
#
# Tunables (env): SHARDS (default 0-29), SEG_DIR, STAGES (training phases, default decoder,student), TRAIN_NODES (default 5), TRAIN_TIME (default 48:00:00),
# GPU_JOB_TIME is not used here. A training run longer than 48 h continues with:  sbatch --dependency=afterany:<train job> train_seg.sh

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
THROUGH=${THROUGH:-finalize}
case "$THROUGH" in finalize|train) ;; *) echo "Error: THROUGH must be finalize or train (got '$THROUGH')."; exit 1 ;; esac
if { [ -n "${COHERENT_MIN:-}" ] && [ -z "${BACKGROUND_MAX:-}" ]; } || { [ -z "${COHERENT_MIN:-}" ] && [ -n "${BACKGROUND_MAX:-}" ]; }; then
    echo "Error: set COHERENT_MIN and BACKGROUND_MAX together."; exit 1; fi

. "$(dirname "${BASH_SOURCE[0]}")/../load_secrets.sh"      # sbatch_mail: sbatch with --mail-user from NOTIFY_EMAIL in .secrets.env
submit() { if [ "${DRY_RUN:-0}" = "1" ]; then echo "[dry run] sbatch $*" >&2; echo "JOB$((RANDOM % 9000 + 1000))"; else sbatch_mail --parsable "$@"; fi; }

DEP_ARG=()
if [ -n "${JUDGE_JOBS:-}" ] && [ "$JUDGE_JOBS" != "none" ]; then DEP_ARG=(--dependency="afterok:$(echo "$JUDGE_JOBS" | tr -s ' ' ':')" --kill-on-invalid-dep=yes); fi
EXPORTS="ALL,SHARDS=${SHARDS:-0-29}"
[ -n "${COHERENT_MIN:-}" ] && EXPORTS="$EXPORTS,COHERENT_MIN=$COHERENT_MIN,BACKGROUND_MAX=$BACKGROUND_MAX"
[ -n "${SEG_DIR:-}" ] && EXPORTS="$EXPORTS,SEG_DIR=$SEG_DIR"
[ -n "${RECAPTION_ROOT:-}" ] && EXPORTS="$EXPORTS,RECAPTION_ROOT=$RECAPTION_ROOT"
[ "${OVERWRITE:-0}" = "1" ] && EXPORTS="$EXPORTS,OVERWRITE=1"
F=$(submit ${DEP_ARG[@]+"${DEP_ARG[@]}"} --export="$EXPORTS" data/finalize_parallel.sh)
echo "finalize:     $F (thresholds: ${COHERENT_MIN:-0.5 as judged}/${BACKGROUND_MAX:-0.5 as judged}; pack in ${SEG_DIR:-<scratch>/segmentation}/pack)"
if [ "$THROUGH" = "train" ]; then
    TR=$(submit --nodes="${TRAIN_NODES:-5}" --time="${TRAIN_TIME:-48:00:00}" --dependency="afterok:$F" --kill-on-invalid-dep=yes --export="ALL,STAGES=${STAGES:-decoder,student}" train_seg.sh)
    echo "train:        $TR (${TRAIN_NODES:-5} node(s))"
fi
