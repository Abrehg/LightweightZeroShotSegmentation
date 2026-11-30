#!/bin/bash
# Moves finished SLURM log files out of the repo folder into logs/<job-name>/, e.g. seg-caption-slurm-4884922_7.out -> logs/seg-caption/.
# A file written to in the last MIN_AGE minutes (default 90) is left alone, so the logs of running jobs stay where the job opened them.
# Prints what it would do; add --apply to do it. Nothing is deleted, and it is safe to run at any time.
#
#   bash data/tidy_logs.sh            # show
#   bash data/tidy_logs.sh --apply    # move
# New jobs write straight into logs/ (the #SBATCH --output/--error lines of the pipeline scripts), so this only matters for logs from before that.

cd "$(dirname "$0")/.."
MIN_AGE=${MIN_AGE:-90}
# Patterns of logs that must stay in the repo folder whatever their age, e.g. KEEP_LOGS="ClipFinal_* PriorFinal_*". Empty by default: everything old is moved.
KEEP_LOGS=${KEEP_LOGS:-}
APPLY=0; [ "${1:-}" = "--apply" ] && APPLY=1
moved=0; kept=0
for f in *-slurm-*.out *-slurm-*.err *-slurm-*.log; do
    [ -f "$f" ] || continue
    skip=0; for pat in $KEEP_LOGS; do case "$f" in $pat) skip=1 ;; esac; done
    if [ "$skip" = "1" ]; then continue; fi
    # a job's .out and .err stay together: if either was written to recently the job may still be running
    base="${f%.*}"
    if [ -n "$(find "$base".out "$base".err "$base".log -mmin "-$MIN_AGE" 2>/dev/null)" ]; then kept=$((kept + 1)); echo "keep (job may be running): $f"; continue; fi
    dest="logs/${f%%-slurm-*}"
    if [ "$APPLY" = "1" ]; then mkdir -p "$dest" && mv -n "$f" "$dest/" ; else echo "would move: $f -> $dest/"; fi
    moved=$((moved + 1))
done
[ "$APPLY" = "1" ] && echo "moved $moved file(s), left $kept in place" || echo "$moved file(s) would move, $kept stay (run with --apply)"
