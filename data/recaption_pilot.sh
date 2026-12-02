#!/bin/bash
#SBATCH --job-name=seg-recaption-pilot
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/seg-recaption-pilot-slurm-%j.out
#SBATCH --error=logs/seg-recaption-pilot-slurm-%j.err
#SBATCH --mail-type=end,fail

# The test to run BEFORE recaptioning anything at scale: caption the 300 masks you reviewed with the whole-picture model under several settings and score the new captions against
# your labels and corrections (data/recaption_rejected.py pilot). One GPU, about 25 minutes with everything on, plus about 2 minutes to load the model. Needs data/fetch_vlm.sh.
#
#   sbatch --export=ALL,SWEEP=v3,VERIFY=1 data/recaption_pilot.sh   # RECOMMENDED (the third round): five settings, the checker, the review set of the new captions, ONE job
#   sbatch --export=ALL,SWEEP=v2 data/recaption_pilot.sh            # the second round again (cutwhole, cut, cut-black, blur, old)
#   sbatch --export=ALL,VIEWS=cut data/recaption_pilot.sh           # one setting: cutwhole (default) | cut | whole | zoom | both | auto
#
# SWEEP=v3 loads the model once and runs the same rows under five settings: cut (the reference), cut with a black fill, cut with a gray fill, cut with short captions (2 to 4 words),
# and cut in two steps (is the region an object or scenery? then a caption of that sort). It prints each report and a table (rule pass rate, word overlap with your corrections,
# 'matches' = overlap of at least 0.5, identical to yours, how often a region such as the sky is named right, the share given to the single most repeated caption, captions/s) and a
# vote between the fills (a caption is kept only when two fills agree: in the second round, agreeing fills matched your correction 44% of the time, disagreeing ones 11%).
#
# VERIFY=1 then lets the model act as a CHECKER: it looks at the region and answers Yes/No to 'does this caption correctly say what it is'. It scores (a) the pipeline's own first captions
# of your 300 rows, which you already labeled good/bad, so you see at once whether it could clean up the existing pack (the kept captions are one third bad); (b) your corrected captions
# against other pictures' corrected captions, to see whether it can tell right from wrong at all; (c) every setting's new captions. Writes verify_pilot.jsonl.
#
# MAKE_REVIEW (default review_v3; empty = skip) writes a review set of the NEW captions of REVIEW_SETTING (default cut), only the rows the rules or the judge rejected, shuffled (stop
# whenever you like): same ids and pictures, label with the same page:
#   python data/judge_review.py html --out review_v3          then label (G/B) and press Download labels, then
#   python data/recaption_rejected.py verify-report --labels <downloaded file> --verify review/pilot_v3_<time>/verify_pilot.jsonl     (how well the checker predicts YOUR labels)
# Every run writes into its own folder review/pilot_<sweep>_<time>/ and an existing review_v3 is never overwritten (a new folder name is used and printed).
#
# Tunables (env): SWEEP (v3 | v2), VERIFY (1), VERIFY_VIEWS (cut | cutwhole), MAKE_REVIEW, REVIEW_SETTING, REVIEW_LIMIT, REVIEW_DIR (default review), LABELS (default <review>/review_labels.jsonl),
# VIEWS, STYLE (dim | blur), FILL (magenta | black | gray), SHAPE (normal | short), TYPED (1), DIM, ROWS (all | rejected), SIDE, COLOR, BATCH_SIZE, N_EXAMPLES (default 0: the first pilot
# showed the model copying example captions), MODEL_DIR, PROJECT_DIR, VENV_NAME.

set -euo pipefail

[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
REVIEW_DIR=${REVIEW_DIR:-$PROJECT_DIR/review}
LABELS=${LABELS:-$REVIEW_DIR/review_labels.jsonl}
MAKE_REVIEW=${MAKE_REVIEW-$PROJECT_DIR/review_v3}

python "$PROJECT_DIR/data/check_env.py" --need vlm || {
    echo "Error: $VENV_NAME cannot run Qwen2-VL (list above). Fix it as described in CHANGES.md 7g."; exit 1; }
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || {
    echo "Error: no CUDA device visible to torch."; exit 1; }
if [ ! -f "$LABELS" ]; then echo "Error: $LABELS not found (the file the labeling page's Download button saved)."; exit 1; fi

ARGS=(pilot --review-dir "$REVIEW_DIR" --labels "$LABELS" --rows "${ROWS:-all}" --views "${VIEWS:-cutwhole}" --style "${STYLE:-dim}" --fill "${FILL:-magenta}"
      --side "${SIDE:-336}" --color "${COLOR:-red}" --batch-size "${BATCH_SIZE:-8}" --n-examples "${N_EXAMPLES:-0}")
[ -n "$MAKE_REVIEW" ] && ARGS+=(--make-review "$MAKE_REVIEW" --review-setting "${REVIEW_SETTING:-cut}")
[ -n "${REVIEW_LIMIT:-}" ] && ARGS+=(--review-limit "$REVIEW_LIMIT")
case "${SWEEP:-}" in v2|v3) ARGS+=(--sweep "$SWEEP") ;; 1) ARGS+=(--sweep v3) ;; ""|0) ;; *) echo "Error: SWEEP must be v3, v2 or 1 (= v3), got '$SWEEP'."; exit 1 ;; esac
[ "${VERIFY:-0}" = "1" ] && ARGS+=(--verify --verify-views "${VERIFY_VIEWS:-cut}")
[ -n "${DIM:-}" ] && ARGS+=(--dim "$DIM")
[ -n "${SHAPE:-}" ] && ARGS+=(--shape "$SHAPE")
[ "${TYPED:-0}" = "1" ] && ARGS+=(--typed)
[ -n "${MODEL_DIR:-}" ] && ARGS+=(--model-dir "$MODEL_DIR")

cd "$PROJECT_DIR"
mkdir -p logs
echo "=== $(date) host=$(hostname) labels=$LABELS views=${VIEWS:-cutwhole} side=${SIDE:-336} ==="
python data/recaption_rejected.py "${ARGS[@]}"
echo "=== $(date) done ==="
