#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=seg_train
#SBATCH --output=logs/seg-train-slurm-%j.out
#SBATCH --error=logs/seg-train-slurm-%j.err
#SBATCH --nodes=5
#SBATCH --gres=gpu:6
#SBATCH --time=48:00:00
#SBATCH --qos=dcs-48hr

# SAM decoder (teacher) and student training on the packed segmentation dataset, on 5 nodes x 6 V100. CLIP and the Prior are finished
# (weights/), so this job never touches LAION: TRAIN_STAGES below keeps train.py away from it.
#
#   sbatch train_seg.sh                                          # decoder phase, then the student phase
#   sbatch --export=ALL,STAGES=decoder train_seg.sh              # one phase
#   sbatch --nodes=1 --gres=gpu:2 --time=01:00:00 --export=ALL,SMOKE=1,SEG_DIR=<seg>/trial train_seg.sh   # 40 steps per epoch on 2 GPUs: run this FIRST
#       (a smoke job writes to its own new folder <CHECKPOINT_DIR>_smoke_<SAM_VARIANT>_<jobid>, printed at the top of the log; several can run at once)
#   sbatch --dependency=afterany:<jobid> train_seg.sh            # continue after a 48 h limit: resumes from the newest checkpoint
#
# What it needs before it starts (train.py checks all of it in the first seconds and names whatever is missing):
#   $SEG_DIR/pack/{train,val}.bin  from data/finalize_segmentation.sh        $TEACHER_DIR/clip_text_best_epoch_*  and  prior_best_epoch_*
# Resuming: decoder and student checkpoints (weights plus Adam state) are written every SAVE_FREQ steps to CHECKPOINT_DIR; a resubmission
# picks up after the last one, at the same point of the learning-rate schedule, without re-reading the batches it already trained on.
#
# Learning rates: train.py scales the tuned single-GPU rates by (number of GPUs)^LR_SCALE_EXPONENT. The default there is 1 (linear), which at
# 30 GPUs turns the tuned student rate 0.0092 into 0.277 (and the decoder 1.6e-4 into 4.9e-3): far too high for Adam. Gradients are now averaged
# across GPUs (they were not before), so the effective batch is 30 and the tuned value is the safe starting point: this script defaults to
# LR_SCALE_EXPONENT=0 (no scaling), the same call that fixed CLIP's collapse. Re-tune on the real data (tune.sh PHASE=decoder / student) and set
# DECODER_LR / TEACHER_LR / STUDENT_LR explicitly when you have better numbers.
#
# The decoder's design and optimizer (all default to what job 4919984 used, so nothing changes unless you set them; pick the values from data/decoder_probe.sh, CHANGES.md 7zx):
#   SAM_VARIANT=legacy|grid|grid28   DECODER_OPT=adam|adamw|adamw_grouped   DECODER_LR   DECODER_WEIGHT_DECAY   TEACHER_OPT / TEACHER_WEIGHT_DECAY (the decoder's fine-tuning in the student phase)
#   STUDENT_OPT=adam|adamw|adamw_grouped   STUDENT_LR   STUDENT_WEIGHT_DECAY   (the three students; the defaults are now adamw_grouped, 1e-4, 0.01: the old Adam recipe collapsed, CHANGES.md 7zzj, 7zzl, 7zzo)
#   TEACHER_OPT / TEACHER_WEIGHT_DECAY default to adamw_grouped / 0.01 as well. The teacher's influence on the students (CHANGES.md 7zzm, chosen from the round-3 probe, 7zzo):
#   STUDENT_PAD_MASK=1 (all three students ignore caption padding)   STUDENT_PRIOR_WEIGHT=1.0 (the distilled student's text features also predict the teacher's Prior grid; 0 = off)
#   STUDENT_KD=bce|l1   STUDENT_KD_WEIGHT=1.0   STUDENT_KD_TEMP=2.0 (how the teacher's mask is used; bce = soft-label cross-entropy, the L1 term did nothing in round 3)
#   DISTILLATION-ONLY data (CHANGES.md 7zzn): sbatch data/rejected_pack.sh builds <seg>/rejected_parts (the 4.17 M rejected masks with their ORIGINAL captions, about 220 GB, CPU only);
#   STUDENT_REJECTED_DIR=<seg>/rejected_parts then runs the student phase on the main pack plus those parts (11.25 M entries; the epoch is 59% longer: about 40 to 45 hours). On such an entry the
#   distilled student learns from the teacher's mask and the Prior readout alone; the ablation, the SAM3 student (without a SAM 3 mask) and the teacher's fine-tuning get no loss from it.
#   STUDENT_REJECTED_FRACTION=0.5 keeps every 2nd entry of each part; STUDENT_REJECTED_KD_SCALE (distill_only only) scales the teacher's mask term on those entries. Do not resume a run with this changed.
#   THE SAME DATA FOR EVERY MODEL (CHANGES.md 7zzy): STUDENT_REJECTED_AS=shared (the default) makes the rejected entries of STUDENT_REJECTED_DIR ordinary training entries (image, caption, truth mask) for
#   EVERY model of the student phase (the teacher fine-tune, the distilled student, the ablation, the SAM3 student): they see identical data in an identical order and differ only in their loss.
#   STUDENT_REJECTED_AS=distill_only is the first design (only the distilled student learns from those entries, from the teacher's mask): the first full student run (job 4938173) used it.
#   STUDENT_ARMS=teacher,student,ablation (default) | all (= with sam3; or teacher+student+ablation+sam3) | sam3: which models this job trains (sbatch --export cannot carry a comma inside a value: use all or +). 'sam3' alone is a job with NO teacher forward pass (no CLIP, Prior, decoder):
#   it needs only STUDENT_SAM3_LABELS and runs on the same data in the same order as the joint job (same pack, seed and number of GPUs). The SAM3 student's extra term is a binary cross-entropy to
#   SAM 3's frozen mask (STUDENT_SAM3_KD_WEIGHT, default 1), used where SAM 3's score is at least STUDENT_SAM3_MIN_SCORE (default 0: every mask SAM 3 gave, right or wrong); an entry without one trains on the truth alone, like the ablation.
#   STUDENT_SAM3_LABELS=<scratch>/sam3_labels is the output of data/sam3_label.sh (finished shard_*/ folders; entries it has no mask for are fine).
#   A NEW student run needs a NEW CHECKPOINT_DIR (an old one holds finished student checkpoints, and the phase would count as done); DECODER_DIR=<folder with sam_decoder_best_*> tells it where the finished
#   decoder is, so nothing has to be copied. Example, all three models on all 11.2 M entries:
#     sbatch --export=ALL,STAGES=student,CHECKPOINT_DIR=<scratch>/weights_seg_v3,DECODER_DIR=<scratch>/weights_seg_v2,SAM_VARIANT=grid28,TEACHER_STUDENT_EPOCHS=1,STUDENT_REJECTED_DIR=<scratch>/segmentation/rejected_parts train_seg.sh
#   With adamw the weight decay means lr*wd*w per step (0.01 is usual); with adam it is added to the gradient (the old 0.0025 shrank every weight below 0.17 in job 4919984).
#   Use a NEW CHECKPOINT_DIR for a new decoder: the old directory holds a checkpoint whose name ends in _nan, which train.py cannot read.
#   THE STUDENT STUDY (CHANGES.md 7zzzf): a job whose only stage is `student` records, for the paper, what each model costs and how it learns: loss curves (truth term, teacher / SAM 3 term and Prior readout
#   apart), validation after every save (loss, ranked IoU, IoU at 0, agreement with the teacher), gradient norms, learning rates, GPU time per model and step, GPU energy and power (NVML; attributed to the
#   models by their share of the measured GPU time, GPU boards only), parameters and forward FLOPs. All models train in THIS ONE process on the same batches, so the time, GPUs and data are identical.
#   It is its own W&B run, student-study-<jobid> in the group student-study (STUDY_NAME=<name> fixes the name AND the run id, so a continuation job after the 48 h limit resumes the same W&B run: give
#   a NEW name for a new trial), and a file <CHECKPOINT_DIR>/study/metrics_job<jobid>.jsonl that survives a failed W&B upload. Then: python data/study_report.py --dir <CHECKPOINT_DIR>/study
#   While the study is on, the students run in every order in turn (one order per profiled block): a model's measured time depended on its place in the sequence (job 4967621).
#   STUDY_METRICS=0 switches it off; STUDY_LOG_EVERY=100 steps per logged interval; STUDY_PROFILE_EVERY=25 (every 25th step is timed with CUDA events: one synchronisation per timed step).
# Tunables (env): STAGES (decoder,student), SMOKE, SEG_DIR, TEACHER_DIR, CHECKPOINT_DIR, LR_SCALE_EXPONENT, DECODER_LR, TEACHER_LR, STUDENT_LR, SAVE_FREQ,
# SEG_MAX_STEPS_PER_EPOCH, SAM_DECODER_EPOCHS, TEACHER_STUDENT_EPOCHS, SEG_MAX_FRAMES, SEG_NUM_WORKERS, GRAD_CLIP_NORM, SEG_LOG_EVERY, STUDY_METRICS, STUDY_NAME, STUDY_LOG_EVERY, STUDY_PROFILE_EVERY, PROJECT_DIR, VENV_NAME.

# --- User-configurable ---
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
VENV_NAME=${VENV_NAME:-segEnv}
SEG_DIR=${SEG_DIR:-$CLUSTER_HOME/scratch/segmentation}
STAGES=${STAGES:-decoder,student}

# --- Credentials (never committed): the environment, else $PROJECT_DIR/.secrets.env (git-ignored; see the README), else, for old setups, the key kept in train.sh ---
[ -f "$PROJECT_DIR/load_secrets.sh" ] && . "$PROJECT_DIR/load_secrets.sh" && load_secrets
# --- Weights & Biases key: environment first, then the one place it is kept today (train.sh) ---
if [ -z "${WANDB_API_KEY:-}" ] && [ -f "$PROJECT_DIR/train.sh" ]; then
    WANDB_API_KEY=$(grep -m1 '^WANDB_API_KEY=' "$PROJECT_DIR/train.sh" | sed -e 's/^WANDB_API_KEY=//' -e 's/^"//' -e 's/"$//')
fi
if [ ${#WANDB_API_KEY} -ne 40 ]; then
    echo "Error: WANDB_API_KEY must be exactly 40 characters (got ${#WANDB_API_KEY}). Put it in .secrets.env (see the README) or export it. Get it from https://wandb.ai/authorize."
    exit 1
fi

# --- Sanity checks ---
if [ ! -d "$PROJECT_DIR" ]; then echo "Error: project directory $PROJECT_DIR does not exist."; exit 1; fi
if [ ! -f "$PROJECT_DIR/train.py" ]; then echo "Error: $PROJECT_DIR/train.py does not exist."; exit 1; fi
case ",$STAGES," in *,decoder,*|*,student,*) ;; *) echo "Error: STAGES must contain decoder and/or student (got '$STAGES')."; exit 1 ;; esac
for f in "$SEG_DIR/pack/train.bin" "$SEG_DIR/pack/train.idx" "$SEG_DIR/pack/val.bin" "$SEG_DIR/pack/val.idx"; do
    if [ ! -f "$f" ]; then echo "Error: $f not found. Build the dataset with: sbatch data/finalize_segmentation.sh"; exit 1; fi
done

# --- Environment ---
module purge
module load gcc
export http_proxy=http://proxy:8888 https_proxy=http://proxy:8888 HTTP_PROXY=http://proxy:8888 HTTPS_PROXY=http://proxy:8888
export WANDB_CORE=false
export OMP_NUM_THREADS=4
export PATH="$CLUSTER_HOME/barn/miniconda3/envs/$VENV_NAME/bin:$PATH"

# --- What train.py is told (all of these are read from the environment in train.py's HYPERPARAMS) ---
export ENABLE_SEGMENTATION=1
export TRAIN_STAGES=$STAGES
export SEG_LOCAL_DIR=$SEG_DIR
export TEACHER_DIR=${TEACHER_DIR:-$PROJECT_DIR/weights}                    # the final CLIP text encoder and Prior
# Decoder/student checkpoints: a separate folder, so nothing here can touch the CLIP/Prior files, and on scratch, because the home area (barn) has a small
# quota and every save briefly holds old and new copies (about 1.5 GB for the student phase: 4 models, 4 Adam states, latest and best). Copy the final
# *_best_* files into weights/ when the run is done; they are small.
export CHECKPOINT_DIR=${CHECKPOINT_DIR:-$(dirname "$SEG_DIR")/weights_seg}
export LR_SCALE_EXPONENT=${LR_SCALE_EXPONENT:-0}
export SAVE_FREQ=${SAVE_FREQ:-2000}
export SEG_MAX_FRAMES=${SEG_MAX_FRAMES:-16}
if [ "${SMOKE:-0}" = "1" ]; then
    export SEG_MAX_STEPS_PER_EPOCH=${SEG_MAX_STEPS_PER_EPOCH:-40} SAVE_FREQ=${SMOKE_SAVE_FREQ:-20} SEG_LOG_EVERY=${SEG_LOG_EVERY:-5}
    # Every smoke job gets its OWN checkpoint folder (<CHECKPOINT_DIR>_smoke_<variant>_<jobid>): a finished checkpoint from an earlier smoke job in a shared
    # folder makes train.py skip the phase (jobs 4923343/4923344 trained nothing), and two variants in one folder overwrite each other or load each other's
    # weights (4923351). Set SMOKE_CHECKPOINT_DIR to choose the folder yourself (e.g. to test a resume). Nothing is ever deleted: move old smoke folders aside.
    export CHECKPOINT_DIR=${SMOKE_CHECKPOINT_DIR:-${CHECKPOINT_DIR}_smoke_${SAM_VARIANT:-legacy}_${SLURM_JOB_ID:-manual}}
    export SAM_DECODER_EPOCHS=${SAM_DECODER_EPOCHS:-1} TEACHER_STUDENT_EPOCHS=${TEACHER_STUDENT_EPOCHS:-1}
fi
echo "stages=$TRAIN_STAGES smoke=${SMOKE:-0} seg=$SEG_LOCAL_DIR teacher=$TEACHER_DIR checkpoints=$CHECKPOINT_DIR lr_scale_exponent=$LR_SCALE_EXPONENT save_freq=$SAVE_FREQ study_metrics=${STUDY_METRICS:-1} study_name=${STUDY_NAME:-student-study-$SLURM_JOB_ID}"
echo "decoder: SAM_VARIANT=${SAM_VARIANT:-legacy} DECODER_OPT=${DECODER_OPT:-adam} DECODER_LR=${DECODER_LR:-default} DECODER_WEIGHT_DECAY=${DECODER_WEIGHT_DECAY:-default} TEACHER_OPT=${TEACHER_OPT:-adamw_grouped} TEACHER_WEIGHT_DECAY=${TEACHER_WEIGHT_DECAY:-default(0.01)} STUDENT_OPT=${STUDENT_OPT:-adamw_grouped} STUDENT_LR=${STUDENT_LR:-default(1e-4)} STUDENT_WEIGHT_DECAY=${STUDENT_WEIGHT_DECAY:-default(0.01)} STUDENT_PAD_MASK=${STUDENT_PAD_MASK:-1} STUDENT_PRIOR_WEIGHT=${STUDENT_PRIOR_WEIGHT:-1.0} STUDENT_KD=${STUDENT_KD:-bce} STUDENT_REJECTED_DIR=${STUDENT_REJECTED_DIR:-off} STUDENT_REJECTED_FRACTION=${STUDENT_REJECTED_FRACTION:-1} STUDENT_REJECTED_KD_SCALE=${STUDENT_REJECTED_KD_SCALE:-1}"
echo "student phase: STUDENT_ARMS=${STUDENT_ARMS:-teacher,student,ablation} STUDENT_REJECTED_AS=${STUDENT_REJECTED_AS:-shared} STUDENT_SAM3_LABELS=${STUDENT_SAM3_LABELS:-none} STUDENT_SAM3_MIN_SCORE=${STUDENT_SAM3_MIN_SCORE:-0} DECODER_DIR=${DECODER_DIR:-<CHECKPOINT_DIR>}"
[ -f "$SEG_DIR/pack/manifest.json" ] && { echo "pack manifest:"; cat "$SEG_DIR/pack/manifest.json"; echo; }

cd "$PROJECT_DIR"
echo "Python executable: $(which python)"

# --- Distributed launch (same rendezvous and NCCL settings as train.sh) ---
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_IP=$(srun --nodes=1 --ntasks=1 -w "$MASTER_ADDR" hostname -I | awk '{print $1}')
export MASTER_PORT=${MASTER_PORT:-29500}
export NO_PROXY="localhost,127.0.0.1,.ccni.rpi.edu,$MASTER_ADDR,$MASTER_IP"
export no_proxy=$NO_PROXY
export NCCL_SOCKET_IFNAME=^docker,lo
export GLOO_SOCKET_IFNAME=^docker,lo
export NCCL_DEBUG=WARN
export NCCL_TIMEOUT=5400000
export NCCL_IB_TIMEOUT=23
export NCCL_IB_RETRY_CNT=7

# One rank per GPU this job was given on each node (6 by default; fewer if you asked for fewer: --gres=gpu:2). A smoke test on 2 GPUs also exercises the
# gradient exchange between GPUs, and it is much easier to schedule than a whole node.
# Counted from what SLURM allocated (SLURM_GPUS_ON_NODE, else the devices in CUDA_VISIBLE_DEVICES), never from nvidia-smi, which may list the whole node.
if [ -z "${GPUS_PER_NODE:-}" ]; then
    if [ -n "${SLURM_GPUS_ON_NODE:-}" ]; then GPUS_PER_NODE=$SLURM_GPUS_ON_NODE
    elif [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=',' read -ra _DEVS <<< "$CUDA_VISIBLE_DEVICES"; GPUS_PER_NODE=${#_DEVS[@]}
    else GPUS_PER_NODE=6; fi
fi
echo "Starting distributed training: nodes=$SLURM_NNODES gpus_per_node=$GPUS_PER_NODE master=$MASTER_IP:$MASTER_PORT"
# Open files: the soft limit (often 1024) is raised as far as the system allows, and written to the log (srun hands the limit on to the tasks).
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
echo "open-file limit: soft $(ulimit -Sn), hard $(ulimit -Hn)"
srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 \
    python -m torch.distributed.run \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=$GPUS_PER_NODE \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_IP:$MASTER_PORT \
    "$PROJECT_DIR/train.py" \
    --token "not-needed-for-segmentation" \
    --wandb_key "$WANDB_API_KEY"

EXIT_CODE=$?
echo "train.py exited with code $EXIT_CODE"
exit $EXIT_CODE      # a failure must show as failed, or a chained --dependency=afterok job would start after it
