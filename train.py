# train.py
import os
os.environ["HF_HUB_HTTP_TIMEOUT"] = "3600"

import socket
socket.setdefaulttimeout(3600)

import datasets
datasets.config.DOWNLOAD_DEFAULT_TIMEOUT = 3600
datasets.config.MAX_RETRIES = 10

import requests
import time
import random
import datetime
from urllib.parse import urlparse

_HF_HOSTS = ("huggingface.co", "hf.co")

def _is_hf_host(url: str) -> bool:
    host = urlparse(url).hostname or ""
    return host == "huggingface.co" or host == "hf.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co")

# These patches exist to make Hugging Face Hub calls (model/dataset metadata,
# HF-hosted file downloads) resilient to HF's ~5-minute rate-limit quota. They must
# NOT apply their long default timeout / HF-quota retry-sleep to arbitrary
# non-HF requests (e.g. LAION's per-image fetches to random external hosts in
# data/custom400m.py, which pass their own short, explicit timeout) — doing so
# previously meant a single slow/rate-limited image host could stall the whole
# LAION download for up to an hour (clobbered timeout) or ~105 minutes (HF-quota
# retry loop applied to a non-HF 429), with the loop then repeating per batch.
_original_send = requests.Session.send
def _patched_send(self, request, **kwargs):
    kwargs.setdefault('timeout', 3600)
    if not _is_hf_host(request.url):
        return _original_send(self, request, **kwargs)
    for attempt in range(15):
        response = _original_send(self, request, **kwargs)
        if response.status_code == 429:
            sleep_duration = 310 + random.uniform(0, 120)
            print(f"Worker hit Hugging Face 5-minute quota. Sleeping for {sleep_duration/60:.1f} minutes...")
            time.sleep(sleep_duration)
            continue
        return response
    return _original_send(self, request, **kwargs)

requests.Session.send = _patched_send

_original_request = requests.Session.request
def _patched_request(self, method, url, **kwargs):
    kwargs.setdefault('timeout', 3600)
    return _original_request(self, method, url, **kwargs)
requests.Session.request = _patched_request

import torch
import re
import itertools
import contextlib
import glob
import shutil
import wandb_safe          # before anything touches wandb: it sets WANDB__DISABLE_SERVICE (see wandb_safe.py)
import wandb
import argparse
from torch.utils.data import DataLoader, DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from models.clip_model import create_text_encoder, create_image_encoder, CLIPWrapper, clip_contrastive_loss
from models.prior_model import create_prior, PriorLoss
from models.SAM_model import iou_loss, create_SAM, make_optimizer
from models.distill_model import create_Student
import student_telemetry        # the paper's measurements of the student phase (CHANGES.md 7zzzf)
from data.custom400m import adaptive_collate, get_laion_dataset, LAION_LOCAL_DEFAULT_DIR
from data.segmentation import (
    SAM_adaptive_collate, SAM_adaptive_collate_with_sam3, SAM_adaptive_collate_with_sam3_flag,
    SegmentationDataset, get_segmentation_dataset,
)
from data.segmentation_pack import ChainedRecords, PackedRecords, pack_part_dirs
import math
from torch.optim.lr_scheduler import LambdaLR

# Total DDP workers (nodes * GPUs/node) for this job -- torchrun sets WORLD_SIZE
# to exactly this in every rank's environment before the process even starts
# (train.sh: --nnodes=$SLURM_NNODES --nproc_per_node=6). The *_LR base values
# below are single-worker Optuna-tuned rates (see tune.py's objective_* studies,
# which run single-GPU with no DDP scaling); multiplying by this keeps the
# linear-scale-by-worker-count this project has always used, but reading it live
# instead of hardcoding the node count means it can't go stale the next time the
# allocation is resized -- a hardcoded "* 15 * 6" (15 nodes x 6 GPUs/node, from a
# since-downsized deployment) previously left CLIP_LR ~3x higher than even that
# formula's own target once the job moved to 5 nodes, and was the prime suspect
# in a training run where CLIP loss stayed pinned at ln(batch_size) for 17,900+
# batches (representation collapse -- CLIP's batch-contrastive loss has a
# degenerate "collapse everything to one point" fixed point that an oversized LR
# can fall into and get stuck at; Prior's per-sample loss has no such shortcut,
# which is why it kept training fine at a similarly-stale LR).
_DDP_WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
# Exponent applied to _DDP_WORLD_SIZE when scaling the single-worker-tuned base
# LRs below: 1.0 = linear (this project's original nodes*gpus_per_node scaling),
# 0.5 = sqrt (gentler; often preferred for Adam, whose per-parameter adaptive
# step size already absorbs some of what linear batch/worker scaling exists to
# compensate for), 0.0 = no scaling at all (always use the raw tuned value).
# Override with env LR_SCALE_EXPONENT. A CLIP run at the default 1.0 (world size
# 30) reached full peak LR and collapsed (clip_sim_margin stayed ~0 the entire
# run, clip_logit_scale monotonically driven toward its floor) -- the base *_LR
# values themselves also date from a tune.py sweep run against an earlier,
# pre-packed-dataset version of this pipeline and may simply be stale; see
# tune.py for the up-to-date search.
_LR_SCALE_EXPONENT = float(os.environ.get("LR_SCALE_EXPONENT", 1.0))
_LR_SCALE = _DDP_WORLD_SIZE ** _LR_SCALE_EXPONENT

# CLIP gets its own scaling exponent, defaulted to 0.0 (no world-size scaling at
# all) rather than inheriting the shared 1.0 above. A tune.py sweep at the
# current dataset/batch size (30 trials, 2 epochs x 20000 samples, single GPU --
# see tune.py) mapped out where this loss actually collapses at batch_size=32:
# several trials with lr in the 1.8e-4-4.2e-4 range collapsed (clip_sim_margin
# ~0) while lr around 1e-5-4e-5 (paired with adequate weight_decay) showed real,
# non-collapsed learning. Linearly scaling the new tuned base by world size 30
# would land at ~3.2e-4 -- squarely in that sweep's own collapsed range -- so
# unlike Prior/Decoder/Teacher/Student (unrelated losses/architectures, not
# retested here, still default to the shared linear behavior above), CLIP
# defaults to trusting the fresh single-GPU tuning result at face value instead
# of extrapolating it to more workers with no supporting evidence. Override with
# env CLIP_LR_SCALE_EXPONENT if you want to experiment with scaling it anyway.
_CLIP_LR_SCALE_EXPONENT = float(os.environ.get("CLIP_LR_SCALE_EXPONENT", 0.0))
_CLIP_LR_SCALE = _DDP_WORLD_SIZE ** _CLIP_LR_SCALE_EXPONENT

# ======== Hyperparameters & Setup ========
HYPERPARAMS = {
    # Override with env CLIP_EPOCHS/PRIOR_EPOCHS -- lets a deployment run the
    # phases separately (e.g. CLIP_EPOCHS=3 PRIOR_EPOCHS=0 to train+verify CLIP
    # alone, then a later run with the real PRIOR_EPOCHS once satisfied) without
    # editing source between submissions. main() already skips any phase whose
    # checkpoint epoch has reached its target, so a 0 here just means "not yet".
    "CLIP_EPOCHS": int(os.environ.get("CLIP_EPOCHS", 10)),
    "PRIOR_EPOCHS": int(os.environ.get("PRIOR_EPOCHS", 2)),
    "SAM_DECODER_EPOCHS": int(os.environ.get("SAM_DECODER_EPOCHS", 1)),
    "TEACHER_STUDENT_EPOCHS": int(os.environ.get("TEACHER_STUDENT_EPOCHS", 2)),
    # Override any of these 5 with env CLIP_LR/PRIOR_LR/DECODER_LR/TEACHER_LR/
    # STUDENT_LR to pin an exact value regardless of _LR_SCALE/_CLIP_LR_SCALE
    # (e.g. to isolate "was the worker count stale" from "is worker-count
    # scaling itself too aggressive for this loss").
    # CLIP_LR/CLIP_WEIGHT_DECAY/CLIP_TEXT_LAYERS/CLIP_IMAGE_LAYERS below are from
    # tune.py's best clip trial (trial 24, val_loss 3.3225, real clip_sim_margin
    # -- not one of the collapsed trials); the previous values here predated the
    # packed dataset entirely and are the ones that caused the collapse this
    # replaces.
    "CLIP_LR": float(os.environ.get("CLIP_LR", 1.0628694353063869e-05 * _CLIP_LR_SCALE)),
    # Fixed at the value validated in trial 4830412/4830445 (6 GPUs, 0.000891 x 6), not scaled
    # by world size. Linear scaling at 30 GPUs would give 0.027, roughly five times the
    # validated value and untested. Override with env PRIOR_LR.
    "PRIOR_LR": float(os.environ.get("PRIOR_LR", 0.0053435695590221)),
    "DECODER_LR": float(os.environ.get("DECODER_LR", 0.00016307606821852968 * _LR_SCALE)), # For SAM Decoder training
    "TEACHER_LR": float(os.environ.get("TEACHER_LR", 1.2712963218218995e-05 * _LR_SCALE)), # For teacher fine-tuning during student training
    # The student's old values (Adam with L2 decay, lr 0.00925) collapsed every weight to zero in the student probes (CHANGES.md 7zzj). With decoupled decay 5e-5 to 1e-4 trains and 2e-4 does not leave
    # the plateau (7zzl); in round 3 (7zzo) 1e-4 beat 5e-5 for the no-teacher control (0.281 against 0.269) and the teacher recipe (0.294 against 0.270), and every run at 1e-4 trained: the default.
    "STUDENT_LR": float(os.environ.get("STUDENT_LR", 1e-4 * _LR_SCALE)),
    # Decoupled (AdamW) decay: lr*wd applied per step, so this is a much milder
    # value than the old L2 figure (6.8e-4, tuned under Adam). 0.01 is the usual
    # AdamW default. Override with env CLIP_WEIGHT_DECAY.
    "CLIP_WEIGHT_DECAY": float(os.environ.get("CLIP_WEIGHT_DECAY", 0.01)),
    # Decoupled (AdamW) decay, same reasoning as CLIP_WEIGHT_DECAY. The old L2
    # value (3e-6, tuned under Adam) is effectively no decay under AdamW.
    # Override with env PRIOR_WEIGHT_DECAY.
    "PRIOR_WEIGHT_DECAY": float(os.environ.get("PRIOR_WEIGHT_DECAY", 0.01)),
    # DECODER_OPT / TEACHER_OPT: adam (the default, unchanged: torch.optim.Adam, the decay is added to the gradient), adamw (decoupled, every tensor) or adamw_grouped (decoupled, none on
    # biases/norm gains/embeddings/queries). The decoder of job 4919984, trained with adam and 0.0025, ended with every weight below 0.17 (CHANGES.md 7zw); data/decoder_probe.py compares
    # the settings. NOTE that under adamw the number means something else (lr * wd * w per step): 0.01 is the usual value, 0.0025 would be almost no decay. The decoder's design is
    # chosen by env SAM_VARIANT (legacy | grid | grid28, models/SAM_model.py).
    "DECODER_OPT": os.environ.get("DECODER_OPT", "adam"),
    "DECODER_WEIGHT_DECAY": float(os.environ.get("DECODER_WEIGHT_DECAY", 0.002503434387763064)),
    "TEACHER_OPT": os.environ.get("TEACHER_OPT", "adamw_grouped"),                   # the teacher's fine-tuning in the student phase (was adam: the form that collapsed the first decoder)
    "TEACHER_WEIGHT_DECAY": float(os.environ.get("TEACHER_WEIGHT_DECAY", 0.01)),
    # STUDENT_OPT: the optimizer of the three students (distilled, ablation, SAM3-distilled) in the student phase; same choices and same caveat as DECODER_OPT (their old recipe, Adam with
    # an L2 decay of 0.0081 at lr 0.0092, is the form that collapsed the first decoder). data/student_probe.py compares the settings; pick STUDENT_OPT / STUDENT_LR / STUDENT_WEIGHT_DECAY from it.
    "STUDENT_OPT": os.environ.get("STUDENT_OPT", "adamw_grouped"),
    "STUDENT_WEIGHT_DECAY": float(os.environ.get("STUDENT_WEIGHT_DECAY", 0.01)),
    # The teacher's influence on the students (CHANGES.md 7zzm). The old term, an L1 between the student's and the teacher's probabilities, carries about a quarter of the truth loss's gradient and
    # is mostly parallel to it (the teacher's mask is a blurred version of the truth), so it cannot help; what the teacher has that the labels do not is its pretrained text understanding (the CLIP
    # text encoder and the Prior), which the compact student must learn from masks alone. STUDENT_PRIOR_WEIGHT turns on a training-only readout that makes the DISTILLED student's text features
    # predict the teacher's Prior grid (0 = off). STUDENT_PAD_MASK makes all three students ignore the 70 padding tokens of a 77-token caption (the ablation too: it must differ only by the teacher).
    # STUDENT_KD l1 | bce, STUDENT_KD_WEIGHT, STUDENT_KD_TEMP: how the teacher's mask is used (models/distill_model.py create_Student). Round 3 (CHANGES.md 7zzo): the Prior readout is what helps (plateau
    # ended twice as early, +0.010 and +0.016 over the control in two seeds); the L1 term did nothing (+0.003; its gradient points AGAINST the truth term early in training); the soft-label term
    # ('bce', T=2) carries a real gradient (about the size of the truth term's) and gave the best run together with the readout (0.301, one seed): the defaults.
    "STUDENT_PAD_MASK": int(os.environ.get("STUDENT_PAD_MASK", 1)),
    "STUDENT_PRIOR_WEIGHT": float(os.environ.get("STUDENT_PRIOR_WEIGHT", 1.0)),
    "STUDENT_KD": os.environ.get("STUDENT_KD", "bce"),
    "STUDENT_KD_WEIGHT": float(os.environ.get("STUDENT_KD_WEIGHT", 1.0)),
    "STUDENT_KD_TEMP": float(os.environ.get("STUDENT_KD_TEMP", 2.0)),
    # DISTILLATION-ONLY data (CHANGES.md 7zzn): STUDENT_REJECTED_DIR is the folder of the 30 parts built by data/rejected_pack.sh (<seg>/rejected_parts): the 4.17 M masks whose caption the first
    # captioner's rules or judge rejected, with that ORIGINAL caption. The student phase then runs on the main pack followed by them (11.25 M entries), and on a rejected entry the distilled
    # student learns from the teacher's mask (and the Prior readout of its caption) alone: the truth mask is not trusted, so the ablation gets no loss from it and the teacher is not fine-tuned on
    # it. STUDENT_REJECTED_FRACTION keeps every k-th entry of each part (k = round(1 / fraction)); STUDENT_REJECTED_KD_SCALE scales the teacher's term on those entries. Empty = off (the old run).
    "STUDENT_REJECTED_DIR": os.environ.get("STUDENT_REJECTED_DIR", ""),
    "STUDENT_REJECTED_FRACTION": float(os.environ.get("STUDENT_REJECTED_FRACTION", 1.0)),
    "STUDENT_REJECTED_KD_SCALE": float(os.environ.get("STUDENT_REJECTED_KD_SCALE", 1.0)),
    # THE SAME DATA FOR EVERY MODEL (CHANGES.md 7zzy). STUDENT_ARMS: which models the student phase trains: 'teacher,student,ablation' (default: the teacher fine-tune, the distilled student, the ablation),
    # the same plus ',sam3' (also the student distilled from SAM 3's frozen masks), or 'sam3' alone (a job without any teacher forward pass, on the same data in the same order, for when SAM 3's masks
    # exist). STUDENT_REJECTED_AS: 'shared' (default) = the entries of STUDENT_REJECTED_DIR are ordinary training entries (image, caption, truth mask) for EVERY model, so all models see identical data and
    # differ only in their loss; 'distill_only' = the first design (CHANGES.md 7zzn): on those entries only the distilled student learns, from the teacher's mask (STUDENT_REJECTED_KD_SCALE).
    # STUDENT_SAM3_LABELS: the folder of data/sam3_labels.py's output (shard_*/ with keys.npy); STUDENT_SAM3_MIN_SCORE: SAM 3's own confidence below which its mask is not used (an entry without a
    # usable SAM 3 mask trains the SAM3 student on the truth alone, like the ablation); STUDENT_SAM3_KD_WEIGHT: the weight of the binary cross-entropy to SAM 3's mask.
    # DECODER_DIR: where the finished decoder (sam_decoder_best_*) is read from, when the student phase writes to a NEW CHECKPOINT_DIR (default: CHECKPOINT_DIR itself).
    "STUDENT_ARMS": os.environ.get("STUDENT_ARMS", "teacher,student,ablation"),
    "STUDENT_REJECTED_AS": os.environ.get("STUDENT_REJECTED_AS", "shared"),
    "STUDENT_SAM3_LABELS": os.environ.get("STUDENT_SAM3_LABELS", ""),
    "STUDENT_SAM3_MIN_SCORE": float(os.environ.get("STUDENT_SAM3_MIN_SCORE", 0.0)),
    "STUDENT_SAM3_KD_WEIGHT": float(os.environ.get("STUDENT_SAM3_KD_WEIGHT", 1.0)),
    "DECODER_DIR": os.environ.get("DECODER_DIR", ""),
    "WARMUP_STEPS": int(os.environ.get("WARMUP_STEPS", 1000)),
    # Real gradient clipping (applied every step), not just the diagnostic
    # clip_grad_norm_ calls in train_clip/train_prior which used max_norm=1e10
    # purely to measure the norm without ever actually clipping. Root-caused
    # CLIP's text_features going non-finite ~30% into epoch 1 (train-slurm-
    # 4794283, reproducible at nearly the same batch across separate runs with
    # the fixed seed=42 -- a deterministic trajectory, not a race) to this:
    # nothing bounded gradient magnitude anywhere in this file, and CLIP's text
    # encoder is a 19-layer transformer (deep relative to its 5-layer image
    # encoder, and relative to the ~1250-step tuning trials that validated this
    # depth) with no other stabilization (no autocast/loss scaling, plain Adam).
    # 1.0 is the standard default for transformer training. Override with env
    # GRAD_CLIP_NORM.
    "GRAD_CLIP_NORM": float(os.environ.get("GRAD_CLIP_NORM", 1.0)),
    "MIN_LR_RATIO": 0.01,
    "LAION_VAL_SIZE": int(os.environ.get("LAION_VAL_SIZE", 10000)),
    # tune.py's clip sweep (30 trials) tried batch sizes in {32,64,128}: every
    # trial with a real (non-collapsed) clip_sim_margin used batch_size=32, and
    # every batch=64/128 trial either collapsed or landed well above 32's best
    # losses. Caveat: TUNE_TOTAL_SAMPLES/TUNE_EPOCHS were fixed across trials, so
    # a larger batch also meant fewer gradient steps in that same sample budget
    # -- this result may be entangled with steps-per-trial as much as batch size
    # itself. Still the empirically-best value from real data, so keeping it.
    "CLIP_BATCH_SIZE": int(os.environ.get("CLIP_BATCH_SIZE", 32)),
    # From the same trial 24 as CLIP_LR/CLIP_WEIGHT_DECAY above -- previously
    # create_text_encoder()/create_image_encoder() were called bare everywhere
    # (their own factory defaults, 11/6, never actually tuned). Every call site
    # that constructs a text/image encoder meant to share weights with CLIP's
    # training run must use the same depth -- see train_clip/train_prior/
    # train_SAM_decoder/train_student.
    "CLIP_TEXT_LAYERS": int(os.environ.get("CLIP_TEXT_LAYERS", 19)),
    "CLIP_IMAGE_LAYERS": int(os.environ.get("CLIP_IMAGE_LAYERS", 5)),
    # create_prior() was being called bare in train_prior/train_SAM_decoder/
    # train_student -- same miss as CLIP_TEXT_LAYERS/CLIP_IMAGE_LAYERS above,
    # silently using the factory's num_layers=2 default instead of this. 12
    # matches both the Prior class's own internal default and tune.sh's
    # PRIOR_LAYERS. Override with env PRIOR_LAYERS.
    "PRIOR_LAYERS": int(os.environ.get("PRIOR_LAYERS", 12)),
    # Dropout inside Prior's decoder layers. Defaults to 0.1, PyTorch's own default, which is what
    # every Prior run so far used without it being a setting. Override with env PRIOR_DROPOUT.
    "PRIOR_DROPOUT": float(os.environ.get("PRIOR_DROPOUT", 0.1)),
    "PRIOR_BATCH_SIZE": int(os.environ.get("PRIOR_BATCH_SIZE", 32)),
    # What Prior is conditioned on. "text" (default) is the real pipeline. "image" is a DIAGNOSTIC
    # ONLY: it feeds Prior the teacher's own pooled image vector, so the caption plays no part. Its
    # loss is an upper bound on what Prior could reach if the conditioning carried the image's
    # overall content, which separates "the caption is the limit" from "Prior is the limit".
    # Never use image-conditioned weights as the real Prior.
    "PRIOR_COND": os.environ.get("PRIOR_COND", "text"),
    # Run the end-of-epoch validation + checkpoint only every N epochs (and always on the last).
    # 1 = every epoch. Raise it for runs with many tiny epochs (e.g. the overfit test), where
    # writing a ~1.4 GB checkpoint per epoch dominates the runtime.
    "PRIOR_EVAL_EVERY": int(os.environ.get("PRIOR_EVAL_EVERY", 1)),
    "DECODER_BATCH_SIZE": int(os.environ.get("DECODER_BATCH_SIZE", 1)),
    "STUDENT_BATCH_SIZE": int(os.environ.get("STUDENT_BATCH_SIZE", 1)),
    # Cap on LAION training records. 0 = use the entire corpus (the packed dataset
    # (built by the retired LAION packer) is mmap'd, so "all ~40M" costs no extra RAM).
    # A positive value truncates -- applied on a round-robin interleave across
    # shards, so a truncated set stays an even draw. Override with env
    # LAION_TOTAL_SAMPLES. Without a pack/ dir this instead caps the eager
    # train.jsonl.gz read and must be > 0 and <= the file's record count.
    "LAION_TOTAL_SAMPLES": int(os.environ.get("LAION_TOTAL_SAMPLES", 0)),
    "LAION_DOWNLOAD_WORKERS": 16,
    # Segmentation/SAM-decoder/student phases need SA-1B/SA-V (+ SAM-3 ground truth)
    # data that hasn't been generated yet -- leave this off until
    # the segmentation pipeline of data/ (see README) has actually been run, or main() will try to build/read a dataset that isn't
    # there. Override with env ENABLE_SEGMENTATION=1.
    "ENABLE_SEGMENTATION": os.environ.get("ENABLE_SEGMENTATION", "0") == "1",
    # Which phases this job may run: any of clip, prior, decoder, student (comma separated). The default is all of them, as before. The
    # segmentation job sets "decoder,student" so it can never reach for the LAION corpus (CLIP and Prior are finished and that data is gone).
    "TRAIN_STAGES": os.environ.get("TRAIN_STAGES", "clip,prior,decoder,student"),
    # An "epoch" of the decoder/student phases is one pass over this rank's share of the packed dataset, which at SA-1B scale is far more
    # than 2000 steps (the schedule used to assume exactly 2000). SEG_MAX_STEPS_PER_EPOCH shortens an epoch (smoke tests, a time budget);
    # 0 = the whole share. The learning-rate schedule is built from the real step count, with SEG_WARMUP_STEPS of warm-up (0 = 5% of the
    # steps, at most WARMUP_STEPS).
    "SEG_MAX_STEPS_PER_EPOCH": int(os.environ.get("SEG_MAX_STEPS_PER_EPOCH", 0)),
    "SEG_WARMUP_STEPS": int(os.environ.get("SEG_WARMUP_STEPS", 0)),
    "SEG_NUM_WORKERS": int(os.environ.get("SEG_NUM_WORKERS", 4)),
    "SEG_LOG_EVERY": int(os.environ.get("SEG_LOG_EVERY", 100)),         # steps between progress lines (and W&B points) in the decoder/student phases
    # Consecutive optimizer steps with a non-finite gradient (each is skipped) before the run stops.
    "SEG_MAX_BAD_STEPS": int(os.environ.get("SEG_MAX_BAD_STEPS", 50)),
    "SEG_VAL_SIZE": 2000,
    # Every SAVE_FREQ batches a validation pass also writes the full checkpoint set
    # (~0.9 GB weights, plus ~2 GB AdamW state for CLIP). At full scale 50 would be
    # about 8,000 writes per run. Override with env SAVE_FREQ.
    "SAVE_FREQ": int(os.environ.get("SAVE_FREQ", 2000)),
    # Override with env CHECKPOINT_DIR so experiments don't resume from, or prune,
    # the main run's checkpoints.
    "CHECKPOINT_DIR": os.environ.get("CHECKPOINT_DIR", "weights"),
    # Teacher source for train_prior: the CLIP ground-truth checkpoints live here.
    "TEACHER_DIR": os.environ.get("TEACHER_DIR", "weights"),
    # Prior's own checkpoints go here, so they never mix with the ground-truth CLIP files.
    "PRIOR_CHECKPOINT_DIR": os.environ.get("PRIOR_CHECKPOINT_DIR", os.path.join("weights", "prior")),
    "WANDB_PROJECT_NAME": os.environ.get("WANDB_PROJECT_NAME", "Zero Shot Segmentation"),
    "WANDB_ENTITY_NAME": "adityaasuratkal-rensselaer-polytechnic-institute",
    # THE STUDENT STUDY (CHANGES.md 7zzzf). A job whose only stage is `student` is its own W&B run, named student-study-<job id> (or STUDY_NAME, which also lets a continuation job
    # resume the same W&B run: use a NEW name for a new trial), in the group student-study. All models of the phase are trained in this one process on the same batches, so GPUs, wall
    # time and data are identical by construction; the study records what each costs (GPU energy and time) and how it learns. STUDY_METRICS=0 switches all of it off (no hook then does anything).
    # STUDY_LOG_EVERY: steps per logged interval; STUDY_PROFILE_EVERY: every n-th step is timed with CUDA events (each timed step costs one synchronisation).
    "STUDY_METRICS": int(os.environ.get("STUDY_METRICS", 1)),
    "STUDY_NAME": os.environ.get("STUDY_NAME", ""),
    "STUDY_LOG_EVERY": int(os.environ.get("STUDY_LOG_EVERY", 100)),
    "STUDY_PROFILE_EVERY": int(os.environ.get("STUDY_PROFILE_EVERY", 25)),
}

def get_device():
    forced = os.environ.get("TRAIN_DEVICE")          # cpu | cuda | mps; for testing the loops on a laptop (an MPS device cannot take part in gloo collectives)
    if forced:
        return forced
    if torch.cuda.is_available():
        return 'cuda'
    elif torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'
device = get_device()

def setup_ddp():
    # NCCL on the cluster; gloo when there is no GPU, which lets the training loops be exercised on a CPU (torchrun --nproc_per_node=2).
    dist.init_process_group(
        backend="nccl" if torch.cuda.is_available() else "gloo",
        timeout=datetime.timedelta(hours=4)
    )
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

def _local_device():
    """The GPU this rank owns, or the plain device when there is none."""
    if torch.cuda.is_available() and "LOCAL_RANK" in os.environ:
        return torch.device(f'cuda:{int(os.environ["LOCAL_RANK"])}')
    return torch.device(device)

def _wrap_ddp(model, find_unused_parameters=False):
    if torch.cuda.is_available():
        return DDP(model, device_ids=[int(os.environ["LOCAL_RANK"])], find_unused_parameters=find_unused_parameters)
    return DDP(model, find_unused_parameters=find_unused_parameters)

def is_main_process():
    return dist.get_rank() == 0

def print0(*args, **kwargs):
    """print() on rank 0 only. Under torchrun every rank runs main(), so a bare print shows up
    once per GPU (30 identical lines for a 5-node job)."""
    if is_main_process():
        print(*args, **kwargs)

# ======== Helper Function for Checkpoints ========
def _grad_norm(params):
    """L2 norm over the gradients of params (pre-clip, measurement only)."""
    grads = [p.grad.detach().float().norm(2) for p in params if p.grad is not None]
    if not grads:
        return torch.zeros((), device=device)
    return torch.stack(grads).norm(2)

def get_latest_epoch_checkpoint(directory, prefix):
    if not os.path.isdir(directory):
        return None, 0, 0
    
    files = glob.glob(os.path.join(directory, f"{prefix}_epoch_*"))
    if not files: 
        return None, 0, 0

    latest_parsed_ep = -1
    latest_parsed_ba = -1
    latest_file = None
    is_mid_epoch = False
    
    for f_path in files:
        filename = os.path.basename(f_path)
        
        match_complete = re.search(rf"{prefix}_epoch_(\d+)_complete_([0-9]+(?:\.[0-9]+)?)", filename)
        if match_complete:
            ep = int(match_complete.group(1))
            ba = float('inf')
            if ep > latest_parsed_ep or (ep == latest_parsed_ep and ba > latest_parsed_ba):
                latest_parsed_ep = ep
                latest_parsed_ba = ba
                latest_file = f_path
                is_mid_epoch = False
            continue

        match_new = re.search(rf"{prefix}_epoch_(\d+)_batch_(\d+)_([0-9]+(?:\.[0-9]+)?)", filename)
        if match_new:
            ep, ba = int(match_new.group(1)), int(match_new.group(2))
            if ep > latest_parsed_ep or (ep == latest_parsed_ep and ba > latest_parsed_ba):
                latest_parsed_ep = ep
                latest_parsed_ba = ba
                latest_file = f_path
                is_mid_epoch = True
                    
    if latest_file is None:
        return None, 0, 0
        
    if is_mid_epoch:
        return latest_file, latest_parsed_ep - 1, latest_parsed_ba
    else:
        return latest_file, latest_parsed_ep, 0

def _parse_checkpoint_loss(filename, prefix):
    """Extracts the val-loss suffix from a checkpoint filename for this prefix,
    matching the same _epoch_..._complete_LOSS / _epoch_..._batch_..._LOSS
    patterns get_latest_epoch_checkpoint/get_best_weights_checkpoint parse.
    Returns None if filename doesn't match either pattern."""
    m = re.search(rf"{prefix}_epoch_(\d+)_complete_([0-9]+(?:\.[0-9]+)?)", filename)
    if m:
        return float(m.group(2))
    m = re.search(rf"{prefix}_epoch_(\d+)_batch_(\d+)_([0-9]+(?:\.[0-9]+)?)", filename)
    if m:
        return float(m.group(3))
    return None

def get_best_weights_checkpoint(directory, prefix):
    """Returns the dedicated best-by-val-loss checkpoint for `prefix`: a
    "{prefix}_best_epoch_..." file that prune_checkpoints maintains separately
    from the latest checkpoint (see there for why it's a separate file even when
    the two happen to be the same save). Falls back to the latest checkpoint if
    nothing has been saved for this component yet."""
    if not os.path.isdir(directory):
        return None, 0, 0

    best_prefix = f"{prefix}_best"
    files = glob.glob(os.path.join(directory, f"{best_prefix}_epoch_*"))
    best_loss = float('inf')
    best_file = None
    best_epoch = -1
    best_batch = -1

    for f_path in files:
        filename = os.path.basename(f_path)
        match_complete = re.search(rf"{best_prefix}_epoch_(\d+)_complete_([0-9]+(?:\.[0-9]+)?)", filename)
        if match_complete:
            ep, loss = int(match_complete.group(1)), float(match_complete.group(2))
            if loss < best_loss:
                best_loss, best_file, best_epoch, best_batch = loss, f_path, ep, 0

        match_new = re.search(rf"{best_prefix}_epoch_(\d+)_batch_(\d+)_([0-9]+(?:\.[0-9]+)?)", filename)
        if match_new:
            ep, ba, loss = int(match_new.group(1)), int(match_new.group(2)), float(match_new.group(3))
            if loss < best_loss:
                best_loss, best_file, best_epoch, best_batch = loss, f_path, ep, ba

    if best_file is None:
        return get_latest_epoch_checkpoint(directory, prefix)

    return best_file, max(0, best_epoch), max(0, best_batch)

def _optimizer_state_path(weights_path, weights_prefix, optim_prefix):
    """Optimizer-state file that belongs to a weights checkpoint (same epoch/batch/loss suffix)."""
    d, base = os.path.split(weights_path)
    return os.path.join(d, base.replace(weights_prefix + "_", optim_prefix + "_", 1))

def _save_optimizer_state(optimizer, directory, weights_filename, weights_prefix, optim_prefix):
    """Saves optimizer state next to a just-written checkpoint, keeping only that latest copy.
    Without it, every job resubmission restarts the moment estimates from zero, which is a
    fresh warm-up in the middle of the LR schedule."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, weights_filename.replace(weights_prefix + "_", optim_prefix + "_", 1))
    tmp_path = path + f".tmp{os.getpid()}"
    torch.save(optimizer.state_dict(), tmp_path)
    os.replace(tmp_path, path)
    for old in glob.glob(os.path.join(directory, f"{optim_prefix}_*")):
        if os.path.abspath(old) != os.path.abspath(path):
            os.remove(old)

def _clip_optim_path(text_weights_path):
    return _optimizer_state_path(text_weights_path, "clip_text", "clip_optim")

def _save_clip_optimizer(optimizer, directory, text_filename):
    _save_optimizer_state(optimizer, directory, text_filename, "clip_text", "clip_optim")

def prune_checkpoints(directory, prefix, keep_path):
    """After writing keep_path (this component's just-written checkpoint), keeps
    exactly two files on disk for this component:
      * {prefix}_epoch_...       -- the latest checkpoint (== keep_path), for resume
      * {prefix}_best_epoch_...  -- a copy of whichever save has had the lowest
                                    val loss so far, for bootstrapping the next
                                    training phase
    always as two distinct files, even when the latest is also the best -- a
    predictable "always exactly one latest + one best" pair is simpler to reason
    about than a count that varies between 1 and 2. Deletes every other
    {prefix}_epoch_*/{prefix}_best_epoch_* file for this component.

    Call this right after every store_weights() call. Without it, SAVE_FREQ
    writes a full checkpoint set every ~50 batches and nothing ever removes an
    old one -- hundreds of multi-hundred-MB files pile up per component until the
    filesystem fills and torch.save itself starts failing (PytorchStreamWriter
    ... file write failed), taking the whole DDP job down mid-epoch."""
    if not keep_path or not os.path.exists(keep_path):
        return
    keep_path = os.path.abspath(keep_path)
    new_loss = _parse_checkpoint_loss(os.path.basename(keep_path), prefix)

    best_glob = os.path.join(directory, f"{prefix}_best_epoch_*")
    best_loss, best_file = None, None
    for f in glob.glob(best_glob):
        loss = _parse_checkpoint_loss(os.path.basename(f), f"{prefix}_best")
        if loss is not None and (best_loss is None or loss < best_loss):
            best_loss, best_file = loss, f

    if new_loss is not None and (best_loss is None or new_loss <= best_loss):
        # This save is the best seen so far (or the first one) -- refresh the
        # dedicated best copy. shutil.copy2 rather than a rename: keep_path must
        # go on being the "latest" file too.
        best_name = f"{prefix}_best_" + os.path.basename(keep_path)[len(prefix) + 1:]
        candidate = os.path.join(directory, best_name)
        try:
            shutil.copy2(keep_path, candidate)
            best_file = candidate
        except OSError as e:
            print(f"[checkpoint] failed to write best copy {candidate}: {e}")

    keep = {keep_path}
    if best_file:
        keep.add(os.path.abspath(best_file))
    for f in glob.glob(os.path.join(directory, f"{prefix}_epoch_*")) + glob.glob(best_glob):
        if os.path.abspath(f) not in keep:
            try:
                os.remove(f)
            except OSError as e:
                print(f"[checkpoint] failed to remove stale {f}: {e}")

def create_lr_warmup_cosine_scheduler(optimizer, warmup_steps, total_steps, min_lr_ratio=0.01):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            # Linear warmup: 0 → 1 over warmup_steps
            return current_step / max(1, warmup_steps)
        else:
            # Cosine decay: 1 → min_lr_ratio over remaining steps
            progress = min(1.0, (current_step - warmup_steps) / max(1, total_steps - warmup_steps))   # past total_steps the cosine would climb back up
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay
    
    return LambdaLR(optimizer, lr_lambda)

# ======== CLIP Training ========
def train_clip(train_dataset, val_dataset, text_start_weights, img_start_weights, wrapper_start_weights, run: wandb, start_epoch = 0, start_batch = 0):
    if is_main_process():
        print("\n=== Training CLIP ===")
    local_device = torch.device(f'cuda:{int(os.environ["LOCAL_RANK"])}') if "LOCAL_RANK" in os.environ else device

    text_encoder = create_text_encoder(num_layers=HYPERPARAMS["CLIP_TEXT_LAYERS"]).to(local_device)
    image_encoder = create_image_encoder(num_layers=HYPERPARAMS["CLIP_IMAGE_LAYERS"]).to(local_device)

    clip_model:CLIPWrapper = CLIPWrapper(text_encoder, image_encoder).to(local_device)

    optim_resume_path = None
    if start_epoch > 0 or start_batch > 0:
        # start_epoch==0 with start_batch>0 is a real, recent mid-epoch-0 checkpoint
        # (get_latest_epoch_checkpoint reports the *internal* epoch index, which is
        # 0 for anything saved during the first epoch) -- the old `start_epoch > 0`
        # guard skipped loading it entirely, silently training a freshly-initialized
        # model while still fast-forwarding the batch counter and LR schedule as if
        # weights had been restored.
        have_paths = text_start_weights and img_start_weights and wrapper_start_weights
        if have_paths and os.path.exists(text_start_weights) and os.path.exists(img_start_weights) and os.path.exists(wrapper_start_weights):
            try:
                clip_model.load_weights(wrapper_start_weights, img_start_weights, text_start_weights)
                optim_resume_path = _clip_optim_path(text_start_weights)
                print(f"Resuming CLIP training from epoch {start_epoch} batch {start_batch}")
            except Exception as e:
                # A checkpoint can be left truncated/corrupt by an interrupted save
                # (disk-full, preemption, OOM-kill mid-write); fall back to scratch
                # instead of crashing the whole DDP job on a bad torch.load.
                print(f"Warning: failed to load CLIP checkpoint ({type(e).__name__}: {e}). "
                      f"Starting CLIP from scratch.")
                start_epoch = 0
                start_batch = 0
        else:
            print(f"Warning: Checkpoint for epoch {start_epoch} batch {start_batch} not found. Starting CLIP from scratch.")
            start_epoch = 0
            start_batch = 0

    # Temperature is fixed at the CLIP init (1/0.07) by default. The learned version
    # drifted from ~14.3 down to ~2.6 over the run (train-slurm-4829134): a flat
    # softmax keeps the loss near ln(batch) even while the similarity margin grows,
    # which is exactly the plateau the log shows. Adam moves a lone scalar by roughly
    # lr per step whatever its gradient size, so nothing in the optimizer stops it.
    # Set CLIP_LEARN_LOGIT_SCALE=1 to restore the learned temperature.
    if os.environ.get("CLIP_LEARN_LOGIT_SCALE", "0") != "1":
        with torch.no_grad():
            clip_model.logit_scale.fill_(math.log(1 / 0.07))
        clip_model.logit_scale.requires_grad_(False)

    clip_model = DDP(clip_model, device_ids=[int(os.environ["LOCAL_RANK"])])
    # Built after DDP-wrapping (matches train_SAM_decoder/train_student in this
    # file) -- DDP wraps by reference rather than cloning parameter tensors, so
    # this ordering is not required for correctness, just consistency.
    # AdamW, not Adam: with grad clipping, Adam's L2 decay is added after the clip, so
    # it ends up ~100x stronger relative to the (shrunken) loss gradient. Decoupled
    # decay applies lr*wd*param directly, independent of the gradient.
    optimizer = torch.optim.AdamW(clip_model.parameters(), lr=HYPERPARAMS["CLIP_LR"], weight_decay=HYPERPARAMS["CLIP_WEIGHT_DECAY"])
    if optim_resume_path and os.path.exists(optim_resume_path):
        try:
            optimizer.load_state_dict(torch.load(optim_resume_path, map_location=local_device))
            if is_main_process():
                print(f"Restored AdamW state from {optim_resume_path}")
        except Exception as e:
            if is_main_process():
                print(f"Warning: could not restore AdamW state ({type(e).__name__}: {e}); "
                      f"moments restart from zero.")
    elif optim_resume_path and is_main_process():
        print(f"Warning: no AdamW state at {optim_resume_path}; moments restart from zero.")

    use_dist = dist.is_initialized()
    batch_size = HYPERPARAMS["CLIP_BATCH_SIZE"]
    train_sampler = DistributedSampler(train_dataset, shuffle=True) if use_dist else None
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=train_sampler,
        shuffle=(train_sampler is None), collate_fn=adaptive_collate,
        pin_memory=True, num_workers=4, prefetch_factor=4,
        persistent_workers=True, drop_last=True,
    )
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if use_dist else None
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, sampler=val_sampler,
        # drop_last: with DDP splitting val_dataset across ranks, the per-rank
        # remainder is usually not a multiple of batch_size, so without this the
        # last batch is smaller than batch_size. clip_contrastive_loss's baseline
        # is ln(batch_size), so a smaller batch has a systematically LOWER loss
        # for reasons that have nothing to do with the model -- averaged in
        # per-batch (not per-sample) below, that silently pulled the reported
        # val loss down regardless of whether the model actually learned anything.
        # persistent_workers: SAVE_FREQ=50 means this loader gets iterated (and,
        # without this, its worker processes torn down and respawned from
        # scratch) hundreds of times per epoch -- e.g. train-slurm-4789550 hit
        # ~950+ consecutive periodic val checks returning nothing finite, then a
        # single clean, correctly-improving value, then broken again, repeatedly
        # -- a flip-flopping pattern much more consistent with a race in that
        # per-check worker spawn/teardown churn than a deterministic data or
        # weight problem (train loss/grad_norm stayed clean throughout both
        # times this was checked). Keeping the same worker pool alive across
        # checks (like train_loader already does) removes that churn entirely.
        shuffle=False, collate_fn=adaptive_collate, pin_memory=True, num_workers=2,
        drop_last=True, persistent_workers=True,
    )

    estimated_total_steps = HYPERPARAMS["CLIP_EPOCHS"] * len(train_loader)
    scheduler = create_lr_warmup_cosine_scheduler(
        optimizer, HYPERPARAMS["WARMUP_STEPS"], estimated_total_steps, HYPERPARAMS["MIN_LR_RATIO"]
    )

    if start_batch >= len(train_loader):
        # The checkpoint's batch index doesn't fit this run's step count (e.g. it
        # came from a run with a different LAION_TOTAL_SAMPLES/batch size). Left
        # unguarded, `batch_idx < batch_start` skips every batch in the loop below,
        # silently "completing" the epoch with zero actual training and a bogus
        # 0.0000 average loss. Restart the epoch instead.
        if is_main_process():
            print(f"[Resume] start_batch {start_batch} >= {len(train_loader)} steps/epoch "
                  f"-- checkpoint doesn't match this run's dataset size. Restarting "
                  f"epoch {start_epoch} from batch 0 instead of skipping it.")
        start_batch = 0

    if start_epoch > 0 or start_batch > 0:
        skip_steps = start_epoch * len(train_loader) + start_batch
        for _ in range(skip_steps):
            scheduler.step()
        if is_main_process():
            print(f"[Resume] Resuming from epoch {start_epoch}, batch {start_batch}")

    if dist.is_initialized():
        dist.barrier()
        if is_main_process():
            print("[Sync] All ranks ready. Starting CLIP training loop.")

    # See the matching comment in train_prior -- train-slurm-4789550 hit the same
    # intermittent non-finite val loss pattern here (mostly broken, with rare
    # single clean checks showing real, improving loss), while train loss/
    # grad_norm/logit_scale stayed clean throughout. persistent_workers=True and
    # routing the val forward through .module (both applied above/below) are the
    # leading fix; this prints which tensor is non-finite if it still happens.
    _nan_diagnosed = False

    for epoch in range(start_epoch, HYPERPARAMS["CLIP_EPOCHS"]):
        clip_model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        total_loss = 0.0
        batch_start = start_batch if epoch == start_epoch else 0

        for batch_idx, batch in enumerate(train_loader):
            if batch_idx < batch_start:
                continue
            if batch is None: continue

            images, texts = batch
            images = images.to(local_device)
            texts = texts.to(local_device)
            optimizer.zero_grad()

            text_features, image_features, logit_scale = clip_model(texts, images)

            logits_per_image = logit_scale * image_features @ text_features.t()
            logits_per_text = logit_scale * text_features @ image_features.t()
            loss = clip_contrastive_loss(logits_per_image, logits_per_text)

            if not torch.isfinite(loss):
                # Same defensive skip as train_prior -- see comment there. CLIP
                # hasn't shown NaN in practice, but a bad batch here would
                # equally poison Adam's moments for every CLIP parameter.
                if is_main_process():
                    print(f"[CLIP] WARNING: non-finite loss ({loss.item()}) at "
                          f"epoch {epoch+1} batch {batch_idx} -- skipping update.")
                scheduler.step()
                continue

            loss.backward()
            log_this_batch = batch_idx % 100 == 0 and is_main_process()
            # Per-tower norms have to be read before the clip below rescales the
            # gradients in place. Only computed on logging steps.
            tower_grad_norms = None
            if log_this_batch:
                cm = clip_model.module
                tower_grad_norms = {
                    "clip_grad_norm_text": _grad_norm(cm.text_encoder.parameters()),
                    "clip_grad_norm_image": _grad_norm(cm.image_encoder.parameters()),
                    "clip_grad_norm_head": _grad_norm(list(cm.final_ln.parameters()) + list(cm.projection.parameters())),
                }
            # Applied every step (not just when logging) -- see HYPERPARAMS
            # comment. clip_grad_norm_ always returns the pre-clip norm, so this
            # doubles as the same diagnostic the old max_norm=1e10 call gave.
            grad_norm = torch.nn.utils.clip_grad_norm_(clip_model.parameters(), max_norm=HYPERPARAMS["GRAD_CLIP_NORM"])
            optimizer.step()
            # Clamp the learned temperature to ln(100), as in the CLIP paper. Left
            # unclamped, logit_scale can run away early in training (when embeddings
            # start out close to random) and let the model shrink the loss by
            # cranking up the scale instead of actually improving alignment.
            with torch.no_grad():
                clip_model.module.logit_scale.clamp_(0, math.log(100))
            scheduler.step()
            total_loss += loss.item()

            if log_this_batch:
                current_lr = scheduler.get_last_lr()[0]
                print(f"CLIP Epoch {epoch+1}/{HYPERPARAMS['CLIP_EPOCHS']} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")
                # Collapse diagnostic: if image/text embeddings collapse toward a
                # single point, every row of the similarity matrix goes uniform
                # regardless of logit_scale, and clip_sim_margin -> 0 (loss pins at
                # ln(batch_size)) -- this is what actually happened in the run that
                # motivated this instrumentation. Unscale logits_per_image (still
                # in scope) back to raw cosine similarities to get it basically for
                # free -- no extra matmul.
                with torch.no_grad():
                    sim_matrix = logits_per_image.detach() / logit_scale
                    n = sim_matrix.size(0)
                    diag_mean = sim_matrix.diagonal().mean()
                    offdiag_mean = (sim_matrix.sum() - sim_matrix.diagonal().sum()) / max(1, n * (n - 1))
                    sim_margin = diag_mean - offdiag_mean
                    sim_std = sim_matrix.std()
                run.log({
                    "clip_batch_loss": loss.item(),
                    "clip_epoch": epoch + 1,
                    "clip_batch_idx": batch_idx,
                    "clip_lr": current_lr,
                    "clip_logit_scale": logit_scale.item(),
                    "clip_grad_norm": grad_norm.item(),
                    **{k: v.item() for k, v in tower_grad_norms.items()},
                    "clip_sim_diag_mean": diag_mean.item(),
                    "clip_sim_offdiag_mean": offdiag_mean.item(),
                    "clip_sim_margin": sim_margin.item(),
                    "clip_sim_std": sim_std.item(),
                })

            if batch_idx > 0 and batch_idx % HYPERPARAMS["SAVE_FREQ"] == 0 and is_main_process():
                clip_model.eval()
                val_loss = 0.0
                iters = 0
                with torch.no_grad():
                    for v_batch in val_loader:
                        if v_batch is None: continue
                        v_images, v_texts = v_batch

                        v_images = v_images.to(local_device)
                        v_texts = v_texts.to(local_device)

                        # Forward pass. Goes through .module (the plain, un-wrapped
                        # model) rather than the DDP wrapper: DDP's forward() does
                        # bookkeeping meant for an upcoming backward() (bucket/hook
                        # setup), none of which applies here (no_grad, and only rank
                        # 0 ever calls this -- the other ranks never see these
                        # extra forward calls at all). That asymmetry is a
                        # plausible contributor to the intermittent non-finite val
                        # loss seen in both train_clip and train_prior; going
                        # through .module removes DDP from this path entirely
                        # regardless of whether that theory is the full story.
                        text_features, image_features, v_scale = clip_model.module(v_texts, v_images)

                        # Contrastive loss
                        v_logits_per_image = v_scale * image_features @ text_features.t()
                        v_logits_per_text = v_scale * text_features @ image_features.t()
                        loss = clip_contrastive_loss(v_logits_per_image, v_logits_per_text)

                        if not torch.isfinite(loss):
                            if not _nan_diagnosed:
                                _nan_diagnosed = True
                                print(f"[CLIP] DIAGNOSTIC: non-finite val loss at epoch "
                                      f"{epoch+1} batch {batch_idx}. text_features finite="
                                      f"{torch.isfinite(text_features).all().item()}, "
                                      f"image_features finite={torch.isfinite(image_features).all().item()}, "
                                      f"v_scale finite={torch.isfinite(v_scale).all().item()}, "
                                      f"v_scale={v_scale.item()}.")
                            continue

                        val_loss += loss.item()
                        iters += 1

                avg_val = val_loss / iters if iters > 0 else 999.9
                run.log({"clip_val_loss": avg_val, "clip_epoch": epoch + 1, "clip_batch_idx": batch_idx})
                clip_model.module.store_weights(
                    HYPERPARAMS['CHECKPOINT_DIR'],
                    f"clip_text_epoch_{epoch+1}_batch_{batch_idx}_{avg_val:.4f}",
                    f"clip_image_epoch_{epoch+1}_batch_{batch_idx}_{avg_val:.4f}",
                    f"clip_wrapper_epoch_{epoch+1}_batch_{batch_idx}_{avg_val:.4f}"
                )
                for _prefix in ("clip_text", "clip_image", "clip_wrapper"):
                    prune_checkpoints(HYPERPARAMS['CHECKPOINT_DIR'], _prefix, os.path.join(
                        HYPERPARAMS['CHECKPOINT_DIR'],
                        f"{_prefix}_epoch_{epoch+1}_batch_{batch_idx}_{avg_val:.4f}"))
                _save_clip_optimizer(optimizer, HYPERPARAMS['CHECKPOINT_DIR'],
                                     f"clip_text_epoch_{epoch+1}_batch_{batch_idx}_{avg_val:.4f}")
                print(f"Saved CLIP partial epoch {epoch+1} batch {batch_idx} (Val Loss: {avg_val:.4f})")
                clip_model.train()

        if is_main_process():
            avg_epoch_loss = total_loss / max(1, len(train_loader) - batch_start)
            print(f"CLIP Epoch {epoch+1} complete. Avg Loss: {avg_epoch_loss:.4f}, "
                  f"LR: {scheduler.get_last_lr()[0]:.2e}")
            clip_model.eval()
            val_loss = 0.0
            iters = 0
            with torch.no_grad():
                for v_batch in val_loader:
                    if v_batch is None: continue
                    v_images, v_texts = v_batch

                    v_images = v_images.to(local_device)
                    v_texts = v_texts.to(local_device)

                    # Forward pass
                    # See the matching comment in the mid-epoch val block above.
                    text_features, image_features, v_scale = clip_model.module(v_texts, v_images)

                    # Contrastive loss
                    v_logits_per_image = v_scale * image_features @ text_features.t()
                    v_logits_per_text = v_scale * text_features @ image_features.t()
                    loss = clip_contrastive_loss(v_logits_per_image, v_logits_per_text)

                    if not torch.isfinite(loss):
                        if not _nan_diagnosed:
                            _nan_diagnosed = True
                            print(f"[CLIP] DIAGNOSTIC: non-finite val loss at epoch "
                                  f"{epoch+1} batch complete. text_features finite="
                                  f"{torch.isfinite(text_features).all().item()}, "
                                  f"image_features finite={torch.isfinite(image_features).all().item()}, "
                                  f"v_scale finite={torch.isfinite(v_scale).all().item()}, "
                                  f"v_scale={v_scale.item()}.")
                        continue

                    # Backprop
                    val_loss += loss.item()
                    iters += 1

            avg_val = val_loss / iters if iters > 0 else 999.9
            clip_model.module.store_weights(
                HYPERPARAMS["CHECKPOINT_DIR"],
                f"clip_text_epoch_{epoch+1}_complete_{avg_val:.4f}",
                f"clip_image_epoch_{epoch+1}_complete_{avg_val:.4f}",
                f"clip_wrapper_epoch_{epoch+1}_complete_{avg_val:.4f}")
            for _prefix in ("clip_text", "clip_image", "clip_wrapper"):
                prune_checkpoints(HYPERPARAMS["CHECKPOINT_DIR"], _prefix, os.path.join(
                    HYPERPARAMS["CHECKPOINT_DIR"],
                    f"{_prefix}_epoch_{epoch+1}_complete_{avg_val:.4f}"))
            _save_clip_optimizer(optimizer, HYPERPARAMS["CHECKPOINT_DIR"],
                                 f"clip_text_epoch_{epoch+1}_complete_{avg_val:.4f}")
            print(f"Saved CLIP epoch {epoch+1}(Val Loss: {avg_val:.4f})")
    if is_main_process():
        print("CLIP training completed.")

def _prior_inputs(text_encoder, prior_teacher, images, texts):
    """(conditioning, target_grid) for one batch, both fp32. Call under no_grad.
    PRIOR_COND=text uses the caption's text-encoder output (the real pipeline); PRIOR_COND=image
    uses the teacher's pooled image vector as a one-token conditioning (diagnostic oracle)."""
    target_grid, global_vec = prior_teacher(images)
    if HYPERPARAMS["PRIOR_COND"] == "image":
        cond = global_vec.float().unsqueeze(1)
    else:
        cond = text_encoder(texts).float()
    return cond, target_grid.float()

def _prior_val_diagnostics(prior_module, v_text_emb, v_prior_grid, v_target_grid):
    """Reference measurements for one validation batch, both under no_grad.

    shuffled: Prior's loss when each sample is given another sample's text (batch rolled by
      one). If shuffled ~= the real loss, Prior is ignoring the text. In trial 4831674 it was
      0.874 against a real loss of 0.465, worse even than predicting the global mean (0.743):
      Prior leans heavily on the text.
    retrieval_at1: mean-pool each predicted and target grid over patches, then check whether
      sample i's prediction is closest to its own target among the batch. Chance is 1/batch.
      Unlike the loss, this does not depend on how hard the teacher's features are to predict,
      so it is comparable across teachers.
    oracle_global: loss when every patch is predicted as that same image's own mean patch vector.
      This is the best any predictor could do if it conveyed only image-level information and
      nothing about where things are, so it separates "text cannot say" from "Prior is weak":
      a real loss close to it means the remaining error is spatial detail a caption does not carry.
    pooled: 1 - cosine between the mean-pooled prediction and mean-pooled target. Together with
      oracle_global it splits the error: pooled is the image-level part (is the overall content
      right?), while the rest of the loss is within-image spatial structure.
    Returns (shuffled_loss, retrieval_at1, oracle_global_loss, pooled_loss) as floats."""
    b = v_target_grid.size(0)
    if b < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")
    shuffled = PriorLoss(prior_module(v_text_emb.roll(1, dims=0)), v_target_grid).item()
    pred = torch.nn.functional.normalize(v_prior_grid.mean(dim=1), dim=-1)
    tgt = torch.nn.functional.normalize(v_target_grid.mean(dim=1), dim=-1)
    hits = (pred @ tgt.t()).argmax(dim=1) == torch.arange(b, device=pred.device)
    own_mean = v_target_grid.mean(dim=1, keepdim=True).expand_as(v_target_grid)
    oracle = PriorLoss(own_mean, v_target_grid).item()
    pooled = 1.0 - (pred * tgt).sum(dim=-1).mean().item()
    return shuffled, hits.float().mean().item(), oracle, pooled

# ======== Prior Training ========
def train_prior(train_dataset, val_dataset, start_weights, run: wandb, start_epoch = 0, start_batch = 0):
    if HYPERPARAMS["PRIOR_COND"] not in ("text", "image"):
        raise ValueError(f"PRIOR_COND must be 'text' or 'image', got {HYPERPARAMS['PRIOR_COND']!r}")
    if is_main_process():
        print("\n=== Training Prior ===")
        if HYPERPARAMS["PRIOR_COND"] == "image":
            print("*** PRIOR_COND=image: DIAGNOSTIC RUN, conditioned on the teacher's pooled image vector, not the caption. "
                  "Do not use these weights as the real Prior. ***")
    local_device = torch.device(f'cuda:{int(os.environ["LOCAL_RANK"])}') if "LOCAL_RANK" in os.environ else device

    text_encoder = create_text_encoder(num_layers=HYPERPARAMS["CLIP_TEXT_LAYERS"]).to(local_device)
    prior_teacher = create_image_encoder(num_layers=HYPERPARAMS["CLIP_IMAGE_LAYERS"]).to(local_device)
    
    best_clip_text_ckpt, _, _ = get_best_weights_checkpoint(HYPERPARAMS['TEACHER_DIR'], "clip_text")
    best_clip_image_ckpt, _, _ = get_best_weights_checkpoint(HYPERPARAMS['TEACHER_DIR'], "clip_image")
    if not best_clip_text_ckpt or not best_clip_image_ckpt: raise FileNotFoundError("Latest CLIP text or image checkpoints not found. Train CLIP first.")
    if is_main_process():
        print(f"Text encoder weights: {best_clip_text_ckpt}")
        print(f"Image encoder weights: {best_clip_image_ckpt}")
    text_encoder.load_weights(best_clip_text_ckpt)
    prior_teacher.load_weights(best_clip_image_ckpt)
    
    # Kept in fp32 (was .half()): these are frozen/no-grad, so the only cost of
    # fp32 is a few hundred MB more weight memory, not activation memory for a
    # backward pass. text_encoder is now CLIP_TEXT_LAYERS=19 layers (was 11) --
    # a plain .half() cast (no autocast, no loss scaling) run through a deeper
    # stack is exactly the kind of thing that overflows/underflows fp16's much
    # narrower range, which is the leading explanation for Prior's val loss
    # going to nan partway through a real training run (train loss stayed
    # finite the whole time -- consistent with a fixed val batch eventually
    # tripping a numerical edge case in these frozen components, not a
    # collapse in Prior's own trainable weights).
    for param in text_encoder.parameters(): param.requires_grad_(False)
    text_encoder.eval()
    for param in prior_teacher.parameters(): param.requires_grad_(False)
    prior_teacher.eval()

    prior_model = create_prior(num_layers=HYPERPARAMS["PRIOR_LAYERS"], dropout=HYPERPARAMS["PRIOR_DROPOUT"]).to(local_device)

    optim_resume_path = None
    if start_epoch > 0 or start_batch > 0:
        # See the matching guard/comment in train_clip: start_epoch==0 with
        # start_batch>0 is still a real mid-epoch-0 checkpoint that must be loaded,
        # and a corrupt/truncated file (interrupted save) must not crash the run.
        if start_weights and os.path.exists(start_weights):
            try:
                prior_model.load_weights(start_weights)
                optim_resume_path = _optimizer_state_path(start_weights, "prior", "prior_optim")
                print(f"Resuming Prior training from epoch {start_epoch} batch {start_batch}")
            except Exception as e:
                print(f"Warning: failed to load Prior checkpoint ({type(e).__name__}: {e}). "
                      f"Starting Prior from scratch.")
                start_epoch = 0
                start_batch = 0
        else:
            print(f"Warning: Checkpoint for epoch {start_epoch} batch {start_batch} not found. Starting Prior from scratch.")
            start_epoch = 0
            start_batch = 0
    
    prior = DDP(prior_model, device_ids=[int(os.environ["LOCAL_RANK"])])
    # Built after DDP-wrapping (matches train_SAM_decoder/train_student in this
    # file) -- see the matching comment in train_clip.
    # AdamW, for the same reason as train_clip: decay must not be scaled by the
    # per-step gradient clip.
    optimizer = torch.optim.AdamW(prior.parameters(), lr=HYPERPARAMS["PRIOR_LR"], weight_decay=HYPERPARAMS["PRIOR_WEIGHT_DECAY"])
    if optim_resume_path and os.path.exists(optim_resume_path):
        try:
            optimizer.load_state_dict(torch.load(optim_resume_path, map_location=local_device))
            if is_main_process():
                print(f"Restored Prior AdamW state from {optim_resume_path}")
        except Exception as e:
            if is_main_process():
                print(f"Warning: could not restore Prior AdamW state ({type(e).__name__}: {e}); "
                      f"moments restart from zero.")
    elif optim_resume_path and is_main_process():
        print(f"Warning: no Prior AdamW state at {optim_resume_path}; moments restart from zero.")

    use_dist = dist.is_initialized()
    batch_size = HYPERPARAMS["PRIOR_BATCH_SIZE"]
    train_sampler = DistributedSampler(train_dataset, shuffle=True) if use_dist else None
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=train_sampler,
        shuffle=(train_sampler is None), collate_fn=adaptive_collate,
        pin_memory=True, num_workers=4, prefetch_factor=4,
        persistent_workers=True, drop_last=True,
    )
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if use_dist else None
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, sampler=val_sampler,
        # See the matching comment in train_clip's val_loader -- an uneven last
        # batch has a different loss scale here too (PriorLoss doesn't depend on
        # batch_size the way clip_contrastive_loss's ln(N) baseline does, but
        # dropping it keeps both loaders' averaging semantics consistent).
        # persistent_workers: see the matching comment in train_clip's val_loader
        # -- the identical intermittent non-finite pattern showed up here too
        # (train-slurm-4789529), so this isn't phase-specific.
        shuffle=False, collate_fn=adaptive_collate, pin_memory=True, num_workers=2,
        drop_last=True, persistent_workers=True,
    )

    estimated_total_steps = HYPERPARAMS["PRIOR_EPOCHS"] * len(train_loader)
    scheduler = create_lr_warmup_cosine_scheduler(
        optimizer, HYPERPARAMS["WARMUP_STEPS"], estimated_total_steps, HYPERPARAMS["MIN_LR_RATIO"]
    )

    if start_batch >= len(train_loader):
        # See the matching guard in train_clip: an out-of-range start_batch means
        # this checkpoint doesn't match the current run's dataset size, and would
        # otherwise skip every batch in the epoch silently.
        if is_main_process():
            print(f"[Resume] start_batch {start_batch} >= {len(train_loader)} steps/epoch "
                  f"-- checkpoint doesn't match this run's dataset size. Restarting "
                  f"epoch {start_epoch} from batch 0 instead of skipping it.")
        start_batch = 0

    if start_epoch > 0 or start_batch > 0:
        skip_steps = start_epoch * len(train_loader) + start_batch
        for _ in range(skip_steps):
            scheduler.step()
        if is_main_process():
            print(f"[Resume] Resuming from epoch {start_epoch}, batch {start_batch}")

    if dist.is_initialized():
        dist.barrier()
        if is_main_process():
            print("[Sync] All ranks ready. Starting Prior training loop.")

    # A real run (train-slurm-4789529) hit permanently non-finite val loss from
    # partway through epoch 1 onward, on every subsequent check, while train
    # loss/grad_norm stayed clean the whole time -- ruling out both an unstable
    # LR (grad_norm was small and monotonically shrinking, no spike) and a
    # globally-corrupted prior (would break train's identical forward pass too).
    # Root cause isn't pinned down yet; this fires once to say exactly which of
    # the three tensors feeding PriorLoss is the actual source next time it
    # happens, instead of guessing again from the outside.
    _nan_diagnosed = False

    for epoch in range(start_epoch, HYPERPARAMS["PRIOR_EPOCHS"]):
        prior.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        total_loss = 0.0
        batch_start = start_batch if epoch == start_epoch else 0

        for batch_idx, batch in enumerate(train_loader):
            if batch_idx < batch_start:
                continue
            if batch is None: continue

            images, texts = batch
            images = images.to(local_device)
            texts = texts.to(local_device)
            optimizer.zero_grad()

            with torch.no_grad():
                text_emb, target_grid = _prior_inputs(text_encoder, prior_teacher, images, texts)

            prior_grid = prior(text_emb)
            loss = PriorLoss(prior_grid, target_grid)

            if not torch.isfinite(loss):
                # Defensive: a NaN/Inf loss reaching backward() would permanently
                # poison Adam's per-parameter moments for every parameter it
                # touches (nan-in, nan-out forever after). Skip this batch's
                # update entirely instead -- still step the scheduler so it
                # stays in sync with batch_idx for resume math, just don't let
                # a bad batch corrupt the model or the reported average loss.
                if is_main_process():
                    print(f"[Prior] WARNING: non-finite loss ({loss.item()}) at "
                          f"epoch {epoch+1} batch {batch_idx} -- skipping update.")
                scheduler.step()
                continue

            loss.backward()
            # Applied every step -- see the matching comment in train_clip and
            # the HYPERPARAMS["GRAD_CLIP_NORM"] comment. Prior only recently
            # became a real 12-layer transformer decoder (was silently 2 layers
            # due to the create_prior() bug fixed earlier) -- deeper and more
            # exposed to the same unclipped-gradient risk than before, not less.
            grad_norm = torch.nn.utils.clip_grad_norm_(prior.parameters(), max_norm=HYPERPARAMS["GRAD_CLIP_NORM"])
            log_this_batch = batch_idx % 100 == 0 and is_main_process()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

            if log_this_batch:
                current_lr = scheduler.get_last_lr()[0]
                print(f"Prior Epoch {epoch+1}/{HYPERPARAMS['PRIOR_EPOCHS']} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")
                run.log({
                    "prior_batch_loss": loss.item(),
                    "prior_epoch": epoch + 1,
                    "prior_batch_idx": batch_idx,
                    "prior_lr": current_lr,
                    "prior_grad_norm": grad_norm.item(),
                })

            if batch_idx > 0 and batch_idx % HYPERPARAMS["SAVE_FREQ"] == 0 and is_main_process():
                prior.eval()
                val_loss = 0.0
                base_loss = 0.0
                retr_acc = 0.0
                orac_loss = 0.0
                pool_loss = 0.0
                shuf_loss = 0.0
                iters = 0
                with torch.no_grad():
                    for v_batch in val_loader:
                        if v_batch is None: continue

                        v_images, v_texts = v_batch

                        v_texts = v_texts.to(local_device)
                        v_images = v_images.to(local_device)

                        v_text_emb, v_target_grid = _prior_inputs(text_encoder, prior_teacher, v_images, v_texts)
                        # See the matching comment in train_clip's val block --
                        # .module bypasses DDP's forward-time bookkeeping, which
                        # nothing here needs (no_grad, rank-0-only call).
                        v_prior_grid = prior.module(v_text_emb)

                        v_loss = PriorLoss(v_prior_grid, v_target_grid)
                        if not torch.isfinite(v_loss):
                            # A single non-finite batch would otherwise poison
                            # the whole epoch's reported avg_val forever (NaN
                            # propagates through any further +=), masking real
                            # signal from every other batch. Exclude it instead.
                            if not _nan_diagnosed:
                                _nan_diagnosed = True
                                print(f"[Prior] DIAGNOSTIC: non-finite val loss at epoch "
                                      f"{epoch+1} batch {batch_idx}. text_emb finite="
                                      f"{torch.isfinite(v_text_emb).all().item()}, "
                                      f"target_grid finite={torch.isfinite(v_target_grid).all().item()}, "
                                      f"prior_grid finite={torch.isfinite(v_prior_grid).all().item()}.")
                            continue

                        val_loss += v_loss.item()
                        base_grid = v_target_grid.mean(dim=(0, 1), keepdim=True).expand_as(v_target_grid)
                        base_loss += PriorLoss(base_grid, v_target_grid).item()
                        _sh, _ra, _or, _pl = _prior_val_diagnostics(prior.module, v_text_emb, v_prior_grid, v_target_grid)
                        shuf_loss += _sh
                        retr_acc += _ra
                        orac_loss += _or
                        pool_loss += _pl

                        iters += 1

                avg_val = val_loss / iters if iters > 0 else 999.9
                avg_base = base_loss / iters if iters > 0 else 999.9
                avg_retr = retr_acc / iters if iters > 0 else 0.0
                avg_orac = orac_loss / iters if iters > 0 else 999.9
                avg_pool = pool_loss / iters if iters > 0 else 999.9
                avg_shuf = shuf_loss / iters if iters > 0 else 999.9
                run.log({"prior_val_loss": avg_val, "prior_val_baseline_loss": avg_base,
                         "prior_val_retrieval_at1": avg_retr, "prior_val_oracle_global_loss": avg_orac, "prior_val_pooled_loss": avg_pool,
                         "prior_val_shuffled_text_loss": avg_shuf,
                         "prior_epoch": epoch + 1, "prior_batch_idx": batch_idx})
                prior_filename = f"prior_epoch_{epoch+1}_batch_{batch_idx}_{avg_val:.4f}"
                prior.module.store_weights(HYPERPARAMS["PRIOR_CHECKPOINT_DIR"], prior_filename)
                prune_checkpoints(HYPERPARAMS["PRIOR_CHECKPOINT_DIR"], "prior", os.path.join(
                    HYPERPARAMS["PRIOR_CHECKPOINT_DIR"], prior_filename))
                _save_optimizer_state(optimizer, HYPERPARAMS["PRIOR_CHECKPOINT_DIR"], prior_filename, "prior", "prior_optim")
                print(f"Saved Prior partial epoch {epoch+1} batch {batch_idx} (Val Loss: {avg_val:.4f}, "
                      f"global-mean baseline: {avg_base:.4f}, shuffled-text loss: {avg_shuf:.4f}, "
                      f"retrieval@1: {avg_retr:.3f}, oracle-global: {avg_orac:.4f}, pooled: {avg_pool:.4f})")
                prior.train()

        if is_main_process():
            avg_epoch_loss = total_loss / max(1, len(train_loader) - batch_start)
            print(f"Prior Epoch {epoch+1} complete. Avg Loss: {avg_epoch_loss:.4f}, "
                  f"LR: {scheduler.get_last_lr()[0]:.2e}")
            if (epoch + 1) % HYPERPARAMS["PRIOR_EVAL_EVERY"] != 0 and epoch + 1 != HYPERPARAMS["PRIOR_EPOCHS"]:
                continue
            prior.eval()
            val_loss = 0.0
            base_loss = 0.0
            retr_acc = 0.0
            orac_loss = 0.0
            pool_loss = 0.0
            shuf_loss = 0.0
            iters = 0
            with torch.no_grad():
                for v_batch in val_loader:
                    if v_batch is None: continue

                    v_images, v_texts = v_batch

                    v_texts = v_texts.to(local_device)
                    v_images = v_images.to(local_device)

                    v_text_emb, v_target_grid = _prior_inputs(text_encoder, prior_teacher, v_images, v_texts)
                    v_prior_grid = prior.module(v_text_emb)

                    v_loss = PriorLoss(v_prior_grid, v_target_grid)
                    if not torch.isfinite(v_loss):
                        if not _nan_diagnosed:
                            _nan_diagnosed = True
                            print(f"[Prior] DIAGNOSTIC: non-finite val loss at epoch "
                                  f"{epoch+1} batch complete. text_emb finite="
                                  f"{torch.isfinite(v_text_emb).all().item()}, "
                                  f"target_grid finite={torch.isfinite(v_target_grid).all().item()}, "
                                  f"prior_grid finite={torch.isfinite(v_prior_grid).all().item()}.")
                        continue

                    val_loss += v_loss.item()
                    base_grid = v_target_grid.mean(dim=(0, 1), keepdim=True).expand_as(v_target_grid)
                    base_loss += PriorLoss(base_grid, v_target_grid).item()
                    _sh, _ra, _or, _pl = _prior_val_diagnostics(prior.module, v_text_emb, v_prior_grid, v_target_grid)
                    shuf_loss += _sh
                    retr_acc += _ra
                    orac_loss += _or
                    pool_loss += _pl

                    iters += 1

            avg_val = val_loss / iters if iters > 0 else 999.9
            avg_base = base_loss / iters if iters > 0 else 999.9
            avg_retr = retr_acc / iters if iters > 0 else 0.0
            avg_orac = orac_loss / iters if iters > 0 else 999.9
            avg_pool = pool_loss / iters if iters > 0 else 999.9
            avg_shuf = shuf_loss / iters if iters > 0 else 999.9
            run.log({"prior_val_loss": avg_val, "prior_val_baseline_loss": avg_base,
                     "prior_val_retrieval_at1": avg_retr, "prior_val_oracle_global_loss": avg_orac, "prior_val_pooled_loss": avg_pool,
                     "prior_val_shuffled_text_loss": avg_shuf,
                     "prior_epoch": epoch + 1, "prior_batch_idx": len(train_loader)})
            prior_filename = f"prior_epoch_{epoch+1}_complete_{avg_val:.4f}"
            prior.module.store_weights(HYPERPARAMS["PRIOR_CHECKPOINT_DIR"], prior_filename)
            prune_checkpoints(HYPERPARAMS["PRIOR_CHECKPOINT_DIR"], "prior", os.path.join(
                HYPERPARAMS["PRIOR_CHECKPOINT_DIR"], prior_filename))
            _save_optimizer_state(optimizer, HYPERPARAMS["PRIOR_CHECKPOINT_DIR"], prior_filename, "prior", "prior_optim")
            print(f"Saved Prior epoch {epoch+1} (Val Loss: {avg_val:.4f}, global-mean baseline: {avg_base:.4f}, "
                  f"shuffled-text loss: {avg_shuf:.4f}, retrieval@1: {avg_retr:.3f}, oracle-global: {avg_orac:.4f}, pooled: {avg_pool:.4f})")
    if is_main_process():
        print("Prior training completed.\n")

# ======== SAM Teacher Training ========
# ======== Shared pieces of the SAM decoder and student phases ========
class ResumableDistributedSampler(DistributedSampler):
    """DistributedSampler whose next pass can start part-way through: set .skip to the number of samples of THIS rank to leave out.
    A job cut off at batch N then resumes at batch N+1 without reading and decoding the N batches it already trained on (with millions of
    samples, replaying them through the DataLoader would cost hours)."""
    skip = 0

    def __iter__(self):
        indices = list(super().__iter__())
        skip, self.skip = min(self.skip, len(indices)), 0          # applies to one pass only
        return iter(indices[skip:])

    def __len__(self):
        return self.num_samples - min(self.skip, self.num_samples)


@contextlib.contextmanager
def _grad_sync(sync, *ddp_modules):
    """All-reduces gradients only when `sync`. A sample is T frames, each with its own forward/backward (the memory is carried between
    frames), so gradients are accumulated locally and exchanged once per optimizer step, on the last backward of the batch. Every rank then
    makes the same number of collective calls per step no matter how many frames its samples have (an image is 1, a video up to
    SEG_MAX_FRAMES); one all-reduce per frame would let an image rank and a video rank fall out of step and hang the job."""
    if sync:
        yield
        return
    with contextlib.ExitStack() as stack:
        for m in ddp_modules:
            stack.enter_context(m.no_sync())
        yield


def _steps_per_epoch(loader):
    """Optimizer steps in one full pass over this rank's share of the data (the pass is shorter when a resume skips ahead, this is not),
    cut to SEG_MAX_STEPS_PER_EPOCH when that is set."""
    n = getattr(loader.sampler, "num_samples", None)
    if n is None:
        n = len(loader.dataset)
    steps = max(1, -(-int(n) // max(1, loader.batch_size or 1)))
    cap = HYPERPARAMS["SEG_MAX_STEPS_PER_EPOCH"]
    return min(steps, cap) if cap > 0 else steps


def _seg_scheduler(optimizer, total_steps, completed_steps):
    """Warm-up then cosine over the REAL number of steps of this phase, moved forward to where a resumed run left off."""
    warmup = HYPERPARAMS["SEG_WARMUP_STEPS"] or min(HYPERPARAMS["WARMUP_STEPS"], max(1, total_steps // 20))
    scheduler = create_lr_warmup_cosine_scheduler(optimizer, warmup, total_steps, HYPERPARAMS["MIN_LR_RATIO"])
    for _ in range(completed_steps):
        scheduler.step()
    return scheduler


def _resume_optimizer(optimizer, weights_path, weights_prefix, optim_prefix, map_location):
    """Loads the Adam state saved next to a checkpoint (same epoch/batch suffix). Without it a resumed run restarts the moment estimates from
    zero in the middle of the schedule. Returns True if there was one."""
    if not weights_path:
        return False
    path = _optimizer_state_path(weights_path, weights_prefix, optim_prefix)
    if os.path.exists(path):
        optimizer.load_state_dict(torch.load(path, map_location=map_location))
        return True
    return False


def _step_or_skip(optimizer, params, state):
    """Clips the (already all-reduced) gradients and steps. A non-finite gradient skips the step instead of writing NaN into every weight; all
    ranks hold the same averaged gradient, so they all make the same choice. Gives up after SEG_MAX_BAD_STEPS in a row. Returns True if it stepped."""
    grad_norm = torch.nn.utils.clip_grad_norm_(params, HYPERPARAMS["GRAD_CLIP_NORM"])
    state["grad_norm"] = float(grad_norm)          # before clipping; the study logs it (the isfinite test below synchronises anyway)
    if torch.isfinite(grad_norm):
        optimizer.step()
        state["bad_streak"] = 0
        return True
    optimizer.zero_grad()
    state["bad_streak"] += 1
    state["skipped"] += 1
    if state["bad_streak"] >= HYPERPARAMS["SEG_MAX_BAD_STEPS"]:
        raise RuntimeError(f"{state['bad_streak']} optimizer steps in a row had a non-finite gradient; stopping instead of training on nothing. "
                           f"Look at the loss in the log above (a learning rate that is too high is the usual cause).")
    return False


class _FiniteMean:
    """Running mean that leaves out non-finite values and counts them. One validation image that makes a model produce NaN used to turn the whole validation loss into NaN, and a NaN in a
    checkpoint's file name cannot be read by get_latest_epoch_checkpoint / get_best_weights_checkpoint: after job 4919984 (decoder, 5.2 h, every save from step 42,000 on was named
    ..._nan) a relaunch would have treated the finished decoder as unstarted and trained it again, and the student phase would have picked a step-30,000 checkpoint as its teacher.
    The count is printed and logged, so a model that really is unstable is not hidden."""
    def __init__(self):
        self.total, self.n, self.bad = 0.0, 0, 0

    def add(self, x):
        if math.isfinite(x):
            self.total += x
            self.n += 1
        else:
            self.bad += 1

    def mean(self):
        return self.total / self.n if self.n else 999.9


def _all_reduce_means(means, device):
    """Adds each _FiniteMean's total, count and non-finite count over ALL ranks (one collective), so that every rank ends with the mean over the whole validation
    split. The validation loader is sharded across ranks (DistributedSampler), and evaluation used to run on rank 0 alone: in a 30-GPU run that was 40 of the 1,200
    validation images, and the 'best' checkpoint (the decoder the student phase starts from) was picked on numbers that moved between 1.14 and 1.22 from one save to
    the next (job 4919984). Now every rank evaluates its own share at the same step and this combines them. EVERY rank must call it at the same point (the evaluation
    step is a function of the batch index alone, the same on all ranks). The forward passes inside the evaluation stay collective-free (they use the bare modules).
    No-op for a single process. If the split does not divide evenly the sampler repeats a few samples to pad the shards: negligible next to the sampling noise it removes."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return means
    t = torch.tensor([[m.total, float(m.n), float(m.bad)] for m in means], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    for m, (total, n, bad) in zip(means, t.tolist()):
        m.total, m.n, m.bad = total, int(round(n)), int(round(bad))
    return means


def _val_grad_mode():
    """Gradient mode for the validation forward passes. torch.no_grad() everywhere, EXCEPT on a torch without torch.backends.mha (2.0.x, the cluster's rocketce build): there
    __main__ cannot switch nn.TransformerEncoderLayer's fused inference fast path off, and under no_grad in eval mode that fast path is what validation runs and training never does.
    The decoder's validation loss was finite for the first 8,000 steps of job 4919984 and NaN from step 42,000 on while no training step was ever skipped. With gradients enabled the
    layers use the same code as in training (nothing is backpropagated; the graph is freed after each loss.item()).
    NOTE (diagnosis job 4920555): this was NOT the cause of the final decoder's NaN. That checkpoint gave NaN for all 1,200 validation images with gradients enabled too (so without the
    fast path), at the very first stage (the image encoder), with all weights finite and every weight tiny: the weights had collapsed (see CHANGES.md 7zw). The setting is kept as a
    harmless precaution; what actually protects the checkpoint names is _FiniteMean, and the non-finite count it prints is the warning to read."""
    return torch.no_grad() if hasattr(torch.backends, "mha") else torch.enable_grad()


# ======== SAM Decoder Training ========
def train_SAM_decoder(train_dataloader, val_dataloader, start_weights, run: wandb, start_epoch = 0, start_batch = 0):
    if is_main_process():
        print("\n=== Training SAM Decoder (Teacher Component) ===")
    local_device = _local_device()

    text_encoder = create_text_encoder(num_layers=HYPERPARAMS["CLIP_TEXT_LAYERS"]).to(local_device)
    prior = create_prior(num_layers=HYPERPARAMS["PRIOR_LAYERS"], dropout=HYPERPARAMS["PRIOR_DROPOUT"]).to(local_device)
    sam_decoder = create_SAM().to(local_device)

    best_clip_text_ckpt, _, _ = get_best_weights_checkpoint(HYPERPARAMS['TEACHER_DIR'], "clip_text")
    if not best_clip_text_ckpt: raise FileNotFoundError("CLIP text checkpoint not found for SAM Decoder training.")
    if is_main_process():
        print(f"Text encoder weights: {best_clip_text_ckpt}")
    text_encoder.load_weights(best_clip_text_ckpt)

    best_prior_ckpt, _, _ = get_best_weights_checkpoint(HYPERPARAMS['TEACHER_DIR'], "prior")
    if not best_prior_ckpt: raise FileNotFoundError("Prior checkpoint not found for SAM Decoder training.")
    if is_main_process():
        print(f"Prior model weights: {best_prior_ckpt}")
    prior.load_weights(best_prior_ckpt)

    # start_epoch is 0 for a run cut off during the FIRST epoch (the checkpoint name says epoch 1, batch N), so the weights must be loaded
    # whenever there is something to resume from, not only when start_epoch > 0 -- otherwise a resumed run silently restarts from random
    # weights while skipping the data and advancing the learning-rate schedule as if it had trained.
    resuming = bool(start_weights) and os.path.exists(start_weights) and (start_epoch > 0 or start_batch > 0)
    if resuming:
        sam_decoder.load_weights(start_weights)
        print0(f"Resuming from {start_weights} (epoch {start_epoch + 1}, after batch {start_batch})")
    else:
        start_epoch, start_batch = 0, 0

    # find_unused_parameters: VideoSAM's mask decoder defines a `mask_upsample` head that its forward never calls (masks come from the query
    # filters instead), so those weights get no gradient. DDP raises on the second step unless it is told to expect that. (It never complained
    # before because the training loop called the bare module, which bypassed DDP entirely: see the note on forward_frame.)
    sam_decoder = _wrap_ddp(sam_decoder, find_unused_parameters=True)

    class TeacherModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.text_encoder = text_encoder
            self.prior = prior
            self.sam_decoder = sam_decoder

        def forward_frame(self, frame, text_tokens, memory, t=0, distributed=True):
            with torch.no_grad():
                text_emb  = self.text_encoder(text_tokens)
                prior_emb = self.prior(text_emb).float()
            # Training must go through the DDP wrapper: calling sam_decoder.module.forward() skips the hooks that all-reduce the gradients, and
            # every GPU then trains its own unsynchronised copy. Validation runs on rank 0 alone and so must NOT use any collective.
            decoder = self.sam_decoder if distributed else self.sam_decoder.module
            mask, new_memory = decoder(frame, prior_emb, memory, t)
            return mask, new_memory

        def init_memory(self, B, device):
            return self.sam_decoder.module.init_memory(B, device)

    teacher = TeacherModel().to(local_device)

    # Kept in fp32 -- see the matching comment/reasoning in train_prior.
    for param in teacher.text_encoder.parameters(): param.requires_grad_(False)
    for param in teacher.prior.parameters(): param.requires_grad_(False)
    teacher.text_encoder.eval()
    teacher.prior.eval()

    optimizer_sam_decoder = make_optimizer(teacher.sam_decoder, HYPERPARAMS["DECODER_LR"], HYPERPARAMS["DECODER_WEIGHT_DECAY"], HYPERPARAMS["DECODER_OPT"])

    epochs = HYPERPARAMS["SAM_DECODER_EPOCHS"]
    steps_per_epoch = _steps_per_epoch(train_dataloader)
    total_steps = epochs * steps_per_epoch
    first_batch_of_resume = start_batch + 1 if start_batch > 0 else 0      # the checkpoint was written after batch start_batch was finished
    scheduler = _seg_scheduler(optimizer_sam_decoder, total_steps, start_epoch * steps_per_epoch + first_batch_of_resume)
    if resuming and _resume_optimizer(optimizer_sam_decoder, start_weights, "sam_decoder", "sam_decoder_optim", local_device):
        print0("Optimizer state restored")
    print0(f"[SAM decoder] {epochs} epoch(s) x {steps_per_epoch} steps (batch {train_dataloader.batch_size}, {dist.get_world_size() if dist.is_initialized() else 1} GPUs) "
           f"= {total_steps} steps; {type(sam_decoder.module).__name__} ({os.environ.get('SAM_VARIANT', 'legacy')}), {HYPERPARAMS['DECODER_OPT']} lr {HYPERPARAMS['DECODER_LR']:.3g} "
           f"weight decay {HYPERPARAMS['DECODER_WEIGHT_DECAY']:g}, grad clip {HYPERPARAMS['GRAD_CLIP_NORM']}")

    def evaluate():
        """Mean loss per FRAME (an image is one frame) over the WHOLE validation split: every rank evaluates its own share and the totals are combined by one all-reduce at the
        end (see _all_reduce_means), so EVERY rank must call this at the same step. The forward passes themselves use the bare modules: no collective inside them."""
        teacher.sam_decoder.eval()
        val_mean = _FiniteMean()
        with _val_grad_mode():
            for v_batch in val_dataloader:
                if v_batch is None: continue
                v_images, v_true_masks, v_texts = v_batch
                for v_img, v_mask, v_txt in zip(v_images, v_true_masks, v_texts):
                    v_mask = v_mask.to(local_device).float()
                    v_img = v_img.to(local_device)
                    v_txt = v_txt.to(local_device)
                    memory = teacher.init_memory(v_img.shape[0], local_device)
                    for t in range(v_img.shape[1]):
                        v_pred, memory = teacher.forward_frame(v_img[:, t], v_txt, memory, t, distributed=False)
                        val_mean.add(iou_loss(v_pred, v_mask[:, t]).item())
        teacher.sam_decoder.train()
        _all_reduce_means([val_mean], local_device)
        val_stats.update(bad=val_mean.bad, n=val_mean.n + val_mean.bad)
        return val_mean.mean()

    val_stats = {"bad": 0, "n": 0}
    val_note = lambda: (f"; {val_stats['n']} validation frames"                                                                                                    # noqa: E731
                        + (f", {val_stats['bad']} of them with a non-finite loss, left out" if val_stats["bad"] else ""))

    def save(name_suffix, avg_val):
        filename = f"sam_decoder_epoch_{name_suffix}_{avg_val:.4f}"
        teacher.sam_decoder.module.store_weights(HYPERPARAMS["CHECKPOINT_DIR"], filename)
        _save_optimizer_state(optimizer_sam_decoder, HYPERPARAMS["CHECKPOINT_DIR"], filename, "sam_decoder", "sam_decoder_optim")
        prune_checkpoints(HYPERPARAMS["CHECKPOINT_DIR"], "sam_decoder", os.path.join(HYPERPARAMS["CHECKPOINT_DIR"], filename))

    if dist.is_initialized():
        dist.barrier()
        if is_main_process():
            print("[Sync] All ranks ready. Starting SAM decoder training loop.")

    sampler = train_dataloader.sampler
    health = {"bad_streak": 0, "skipped": 0}
    for epoch in range(start_epoch, epochs):
        teacher.sam_decoder.train()
        total_loss = 0.0
        batch_count = 0
        first_batch = first_batch_of_resume if epoch == start_epoch else 0
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)                       # a different shuffle each epoch
        if hasattr(sampler, "skip"):
            sampler.skip = first_batch * (train_dataloader.batch_size or 1)
        t_epoch = t_report = time.time()
        batch_idx = first_batch - 1

        for batch_idx, batch in enumerate(train_dataloader, start=first_batch):
            if batch_idx >= steps_per_epoch:
                break
            if batch is None: continue

            images, true_masks, texts = batch
            current_batch_loss_sum = 0.0
            frames_in_batch = 0
            optimizer_sam_decoder.zero_grad()

            for s, (img, mask, txt) in enumerate(zip(images, true_masks, texts)):
                mask = mask.to(local_device).float()
                img = img.to(local_device)
                txt = txt.to(local_device)
                T = img.shape[1]
                memory = teacher.init_memory(img.shape[0], local_device)

                for t in range(T):
                    last = (s == len(images) - 1) and (t == T - 1)
                    with _grad_sync(last, teacher.sam_decoder):
                        pred_mask, new_memory = teacher.forward_frame(img[:, t], txt, memory, t)
                        loss = iou_loss(pred_mask, mask[:, t])
                        (loss / T).backward()          # a sample's gradient is the mean over its frames: a 16-frame clip counts as one sample, not sixteen
                    memory = new_memory.detach()
                    current_batch_loss_sum += loss.item()
                    frames_in_batch += 1

            _step_or_skip(optimizer_sam_decoder, teacher.sam_decoder.parameters(), health)
            scheduler.step()

            avg_batch_item_loss = current_batch_loss_sum / max(1, frames_in_batch)          # mean loss per frame
            total_loss += avg_batch_item_loss
            batch_count += 1

            if batch_idx % HYPERPARAMS["SEG_LOG_EVERY"] == 0 and is_main_process():
                current_lr = scheduler.get_last_lr()[0]
                now = time.time()
                rate = HYPERPARAMS["SEG_LOG_EVERY"] / max(now - t_report, 1e-6) if batch_idx > first_batch else float("nan")
                t_report = now
                print(f"SAM Decoder Epoch {epoch+1}/{epochs} | Batch {batch_idx}/{steps_per_epoch} Avg Item Loss: {avg_batch_item_loss:.4f} | "
                      f"{rate:.2f} steps/s | skipped {health['skipped']}")
                run.log({
                    "sam_decoder_batch_avg_item_loss": avg_batch_item_loss,
                    "sam_decoder_epoch": epoch + 1,
                    "sam_decoder_batch_idx": batch_idx,
                    "sam_decoder_lr": current_lr,
                    "sam_decoder_skipped_steps": health["skipped"],
                })

            if batch_idx > 0 and batch_idx % HYPERPARAMS["SAVE_FREQ"] == 0:
                avg_val = evaluate()                       # every rank, at this same step: the mean over the whole validation split
                if is_main_process():                      # saving and logging stay on rank 0
                    save(f"{epoch+1}_batch_{batch_idx}", avg_val)
                    print(f"Saved SAM Decoder partial epoch {epoch+1} batch {batch_idx} (Val Loss: {avg_val:.4f}{val_note()})")
                    run.log({"sam_decoder_val_loss": avg_val, "sam_decoder_val_nonfinite": val_stats["bad"], "sam_decoder_val_frames": val_stats["n"], "sam_decoder_batch_idx": batch_idx})

        if is_main_process():
            avg_epoch_loss = total_loss / batch_count if batch_count > 0 else 0
            print(f"SAM Decoder Epoch {epoch+1} Average Loss: {avg_epoch_loss:.4f} ({(time.time() - t_epoch) / 3600:.2f} h)")
        avg_val = evaluate()                               # every rank (see above)
        if is_main_process():
            save(f"{epoch+1}_complete", avg_val)
            print(f"Saved SAM Decoder epoch {epoch+1} (Val Loss: {avg_val:.4f}{val_note()})")
            run.log({"sam_decoder_val_loss": avg_val, "sam_decoder_val_nonfinite": val_stats["bad"], "sam_decoder_val_frames": val_stats["n"], "sam_decoder_batch_idx": batch_idx})
    if is_main_process():
        print("SAM Decoder training completed.\n")
    # Only rank 0 saves and prunes checkpoints; the other ranks leave the loop as soon as their last step is done. Without this barrier
    # they went straight into the student phase, looked for the best decoder file while rank 0 was still saving, found the one that rank 0
    # then deleted as superseded, and died with FileNotFoundError (jobs 4923350 / 4923351, STAGES=decoder,student). Everyone waits here until
    # rank 0's last save and prune are on disk, so every rank then sees the same, final files.
    if dist.is_initialized():
        dist.barrier()

def _sam3_frame_loss(sam3_student, sam3_out, sam3_target, mask, distill_only):
    """The SAM3-distilled student's loss for one frame, or None when that student is not trained. With a usable SAM 3 mask: the truth term (as for the ablation) plus the binary cross-entropy to SAM 3's
    mask (SAM 3's mask is a 0/1 probability map, NOT logits: the first version fed it through a sigmoid, CHANGES.md 7zzq). Without one: the truth term alone, i.e. the ablation's loss, so that every
    model still trains on every entry. A distillation-only entry (STUDENT_REJECTED_AS=distill_only) has no truth term. A zero-weighted loss stays in the graph on purpose (DDP needs every gradient)."""
    if sam3_student is None:
        return None
    module = sam3_student.module if hasattr(sam3_student, "module") else sam3_student
    sup = 0.0 if distill_only else 1.0
    if sam3_target is not None:
        return module.compute_sam3_loss(sam3_out, sam3_target, mask, kd_weight=HYPERPARAMS["STUDENT_SAM3_KD_WEIGHT"], sup_weight=sup)
    loss = iou_loss(sam3_out, mask) * sup
    module.last_parts = {"kd": None, "sup": loss.detach()}          # no SAM 3 term for this frame (the study's curves count only the frames that have one)
    return loss


def _student_frame_losses(student, ablation_student, sam3_student, teacher_out, student_out, ablation_out, sam3_out, mask, sam3_target, teacher_prior, prior_weight,
                          distill_only, kd_scale):
    """The losses of one frame for the four models of the student phase. A TRUSTED sample (the main pack) is trained exactly as before: the teacher on the truth, the distilled
    student on truth + the teacher's mask (+ the Prior readout), the ablation on the truth, the SAM3-distilled student on SAM 3's mask (or the truth when there is none). A
    DISTILLATION-ONLY sample (an entry whose caption the first captioner's rules or judge rejected, CHANGES.md 7zzn) has a mask that is not to be trusted: the teacher is not trained on
    it, the ablation gets nothing, the SAM3-distilled student learns from SAM 3's mask alone if there is one, and the distilled student learns from the teacher's mask alone
    (kd_scale times its usual weight) plus the Prior readout of the caption, which needs no mask. The zero-weighted losses stay in the graph on purpose: DDP expects a gradient for
    every parameter at every step. Returns a dict: teacher / ablation / sam3 (to back-propagate), student_total (to back-propagate), student_mask (the mask part, to log), prior."""
    teacher_target = teacher_out.detach()
    out = {}
    if not distill_only:
        out["teacher"] = iou_loss(teacher_out, mask)
        out["student_mask"] = student.module.compute_distill_loss(student_out, teacher_target, mask)
        out["ablation"] = iou_loss(ablation_out, mask)
        out["sam3"] = _sam3_frame_loss(sam3_student, sam3_out, sam3_target, mask, False)
    else:
        out["teacher"] = iou_loss(teacher_out, mask) * 0.0
        out["student_mask"] = student.module.compute_distill_loss(student_out, teacher_target, mask, sup_weight=0.0, kd_scale=kd_scale)
        out["ablation"] = iou_loss(ablation_out, mask) * 0.0
        out["sam3"] = _sam3_frame_loss(sam3_student, sam3_out, sam3_target, mask, True)
    out["prior"] = student.module.prior_loss(teacher_prior) if prior_weight > 0 else None
    out["student_total"] = out["student_mask"] + (prior_weight * out["prior"] if out["prior"] is not None else 0.0)
    return out


# ======== The student study: helpers (CHANGES.md 7zzzf) ========
_STUDY_VAL_METRICS = ("ranked_iou", "hard_iou")
_STUDY_VAL_VS_TEACHER = ("corr_logits", "corr_residuals", "abs_prob_diff")


def _study_val_means(names):
    """One _FiniteMean per (model, metric), always in the same order: every rank reduces this list with the validation losses, so the order must be the same everywhere."""
    keys = [(n, m) for n in names for m in _STUDY_VAL_METRICS]
    keys += [(n, m) for n in names if n != "teacher" for m in _STUDY_VAL_VS_TEACHER]
    return {k: _FiniteMean() for k in keys}


def _study_val_frame(means, outs, gt):
    """The validation metrics of ONE frame. outs: {model: logits [1,H,W]} with the teacher among them; gt: the true mask [1,H,W]. Ranked IoU (the top-k pixels by score, k = the mask's size: threshold-free),
    IoU at logit 0, and for each student its agreement with the teacher: the correlation of the logits, the correlation of the residuals p - truth (do the two share their ERRORS? the part a label-only
    student cannot explain) and the mean |p_student - p_teacher|. The same definitions as data/student_eval.py, which does the final paper evaluation on the saved weights."""
    gt = gt.detach()
    t_logit = outs["teacher"].detach()
    t_prob = torch.sigmoid(t_logit)
    for name, logits in outs.items():
        logits = logits.detach()
        for metric, fn in (("ranked_iou", student_telemetry.ranked_iou), ("hard_iou", student_telemetry.hard_iou)):
            v = fn(logits, gt)
            if v is not None:
                means[(name, metric)].add(float(v))
        if name == "teacher":
            continue
        prob = torch.sigmoid(logits)
        for metric, v in (("corr_logits", student_telemetry.pearson(logits, t_logit)),
                          ("corr_residuals", student_telemetry.pearson(prob - gt, t_prob - gt)),
                          ("abs_prob_diff", float((prob - t_prob).abs().mean()))):
            if v is not None:
                means[(name, metric)].add(float(v))


def _study_accumulate(comp, student, sam3_student):
    """Adds the loss COMPONENTS of one trusted frame (device tensors; they are read out once per step, so no extra synchronisation per frame): the distilled student's teacher term and truth term,
    the SAM3 student's truth term and, for the frames that have a SAM 3 mask, its SAM 3 term."""
    p = student.module.last_parts
    comp["kd_s"] = comp["kd_s"] + p["kd"]
    comp["sup_s"] = comp["sup_s"] + p["sup"]
    if sam3_student is not None:
        q = sam3_student.module.last_parts
        comp["sup_3"] = comp["sup_3"] + q["sup"]
        if q["kd"] is not None:
            comp["kd_3"] = comp["kd_3"] + q["kd"]
            comp["n_3"] += 1


def _study_config(study, parts, teacher, students, train_dataloader, steps_per_epoch, epochs):
    """What the paper's table of methods needs: the models, their sizes, the settings, the hardware, whether the energy counter worked. Rank 0 writes it (no collective here)."""
    def n_params(m):
        return int(sum(p.numel() for p in m.parameters()))
    keys = ("STUDENT_LR", "STUDENT_WEIGHT_DECAY", "STUDENT_OPT", "STUDENT_KD", "STUDENT_KD_WEIGHT", "STUDENT_KD_TEMP", "STUDENT_PRIOR_WEIGHT", "STUDENT_PAD_MASK", "STUDENT_BATCH_SIZE",
            "STUDENT_SAM3_KD_WEIGHT", "STUDENT_SAM3_MIN_SCORE", "STUDENT_REJECTED_AS", "TEACHER_LR", "TEACHER_OPT", "TEACHER_WEIGHT_DECAY", "GRAD_CLIP_NORM", "SEG_WARMUP_STEPS", "TEACHER_STUDENT_EPOCHS")
    cuda = torch.cuda.is_available()
    return {
        "models": [n for n, _, _, _ in parts], "arms": sorted(_student_arms()), "epochs": epochs, "steps_per_epoch": steps_per_epoch,
        "world_size": study.world, "batch_size_per_gpu": train_dataloader.batch_size,
        "params": {"teacher_decoder_trained": n_params(teacher.sam_decoder), "teacher_text_encoder_frozen": n_params(teacher.text_encoder), "teacher_prior_frozen": n_params(teacher.prior),
                   **{n: n_params(m) for n, m in students.items()}},
        "hyperparameters": {k: HYPERPARAMS.get(k) for k in keys},
        "hardware": {"gpu": torch.cuda.get_device_name(0) if cuda else "cpu", "cuda": torch.version.cuda, "torch": torch.__version__, "nodes": os.environ.get("SLURM_JOB_NUM_NODES"),
                     "node_list": os.environ.get("SLURM_JOB_NODELIST")},
        "energy": {"nvml_available": bool(getattr(study.meter, "available", False)), "source": getattr(study.meter, "energy_source", None), "error": getattr(study.meter, "error", None),
                   "distinct_gpus_measured": study.gpu_ids_unique, "scope": "GPU board power only (not CPU, memory, network or cooling); per-model figures are an attribution by share of measured GPU time"},
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }


def _study_flops(teacher, student, ablation, sam3_student, frame, txt, mem_t, mem_s, mem_a, mem_3):
    """FLOPs of ONE forward frame of each model (matrix multiplications and convolutions only, so attention's softmax and the elementwise work are not counted: a lower bound), by the torch profiler.
    Rank 0 only: it runs the BARE modules (no collective), in eval mode and without gradients, and puts the training mode back exactly as the loop sets it (teacher.sam_decoder and the students;
    the frozen text encoder and Prior are never touched), so nothing in the training changes."""
    out = {}

    def measure(name, switch, fn):
        switch.eval()
        try:
            with torch.no_grad():
                out[name] = student_telemetry.count_forward_flops(fn)
        finally:
            switch.train()

    measure("teacher_forward_incl_text_encoder_and_prior", teacher.sam_decoder, lambda: teacher.forward_frame(frame, txt, mem_t, 0, distributed=False))
    measure("student", student.module, lambda: student.module(frame, txt, mem_s, 0))
    measure("ablation", ablation.module, lambda: ablation.module(frame, txt, mem_a, 0))
    if sam3_student is not None:
        measure("sam3", sam3_student.module, lambda: sam3_student.module(frame, txt, mem_3, 0))
    return {"flops_per_frame_forward": out, "flops_note": "matmul + convolution FLOPs by torch.profiler at the first training frame; a lower bound (attention softmax and elementwise ops are not counted)"}


def _wandb_run_identity():
    """The student phase is its OWN W&B run, named differently from every other run of the project, so the trial can be found and compared by name. Only for a job whose sole stage is `student`
    (a job that also trains CLIP, the Prior or the decoder keeps W&B's default name, because the run is shared by all its phases). STUDY_NAME fixes the name AND the run id, so a continuation job
    (the 48 h limit) resumes the same W&B run: give a NEW name for a new trial, or the old run is appended to."""
    if not HYPERPARAMS["STUDY_METRICS"] or _stages() != {"student"}:
        return {}
    job = os.environ.get("SLURM_JOB_ID", "local")
    name = HYPERPARAMS["STUDY_NAME"] or f"student-study-{job}"
    ident = {"name": name, "group": "student-study", "job_type": "student-study",
             "tags": ["student-study", "arms-" + "+".join(sorted(_student_arms())), f"kd-{HYPERPARAMS['STUDENT_KD']}", f"variant-{os.environ.get('SAM_VARIANT', 'legacy')}"],
             "notes": "All models of the student phase trained jointly in one process on identical batches (same GPUs, same wall clock); they differ only in their loss. Per-model energy is an attribution."}
    if HYPERPARAMS["STUDY_NAME"]:
        ident.update(id=re.sub(r"[^A-Za-z0-9_-]", "-", HYPERPARAMS["STUDY_NAME"]), resume="allow")
    return ident


def _student_order(gstep, names, study):
    """The order the students run in at this step (forward, backward and optimizer step). While the study measures, it goes through every permutation in turn, one per profiled block, because a model's
    measured time depended on where in the sequence it ran (job 4967621: the ablation, always last, showed a backward twice the distilled student's, which does strictly more work). A function of the
    global step alone, so every rank uses the same order and the DDP collectives stay matched. With the study off the order is fixed."""
    if not study.enabled:
        return list(names)
    orders = list(itertools.permutations(names))
    return list(orders[(gstep // study.profile_every) % len(orders)])


# ======== SAM Student Training ========
def train_student(train_dataloader, val_dataloader, teacher_start_weights, student_start_weights,
                   ablation_student_start_weights, sam3_student_start_weights,
                   run:wandb, start_epoch = 0, start_batch = 0):
    if is_main_process():
        print("\n=== Training Student (with Teacher Fine-tuning) ===")
    local_device = _local_device()

    text_encoder = create_text_encoder(num_layers=HYPERPARAMS["CLIP_TEXT_LAYERS"]).to(local_device)
    prior = create_prior(num_layers=HYPERPARAMS["PRIOR_LAYERS"], dropout=HYPERPARAMS["PRIOR_DROPOUT"]).to(local_device)
    sam_decoder = create_SAM().to(local_device)

    best_clip_text_ckpt, _, _ = get_best_weights_checkpoint(HYPERPARAMS['TEACHER_DIR'], "clip_text")
    best_prior_ckpt, _, _ = get_best_weights_checkpoint(HYPERPARAMS['TEACHER_DIR'], "prior")
    best_sam_decoder_ckpt, _, _ = get_best_weights_checkpoint(HYPERPARAMS['DECODER_DIR'] or HYPERPARAMS['CHECKPOINT_DIR'], "sam_decoder")

    if not best_clip_text_ckpt: raise FileNotFoundError("CLIP text ckpt not found for Student training.")
    if not best_prior_ckpt: raise FileNotFoundError("Prior ckpt not found for Student training.")
    if not best_sam_decoder_ckpt: raise FileNotFoundError("SAM Decoder ckpt not found for Student training.")

    if is_main_process():
        print(f"Text encoder weights: {best_clip_text_ckpt}")
    text_encoder.load_weights(best_clip_text_ckpt)
    if is_main_process():
        print(f"Prior model weights: {best_prior_ckpt}")
    prior.load_weights(best_prior_ckpt)
    if is_main_process():
        print(f"SAM decoder weights: {best_sam_decoder_ckpt}")
    sam_decoder.load_weights(best_sam_decoder_ckpt)

    # Kept in fp32 -- see the matching comment/reasoning in train_prior.
    for param in text_encoder.parameters(): param.requires_grad_(False)
    text_encoder.eval()
    for param in prior.parameters(): param.requires_grad_(False)
    prior.eval()

    # The teacher decoder is fine-tuned here, from the best SAM-decoder checkpoint on the first run and from its own latest checkpoint on a resume
    # (loaded below, before the DDP wrapper is built so every rank starts from identical weights).
    resuming = bool(student_start_weights) and os.path.exists(student_start_weights) and (start_epoch > 0 or start_batch > 0)
    if resuming:
        if teacher_start_weights and os.path.exists(teacher_start_weights):
            sam_decoder.load_weights(teacher_start_weights)
        print0(f"Resuming from {student_start_weights} (epoch {start_epoch + 1}, after batch {start_batch})")
    else:
        start_epoch, start_batch = 0, 0

    sam_decoder = _wrap_ddp(sam_decoder, find_unused_parameters=True)        # see train_SAM_decoder

    class TeacherModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.text_encoder = text_encoder
            self.prior = prior
            self.sam_decoder = sam_decoder

        def forward_frame(self, frame, text_tokens, memory, t=0, distributed=True):
            with torch.no_grad():
                text_emb  = self.text_encoder(text_tokens)
                prior_emb = self.prior(text_emb).float()
            # Through the DDP wrapper when training (see train_SAM_decoder); rank-0 validation uses the bare module so it needs no collective.
            decoder = self.sam_decoder if distributed else self.sam_decoder.module
            self.last_prior = prior_emb                           # [B,196,768], no gradient: the target of the student's Prior readout
            mask, new_memory = decoder(frame, prior_emb, memory, t)
            return mask, new_memory

        def init_memory(self, B, device):
            return self.sam_decoder.module.init_memory(B, device)

    teacher = TeacherModel().to(local_device)
    # All three students share the architecture fix; only the distilled student (and the SAM3-distilled one, whose target is SAM 3's mask) is given a teacher term, and only the distilled one the Prior readout.
    arch = dict(use_pad_mask=bool(HYPERPARAMS["STUDENT_PAD_MASK"]))
    kd = dict(kd_mode=HYPERPARAMS["STUDENT_KD"], kd_weight=HYPERPARAMS["STUDENT_KD_WEIGHT"], kd_temp=HYPERPARAMS["STUDENT_KD_TEMP"])
    student_prior_weight = HYPERPARAMS["STUDENT_PRIOR_WEIGHT"]
    student = create_Student(**arch, **kd, prior_head=student_prior_weight > 0).to(local_device)
    # Ablation baseline: a completely separate student instance trained on the exact
    # same batches/frames as `student`, but with no teacher influence at all (no
    # distillation term, ground-truth supervision only) — for comparing against the
    # distilled student's performance.
    ablation_student = create_Student(**arch).to(local_device)
    # SAM3-distilled student: a third, separate student instance oriented toward a
    # frozen, external SAM 3 model instead of `teacher` (this repo's own, co-trained
    # SAM decoder). Uses the exact same loss shape as the codistillation `student`
    # (compute_distill_loss), just fed SAM 3's precomputed mask (from
    # data/sam3_labels.py, read by key through data.segmentation_pack.Sam3Overlay, via the dataloader's 4th element) as the
    # "teacher" side instead of a live forward pass -- SAM 3 itself is never loaded
    # or run here, only its offline output is consumed. When a sample has no SAM 3
    # ground truth for the caption it was given (not yet generated, or no confident
    # match), the real ground-truth mask is used in its place, which makes that
    # term degenerate to plain supervised training for that one step.
    # Only when STUDENT_ARMS includes sam3 (CHANGES.md 7zzy): otherwise this student is not built, trained, evaluated or saved; the teacher fine-tune, the distilled student and the ablation are unchanged by it.
    sam3_student = create_Student(**arch, **kd).to(local_device) if "sam3" in _student_arms() else None

    if resuming:
        for model, path in ((student, student_start_weights), (ablation_student, ablation_student_start_weights), (sam3_student, sam3_student_start_weights)):
            if model is not None and path and os.path.exists(path):
                model.load_weights(path)

    student = _wrap_ddp(student)
    ablation_student = _wrap_ddp(ablation_student)
    sam3_student = _wrap_ddp(sam3_student) if sam3_student is not None else None

    optimizer_teacher_finetune = make_optimizer(teacher.sam_decoder, HYPERPARAMS["TEACHER_LR"], HYPERPARAMS["TEACHER_WEIGHT_DECAY"], HYPERPARAMS["TEACHER_OPT"])
    # STUDENT_OPT (default adam = torch.optim.Adam with the decay added to the gradient, exactly as before; see make_optimizer and HYPERPARAMS).
    optimizer_student = make_optimizer(student, HYPERPARAMS["STUDENT_LR"], HYPERPARAMS["STUDENT_WEIGHT_DECAY"], HYPERPARAMS["STUDENT_OPT"])
    # Same LR/weight decay/optimizer type as the distilled student — the only
    # intended difference between the two is the loss they're trained on.
    optimizer_ablation_student = make_optimizer(ablation_student, HYPERPARAMS["STUDENT_LR"], HYPERPARAMS["STUDENT_WEIGHT_DECAY"], HYPERPARAMS["STUDENT_OPT"])
    # Same again for the SAM3-distilled student — only the distillation target differs.
    optimizer_sam3_student = make_optimizer(sam3_student, HYPERPARAMS["STUDENT_LR"], HYPERPARAMS["STUDENT_WEIGHT_DECAY"], HYPERPARAMS["STUDENT_OPT"]) if sam3_student is not None else None

    # (model name, weights prefix, optimizer, start weights): one place that knows all four.
    parts = [
        ("teacher", "student_phase_teacher", optimizer_teacher_finetune, teacher_start_weights),
        ("student", "student_phase_student", optimizer_student, student_start_weights),
        ("ablation", "student_phase_student_ablation", optimizer_ablation_student, ablation_student_start_weights),
    ]
    if sam3_student is not None:
        parts.append(("sam3", "student_phase_student_sam3", optimizer_sam3_student, sam3_student_start_weights))
    all_students = [m for m in (student, ablation_student, sam3_student) if m is not None]
    all_ddp = [m for m in (teacher.sam_decoder, student, ablation_student, sam3_student) if m is not None]
    names_in_use = ", ".join(n for n, _, _, _ in parts)

    def val_text(v):
        """'Teacher Val Loss: ..., Student Val Loss: ..., Ablation Val Loss: ...' (+ SAM3-distilled when that student is trained), v in the order of `parts`."""
        t = f"Teacher Val Loss: {v[0]:.4f}, Student Val Loss: {v[1]:.4f}, Ablation Val Loss: {v[2]:.4f}"
        return t + (f", SAM3-Distilled Val Loss: {v[3]:.4f}" if sam3_student is not None else "")

    epochs = HYPERPARAMS["TEACHER_STUDENT_EPOCHS"]
    steps_per_epoch = _steps_per_epoch(train_dataloader)
    total_steps = epochs * steps_per_epoch
    first_batch_of_resume = start_batch + 1 if start_batch > 0 else 0
    completed = start_epoch * steps_per_epoch + first_batch_of_resume
    schedulers = {name: _seg_scheduler(opt, total_steps, completed) for name, _, opt, _ in parts}
    if resuming:
        restored = [name for name, prefix, opt, path in parts if _resume_optimizer(opt, path, prefix, prefix + "_optim", local_device)]
        print0(f"Optimizer state restored for: {', '.join(restored) or 'none (no saved state found)'}")
    print0(f"[Student phase] {epochs} epoch(s) x {steps_per_epoch} steps (batch {train_dataloader.batch_size}, {dist.get_world_size() if dist.is_initialized() else 1} GPUs) "
           f"= {total_steps} steps; models trained: {names_in_use}; teacher {HYPERPARAMS['TEACHER_OPT']} lr {HYPERPARAMS['TEACHER_LR']:.3g} wd {HYPERPARAMS['TEACHER_WEIGHT_DECAY']:g}; "
           f"students {HYPERPARAMS['STUDENT_OPT']} lr {HYPERPARAMS['STUDENT_LR']:.3g} wd {HYPERPARAMS['STUDENT_WEIGHT_DECAY']:g}; grad clip {HYPERPARAMS['GRAD_CLIP_NORM']}; "
           f"padding mask {'on' if HYPERPARAMS['STUDENT_PAD_MASK'] else 'off'}, teacher mask term {HYPERPARAMS['STUDENT_KD']} x {HYPERPARAMS['STUDENT_KD_WEIGHT']:g} (T {HYPERPARAMS['STUDENT_KD_TEMP']:g}), Prior readout weight {HYPERPARAMS['STUDENT_PRIOR_WEIGHT']:g}")

    def evaluate():
        """Mean loss per FRAME for the four models over the WHOLE validation split: every rank evaluates its own share and the totals are combined by one all-reduce at the end
        (see _all_reduce_means), so EVERY rank must call this at the same step. The forward passes themselves use the bare modules: no collective inside them."""
        teacher.sam_decoder.eval()
        for m in all_students:
            m.eval()
        val_means = [_FiniteMean() for _ in parts]             # in the order of `parts`: teacher, student, ablation (, SAM3-distilled)
        xval = _study_val_means([n for n, _, _, _ in parts]) if study.enabled else {}
        with _val_grad_mode():
            for v_batch in val_dataloader:
                if v_batch is None: continue
                v_images, v_true_masks, v_texts, v_sam3_masks = v_batch
                for v_img, v_mask, v_txt, v_sam3_mask in zip(v_images, v_true_masks, v_texts, v_sam3_masks):
                    v_mask = v_mask.to(local_device).float()
                    v_img = v_img.to(local_device)
                    v_txt = v_txt.to(local_device)
                    v_sam3_target = v_sam3_mask.to(local_device).float().unsqueeze(0) if v_sam3_mask is not None else None

                    mem_t = teacher.init_memory(v_img.shape[0], local_device)
                    mem_s = student.module.init_memory(v_img.shape[0], local_device)
                    mem_a = ablation_student.module.init_memory(v_img.shape[0], local_device)
                    mem_3 = sam3_student.module.init_memory(v_img.shape[0], local_device) if sam3_student is not None else None

                    for t in range(v_img.shape[1]):
                        teacher_out, mem_t = teacher.forward_frame(v_img[:, t], v_txt, mem_t, t, distributed=False)
                        student_out, mem_s = student.module(v_img[:, t], v_txt, mem_s, t)
                        ablation_out, mem_a = ablation_student.module(v_img[:, t], v_txt, mem_a, t)
                        if sam3_student is not None:
                            sam3_student_out, mem_3 = sam3_student.module(v_img[:, t], v_txt, mem_3, t)

                        # All four validation losses are the SAME measure, the supervised loss against the true mask, so they are comparable with each other and the 'best' checkpoint of each
                        # model is the one that is best against the truth. (The students' validation losses used to include the teacher's term; with the soft-label term, scaled by T^2 and with the
                        # teacher's own entropy in it, that would have made the distilled student's number incomparable with the ablation's and its best checkpoint a teacher-dependent choice.)
                        # The training log's 'Student Loss' is still the training objective's mask part, teacher term included.
                        val_means[0].add(iou_loss(teacher_out, v_mask[:, t]).item())
                        val_means[1].add(iou_loss(student_out, v_mask[:, t]).item())
                        val_means[2].add(iou_loss(ablation_out, v_mask[:, t]).item())
                        if sam3_student is not None:
                            val_means[3].add(iou_loss(sam3_student_out, v_mask[:, t]).item())
                        if study.enabled:
                            _study_val_frame(xval, {"teacher": teacher_out, "student": student_out, "ablation": ablation_out, **({"sam3": sam3_student_out} if sam3_student is not None else {})}, v_mask[:, t])
        teacher.sam_decoder.train()
        for m in all_students:
            m.train()
        _all_reduce_means(val_means + list(xval.values()), local_device)           # the study's metrics ride in the same collective
        study_val.clear()
        study_val.update({k: m.mean() for k, m in xval.items() if m.n > 0})
        val_stats.update(bad=[m.bad for m in val_means], n=val_means[0].n + val_means[0].bad)
        return tuple(m.mean() for m in val_means)

    val_stats = {"bad": [0] * len(parts), "n": 0}
    # ---- the study (CHANGES.md 7zzzf): every hook below is a no-op when STUDY_METRICS=0
    study = student_telemetry.StudyTelemetry(
        names=[n for n, _, _, _ in parts], run=run, is_main=is_main_process(), world_size=dist.get_world_size() if dist.is_initialized() else 1, device=local_device,
        torch_module=torch, dist_module=dist, checkpoint_dir=HYPERPARAMS["CHECKPOINT_DIR"], job_id=os.environ.get("SLURM_JOB_ID", str(os.getpid())),
        log_every=HYPERPARAMS["STUDY_LOG_EVERY"], profile_every=HYPERPARAMS["STUDY_PROFILE_EVERY"], enabled=bool(HYPERPARAMS["STUDY_METRICS"]))
    study_val, best_val = {}, {}

    def run_eval(gstep):
        """evaluate() (every rank, same step) plus the study's validation record. The losses are exactly what evaluate() returned before; the extra metrics come out of the same pass."""
        t_eval = time.time()
        vals = evaluate()
        metrics = {n: {"loss": float(v)} for (n, _, _, _), v in zip(parts, vals)}
        for (n, m), v in study_val.items():
            metrics[n][m] = v
        for n, d in metrics.items():
            if math.isfinite(d["loss"]):
                best_val[n] = min(best_val.get(n, float("inf")), d["loss"])
        study.log_val(gstep, metrics, time.time() - t_eval, best=dict(best_val))
        return vals

    val_note = lambda: (f"; {val_stats['n']} validation frames"                                                                                                    # noqa: E731
                        + (f"; non-finite losses left out: teacher {val_stats['bad'][0]}, student {val_stats['bad'][1]}, "
                           f"ablation {val_stats['bad'][2]}" + (f", SAM3-distilled {val_stats['bad'][3]}" if sam3_student is not None else "") if any(val_stats["bad"]) else ""))

    def save(name_suffix, vals):
        """Writes the four weight files and their optimizer states, then prunes each to latest + best."""
        models = {"teacher": teacher.sam_decoder.module, "student": student.module, "ablation": ablation_student.module}
        if sam3_student is not None:
            models["sam3"] = sam3_student.module
        for (name, prefix, opt, _), val in zip(parts, vals):
            filename = f"{prefix}_epoch_{name_suffix}_{val:.4f}"
            models[name].store_weights(HYPERPARAMS["CHECKPOINT_DIR"], filename)
            _save_optimizer_state(opt, HYPERPARAMS["CHECKPOINT_DIR"], filename, prefix, prefix + "_optim")
            prune_checkpoints(HYPERPARAMS["CHECKPOINT_DIR"], prefix, os.path.join(HYPERPARAMS["CHECKPOINT_DIR"], filename))

    if dist.is_initialized():
        dist.barrier()
        if is_main_process():
            print("[Sync] All ranks ready. Starting joint training loop.")
    study.log_config(_study_config(study, parts, teacher, {n: m for n, m in (("student", student), ("ablation", ablation_student), ("sam3", sam3_student)) if m is not None},
                                   train_dataloader, steps_per_epoch, epochs))
    flops_todo = True
    gstep = completed - 1                      # the global step (over epochs) the study labels its records with

    sampler = train_dataloader.sampler
    health = {name: {"bad_streak": 0, "skipped": 0} for name, _, _, _ in parts}
    for epoch in range(start_epoch, epochs):
        teacher.sam_decoder.train()
        student.train()
        ablation_student.train()
        if sam3_student is not None:
            sam3_student.train()

        total_teacher_loss = 0.0
        total_student_loss = 0.0
        total_ablation_loss = 0.0
        total_sam3_student_loss = 0.0
        batch_count = 0
        first_batch = first_batch_of_resume if epoch == start_epoch else 0
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        if hasattr(sampler, "skip"):
            sampler.skip = first_batch * (train_dataloader.batch_size or 1)
        t_epoch = t_report = t_prev_end = time.time()
        batch_idx = first_batch - 1

        for batch_idx, batch in enumerate(train_dataloader, start=first_batch):
            if batch_idx >= steps_per_epoch:
                break
            gstep = epoch * steps_per_epoch + batch_idx
            if batch is None:
                study.end_step(gstep)                  # EVERY rank counts every iteration: the interval's flush holds collectives and must happen at the same step everywhere
                continue
            t_batch = time.time()
            study.add("data_wait_s", t_batch - t_prev_end)       # time spent waiting for the batch (the data loader), evaluation and checkpointing excluded
            study.begin_step(gstep)
            order = _student_order(gstep, ["student", "ablation"] + (["sam3"] if sam3_student is not None else []), study)

            if len(batch) == 5:                       # the loader of a run with distillation-only entries (STUDENT_REJECTED_DIR): a last list of flags
                images, true_masks, texts, sam3_masks, distill_flags = batch
            else:
                images, true_masks, texts, sam3_masks = batch
                distill_flags = [False] * len(images)

            current_batch_teacher_loss_sum = 0
            current_batch_student_loss_sum = 0
            current_batch_ablation_loss_sum = 0
            current_batch_sam3_student_loss_sum = 0
            current_batch_prior_loss_sum = 0.0
            frames_in_batch = 0                       # frames of TRUSTED samples: the losses logged below are theirs; a distillation-only sample's loss is logged apart
            kd_only_sum, kd_only_frames, prior_only_sum = 0.0, 0, 0.0
            comp = {"kd_s": 0.0, "sup_s": 0.0, "kd_3": 0.0, "sup_3": 0.0, "n_3": 0}         # the study's loss components of this step (sums over the trusted frames)

            for _, _, opt, _ in parts:
                opt.zero_grad()

            for s, (img, mask, txt, sam3_mask, distill_only) in enumerate(zip(images, true_masks, texts, sam3_masks, distill_flags)):
                mask = mask.to(local_device).float()
                img = img.to(local_device)
                txt = txt.to(local_device)
                # One SAM 3 ground-truth mask per sample (matching whichever
                # persona caption txt is for), reused across every frame t of a
                # video sample -- the same simplification SA-V's captions
                # themselves already make (one caption per object, from one
                # representative frame). None (not yet generated, or no
                # confident match) falls back to the real ground-truth mask,
                # which makes compute_distill_loss degenerate to plain
                # supervised training for that sample.
                sam3_target = sam3_mask.to(local_device).float().unsqueeze(0) if sam3_mask is not None else None

                T = img.shape[1]
                mem_t = teacher.init_memory(img.shape[0], local_device)
                mem_s = student.module.init_memory(img.shape[0], local_device)
                mem_a = ablation_student.module.init_memory(img.shape[0], local_device)
                mem_3 = sam3_student.module.init_memory(img.shape[0], local_device) if sam3_student is not None else None

                if flops_todo and study.enabled and is_main_process():          # once, rank 0 only: no collective inside
                    flops_todo = False
                    study.log_config(_study_flops(teacher, student, ablation_student, sam3_student, img[:, 0], txt, mem_t, mem_s, mem_a, mem_3), key="study_flops")

                for t in range(T):
                    last = (s == len(images) - 1) and (t == T - 1)
                    with _grad_sync(last, *all_ddp):
                        with study.seg("teacher_fwd"):
                            teacher_out, mem_t_new = teacher.forward_frame(img[:, t], txt, mem_t, t)
                        models_, mems_, fwd = {"student": student, "ablation": ablation_student, "sam3": sam3_student}, {"student": mem_s, "ablation": mem_a, "sam3": mem_3}, {}
                        for name_ in order:                      # see _student_order
                            with study.seg(f"{name_}_fwd"):
                                fwd[name_] = models_[name_](img[:, t], txt, mems_[name_], t)
                        (student_out, mem_s_new), (ablation_out, mem_a_new) = fwd["student"], fwd["ablation"]
                        sam3_student_out, mem_3_new = fwd.get("sam3", (None, None))

                        # the losses of this frame; a trusted sample as before, a distillation-only one on the teacher's mask alone (see _student_frame_losses). The ablation gets
                        # no teacher influence whatsoever: ground-truth supervision only.
                        with study.seg("loss"):
                            L = _student_frame_losses(student, ablation_student, sam3_student, teacher_out, student_out, ablation_out, sam3_student_out, mask[:, t], sam3_target,
                                                      teacher.last_prior, student_prior_weight, bool(distill_only), HYPERPARAMS["STUDENT_REJECTED_KD_SCALE"])

                        # each model's gradient for a sample is the mean over its frames (see train_SAM_decoder)
                        with study.seg("teacher_bwd"):
                            (L["teacher"] / T).backward(retain_graph=True)
                        losses_ = {"student": L["student_total"], "ablation": L["ablation"], "sam3": L["sam3"]}
                        for position_, name_ in enumerate(order, start=1):
                            with study.seg(f"{name_}_bwd", position=position_):
                                (losses_[name_] / T).backward()

                    if distill_only:
                        kd_only_sum += L["student_mask"].item()
                        kd_only_frames += 1
                        if L["prior"] is not None:
                            prior_only_sum += L["prior"].item()
                    else:
                        current_batch_teacher_loss_sum += L["teacher"].item()
                        current_batch_student_loss_sum += L["student_mask"].item()
                        if L["prior"] is not None:
                            current_batch_prior_loss_sum += L["prior"].item()
                        current_batch_ablation_loss_sum += L["ablation"].item()
                        if L["sam3"] is not None:
                            current_batch_sam3_student_loss_sum += L["sam3"].item()
                        if study.enabled:
                            _study_accumulate(comp, student, sam3_student)

                    mem_t = mem_t_new.detach()
                    mem_s = mem_s_new.detach()
                    mem_a = mem_a_new.detach()
                    if sam3_student is not None:
                        mem_3 = mem_3_new.detach()
                    if not distill_only:
                        frames_in_batch += 1

            models_by_name = {"teacher": teacher.sam_decoder, "student": student, "ablation": ablation_student}
            if sam3_student is not None:
                models_by_name["sam3"] = sam3_student
            optimizers_ = {n_: o_ for n_, _, o_, _ in parts}
            for name in ["teacher", *order]:
                with study.seg(f"{name}_opt"):
                    _step_or_skip(optimizers_[name], models_by_name[name].parameters(), health[name])
                    schedulers[name].step()

            if frames_in_batch > 0:                   # a step whose samples were all distillation-only has no trusted loss: it is left out of the epoch averages
                batch_count += 1
            avg_batch_teacher_loss = current_batch_teacher_loss_sum / max(1, frames_in_batch)          # mean loss per frame
            avg_batch_student_loss = current_batch_student_loss_sum / max(1, frames_in_batch)
            avg_batch_ablation_loss = current_batch_ablation_loss_sum / max(1, frames_in_batch)
            avg_batch_sam3_student_loss = current_batch_sam3_student_loss_sum / max(1, frames_in_batch)
            avg_batch_prior_loss = current_batch_prior_loss_sum / max(1, frames_in_batch)
            if frames_in_batch > 0:
                total_teacher_loss += avg_batch_teacher_loss
                total_student_loss += avg_batch_student_loss
                total_ablation_loss += avg_batch_ablation_loss
                total_sam3_student_loss += avg_batch_sam3_student_loss
            if study.enabled:
                if frames_in_batch > 0:
                    study.add("loss/teacher", avg_batch_teacher_loss)
                    study.add("loss/student", avg_batch_student_loss)                              # the training objective's mask part: teacher term + truth term
                    study.add("loss/ablation", avg_batch_ablation_loss)
                    study.add("kd/student", float(comp["kd_s"]) / frames_in_batch)                 # the teacher term alone, as the student's own measure of it (before its weight)
                    study.add("sup/student", float(comp["sup_s"]) / frames_in_batch)               # the truth term alone
                    if student_prior_weight > 0:
                        study.add("prior/student", avg_batch_prior_loss)
                    if sam3_student is not None:
                        study.add("loss/sam3", avg_batch_sam3_student_loss)
                        study.add("sup/sam3", float(comp["sup_3"]) / frames_in_batch)
                        if comp["n_3"] > 0:
                            study.add("kd/sam3", float(comp["kd_3"]) / comp["n_3"])                # over the frames that HAVE a SAM 3 mask
                        study.add("sam3_frac", comp["n_3"] / frames_in_batch)
                for name_, h_ in health.items():
                    study.add(f"grad/{name_}", h_.get("grad_norm"))
                study.add("step_s", time.time() - t_batch)
                study.end_step(gstep, extra_flat={"train/epoch": epoch + 1, "train/skipped_steps": sum(h_["skipped"] for h_ in health.values()),
                                                  "train/samples": (gstep + 1) * study.world * (train_dataloader.batch_size or 1),
                                                  **{f"train/{n_}/lr": sch.get_last_lr()[0] for n_, sch in schedulers.items()}})
            t_prev_end = time.time()

            if batch_idx % HYPERPARAMS["SEG_LOG_EVERY"] == 0 and is_main_process():
                t_lr = schedulers["teacher"].get_last_lr()[0]
                s_lr = schedulers["student"].get_last_lr()[0]
                a_lr = schedulers["ablation"].get_last_lr()[0]
                sam3_lr = schedulers["sam3"].get_last_lr()[0] if sam3_student is not None else None
                now = time.time()
                rate = HYPERPARAMS["SEG_LOG_EVERY"] / max(now - t_report, 1e-6) if batch_idx > first_batch else float("nan")
                t_report = now
                skipped = sum(h["skipped"] for h in health.values())
                if frames_in_batch > 0:
                    print(f"Student Epoch {epoch+1}/{epochs} | Batch {batch_idx}/{steps_per_epoch} | Teacher Loss: {avg_batch_teacher_loss:.4f}, Student Loss: {avg_batch_student_loss:.4f}, "
                          f"Ablation Loss: {avg_batch_ablation_loss:.4f}" + (f", SAM3-Distilled Loss: {avg_batch_sam3_student_loss:.4f}" if sam3_student is not None else "")
                          + (f", Prior readout (1-cos): {avg_batch_prior_loss:.3f}" if student_prior_weight > 0 else "") + f" | {rate:.2f} steps/s | skipped {skipped}")
                else:
                    print(f"Student Epoch {epoch+1}/{epochs} | Batch {batch_idx}/{steps_per_epoch} | distillation-only sample: the student's loss is the teacher's mask term "
                          f"{kd_only_sum / max(1, kd_only_frames):.4f}" + (f", Prior readout (1-cos): {prior_only_sum / max(1, kd_only_frames):.3f}" if student_prior_weight > 0 else "")
                          + f"; the other models get no loss from it | {rate:.2f} steps/s | skipped {skipped}")
                run.log({
                    **({"student_phase_batch_teacher_loss": avg_batch_teacher_loss,
                        "student_phase_batch_student_loss": avg_batch_student_loss,
                        "student_phase_batch_ablation_loss": avg_batch_ablation_loss,
                        **({"student_phase_batch_sam3_student_loss": avg_batch_sam3_student_loss} if sam3_student is not None else {})} if frames_in_batch > 0 else {}),
                    **({"student_phase_distill_only_kd_loss": kd_only_sum / kd_only_frames} if kd_only_frames else {}),
                    "student_phase_epoch": epoch + 1,
                    "student_phase_batch_idx": batch_idx,
                    "student_phase_teacher_lr": t_lr,
                    "student_phase_student_lr": s_lr,
                    "student_phase_ablation_lr": a_lr,
                    **({"student_phase_sam3_student_lr": sam3_lr} if sam3_student is not None else {}),
                    "student_phase_skipped_steps": skipped,
                    **({"student_phase_prior_readout_loss": avg_batch_prior_loss} if frames_in_batch > 0 else {}),
                })

            if batch_idx > 0 and batch_idx % HYPERPARAMS["SAVE_FREQ"] == 0:
                vals = run_eval(gstep)                     # every rank, at this same step: the mean over the whole validation split
                if is_main_process():                      # saving and logging stay on rank 0
                    save(f"{epoch+1}_batch_{batch_idx}", vals)
                    print(f"Saved Joint Phase partial epoch {epoch+1} batch {batch_idx}({val_text(vals)}{val_note()})")
                t_prev_end = time.time()

        if is_main_process():
            avg_epoch_teacher_loss = total_teacher_loss / batch_count if batch_count > 0 else 0
            avg_epoch_student_loss = total_student_loss / batch_count if batch_count > 0 else 0
            avg_epoch_ablation_loss = total_ablation_loss / batch_count if batch_count > 0 else 0
            avg_epoch_sam3_student_loss = total_sam3_student_loss / batch_count if batch_count > 0 else 0
            print(f"Student Epoch {epoch+1} Avg Losses - Teacher: {avg_epoch_teacher_loss:.4f}, Student: {avg_epoch_student_loss:.4f}, "
                  f"Ablation: {avg_epoch_ablation_loss:.4f}" + (f", SAM3-Distilled: {avg_epoch_sam3_student_loss:.4f}" if sam3_student is not None else "") + f" ({(time.time() - t_epoch) / 3600:.2f} h)")
        vals = run_eval((epoch + 1) * steps_per_epoch - 1)  # every rank (see above)
        if is_main_process():
            save(f"{epoch+1}_complete", vals)
            print(f"Saved Joint Phase epoch {epoch+1} ({val_text(vals)}{val_note()})")
    if is_main_process():
        print("Student training completed.\n")
    study.finish(last_step=gstep)                   # every rank: it flushes the last, partial interval

def train_student_sam3_only(train_dataloader, val_dataloader, sam3_student_start_weights, run, start_epoch=0, start_batch=0):
    """The SAM3-distilled student ALONE (STUDENT_ARMS=sam3, CHANGES.md 7zzy): no CLIP, no Prior, no teacher decoder and no other student, so no teacher forward pass at all. It sees the same
    entries in the same order as the joint job, because the loaders are built by the same code from the same records (the sampler's order is a function of the seed, the epoch and the world size),
    and its loss is the one of the joint job (_sam3_frame_loss). Validation is the truth-only loss, like every other model's."""
    print0("\n=== Training the SAM3-distilled student alone (no teacher forward pass) ===")
    local_device = _local_device()
    prefix = "student_phase_student_sam3"
    model = create_Student(use_pad_mask=bool(HYPERPARAMS["STUDENT_PAD_MASK"])).to(local_device)
    resuming = bool(sam3_student_start_weights) and os.path.exists(sam3_student_start_weights) and (start_epoch > 0 or start_batch > 0)
    if resuming:
        model.load_weights(sam3_student_start_weights)
        print0(f"Resuming from {sam3_student_start_weights} (epoch {start_epoch + 1}, after batch {start_batch})")
    else:
        start_epoch, start_batch = 0, 0
    sam3_student = _wrap_ddp(model)
    optimizer = make_optimizer(sam3_student, HYPERPARAMS["STUDENT_LR"], HYPERPARAMS["STUDENT_WEIGHT_DECAY"], HYPERPARAMS["STUDENT_OPT"])
    epochs = HYPERPARAMS["TEACHER_STUDENT_EPOCHS"]
    steps_per_epoch = _steps_per_epoch(train_dataloader)
    total_steps = epochs * steps_per_epoch
    first_batch_of_resume = start_batch + 1 if start_batch > 0 else 0
    scheduler = _seg_scheduler(optimizer, total_steps, start_epoch * steps_per_epoch + first_batch_of_resume)
    if resuming:
        print0(f"Optimizer state restored: {_resume_optimizer(optimizer, sam3_student_start_weights, prefix, prefix + '_optim', local_device)}")
    print0(f"[SAM3 student phase] {epochs} epoch(s) x {steps_per_epoch} steps (batch {train_dataloader.batch_size}, {dist.get_world_size() if dist.is_initialized() else 1} GPUs) = {total_steps} steps; "
           f"{HYPERPARAMS['STUDENT_OPT']} lr {HYPERPARAMS['STUDENT_LR']:.3g} wd {HYPERPARAMS['STUDENT_WEIGHT_DECAY']:g}; grad clip {HYPERPARAMS['GRAD_CLIP_NORM']}; padding mask "
           f"{'on' if HYPERPARAMS['STUDENT_PAD_MASK'] else 'off'}; SAM 3 term: binary cross-entropy x {HYPERPARAMS['STUDENT_SAM3_KD_WEIGHT']:g}, used above SAM 3 score {HYPERPARAMS['STUDENT_SAM3_MIN_SCORE']:g}")
    val_stats = {"bad": 0, "n": 0}

    def evaluate():
        """Mean truth-only loss per frame over the whole validation split (every rank evaluates its share; see _all_reduce_means), so every rank must call this at the same step."""
        sam3_student.eval()
        mean_ = _FiniteMean()
        with _val_grad_mode():
            for v_batch in val_dataloader:
                if v_batch is None: continue
                for v_img, v_mask, v_txt in zip(v_batch[0], v_batch[1], v_batch[2]):
                    v_mask, v_img, v_txt = v_mask.to(local_device).float(), v_img.to(local_device), v_txt.to(local_device)
                    mem = sam3_student.module.init_memory(v_img.shape[0], local_device)
                    for t in range(v_img.shape[1]):
                        out, mem = sam3_student.module(v_img[:, t], v_txt, mem, t)
                        mean_.add(iou_loss(out, v_mask[:, t]).item())
        sam3_student.train()
        _all_reduce_means([mean_], local_device)
        val_stats.update(bad=mean_.bad, n=mean_.n + mean_.bad)
        return mean_.mean()

    def save(name_suffix, val):
        filename = f"{prefix}_epoch_{name_suffix}_{val:.4f}"
        sam3_student.module.store_weights(HYPERPARAMS["CHECKPOINT_DIR"], filename)
        _save_optimizer_state(optimizer, HYPERPARAMS["CHECKPOINT_DIR"], filename, prefix, prefix + "_optim")
        prune_checkpoints(HYPERPARAMS["CHECKPOINT_DIR"], prefix, os.path.join(HYPERPARAMS["CHECKPOINT_DIR"], filename))

    if dist.is_initialized():
        dist.barrier()
        if is_main_process():
            print("[Sync] All ranks ready. Starting the SAM3 student loop.")
    sampler = train_dataloader.sampler
    health = {"bad_streak": 0, "skipped": 0}
    for epoch in range(start_epoch, epochs):
        sam3_student.train()
        total_loss, batch_count = 0.0, 0
        first_batch = first_batch_of_resume if epoch == start_epoch else 0
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        if hasattr(sampler, "skip"):
            sampler.skip = first_batch * (train_dataloader.batch_size or 1)
        t_epoch = t_report = time.time()
        batch_idx = first_batch - 1
        for batch_idx, batch in enumerate(train_dataloader, start=first_batch):
            if batch_idx >= steps_per_epoch:
                break
            if batch is None: continue
            if len(batch) == 5:
                images, true_masks, texts, sam3_masks, distill_flags = batch
            else:
                images, true_masks, texts, sam3_masks = batch
                distill_flags = [False] * len(images)
            optimizer.zero_grad()
            loss_sum, frames, with_mask = 0.0, 0, 0
            for s, (img, mask, txt, sam3_mask, distill_only) in enumerate(zip(images, true_masks, texts, sam3_masks, distill_flags)):
                mask, img, txt = mask.to(local_device).float(), img.to(local_device), txt.to(local_device)
                sam3_target = sam3_mask.to(local_device).float().unsqueeze(0) if sam3_mask is not None else None
                T = img.shape[1]
                mem = sam3_student.module.init_memory(img.shape[0], local_device)
                for t in range(T):
                    last = (s == len(images) - 1) and (t == T - 1)
                    with _grad_sync(last, sam3_student):
                        out, mem_new = sam3_student(img[:, t], txt, mem, t)
                        L = _sam3_frame_loss(sam3_student, out, sam3_target, mask[:, t], bool(distill_only))
                        (L / T).backward()
                    loss_sum += L.item()
                    frames += 1
                    with_mask += int(sam3_target is not None)
                    mem = mem_new.detach()
            _step_or_skip(optimizer, sam3_student.parameters(), health)
            scheduler.step()
            batch_count += 1
            avg = loss_sum / max(1, frames)
            total_loss += avg
            if batch_idx % HYPERPARAMS["SEG_LOG_EVERY"] == 0 and is_main_process():
                now = time.time()
                rate = HYPERPARAMS["SEG_LOG_EVERY"] / max(now - t_report, 1e-6) if batch_idx > first_batch else float("nan")
                t_report = now
                print(f"SAM3 Student Epoch {epoch+1}/{epochs} | Batch {batch_idx}/{steps_per_epoch} | Loss: {avg:.4f} | frames with a SAM 3 mask {with_mask}/{frames} | {rate:.2f} steps/s | skipped {health['skipped']}")
                run.log({"student_phase_batch_sam3_student_loss": avg, "student_phase_sam3_student_lr": scheduler.get_last_lr()[0], "student_phase_epoch": epoch + 1,
                         "student_phase_batch_idx": batch_idx, "student_phase_skipped_steps": health["skipped"]})
            if batch_idx > 0 and batch_idx % HYPERPARAMS["SAVE_FREQ"] == 0:
                val = evaluate()                           # every rank, at this same step
                if is_main_process():
                    save(f"{epoch+1}_batch_{batch_idx}", val)
                    print(f"Saved SAM3 student partial epoch {epoch+1} batch {batch_idx} (Val Loss: {val:.4f}; {val_stats['n']} validation frames"
                          + (f"; non-finite losses left out: {val_stats['bad']}" if val_stats["bad"] else "") + ")")
        if is_main_process():
            print(f"SAM3 Student Epoch {epoch+1} Avg Loss: {total_loss / max(1, batch_count):.4f} ({(time.time() - t_epoch) / 3600:.2f} h)")
        val = evaluate()
        if is_main_process():
            save(f"{epoch+1}_complete", val)
            print(f"Saved SAM3 student epoch {epoch+1} (Val Loss: {val:.4f}; {val_stats['n']} validation frames)")
    if is_main_process():
        print("SAM3 student training completed.\n")
    if dist.is_initialized():
        dist.barrier()


def _laion_train_done(train_path):
    # Packed mode (the retired LAION packer) leaves no train.jsonl.gz -- its
    # completion marker is pack/train.done. Fall back to the gzip marker otherwise.
    pack_dir = os.path.join(os.path.dirname(train_path), "pack")
    if os.path.isdir(pack_dir):
        return os.path.exists(os.path.join(pack_dir, "train.done"))
    return os.path.exists(train_path + ".done")

def _laion_published(train_path, val_path):
    # A plain existence check on the ".done" markers -- avoids decompressing and
    # parsing a potentially huge file on every 30s poll from every waiting rank.
    return _laion_train_done(train_path) and os.path.exists(val_path + ".done")

def _publish_laion_done(train_path, val_path):
    # LAIONDataset writes ".done" only when it actually runs a download; the
    # "already staged on disk" path (offline builder / packed output) returns
    # without it, which would leave non-main ranks polling _laion_published()
    # forever. The main rank calls this once both splits have loaded.
    pack_dir = os.path.join(os.path.dirname(train_path), "pack")
    train_marker = (os.path.join(pack_dir, "train.done") if os.path.isdir(pack_dir)
                    else train_path + ".done")
    for marker in (train_marker, val_path + ".done"):
        if not os.path.exists(marker):
            open(marker, "w").close()

def get_ddp_laion_datasets(hf_token):
    # LAION_LOCAL_DEFAULT_DIR is shared GPFS -- there's only one final train/val
    # file, so exactly one process for the whole job (the global main process, not
    # one per node) downloads it. A prior multi-node design had every node's local
    # rank 0 claim disjoint chunks of the stream concurrently -- in principle real
    # work-sharing, but in practice it meant many independent skip-to-arbitrary-
    # position reads into the same shuffled, shard-backed stream, which forced
    # repeated re-reads of the same underlying parquet shards and was enough load to
    # make HuggingFace's CDN start timing out and returning 503s. A single,
    # continuously-advancing reader (see LAIONDataset._download_all) doesn't have
    # that problem, so we're back to one downloader -- slower, but the only version
    # of this that has actually stayed up long enough to make progress.
    #
    # Every other rank polls the filesystem for the completed files instead of
    # blocking on a dist.barrier(): a fresh 200k-sample download can legitimately
    # run for many hours, long enough to blow past any sane NCCL collective
    # watchdog timeout -- which previously aborted the entire process group once
    # ranks waiting at a barrier here timed out.
    kwargs = dict(
        hf_token=hf_token,
        total_samples=HYPERPARAMS["LAION_TOTAL_SAMPLES"],
        val_size=HYPERPARAMS["LAION_VAL_SIZE"],
        download_workers=HYPERPARAMS["LAION_DOWNLOAD_WORKERS"],
    )
    train_path = os.path.join(LAION_LOCAL_DEFAULT_DIR, "train.jsonl.gz")
    val_path = os.path.join(LAION_LOCAL_DEFAULT_DIR, "val.jsonl.gz")

    if is_main_process():
        train_dataset = get_laion_dataset(split="train", **kwargs)
        val_dataset = get_laion_dataset(split="val", **kwargs)
        _publish_laion_done(train_path, val_path)
    else:
        while not _laion_published(train_path, val_path):
            time.sleep(30)
        train_dataset = get_laion_dataset(split="train", **kwargs)
        val_dataset = get_laion_dataset(split="val", **kwargs)

    if dist.is_initialized():
        dist.barrier()
    return train_dataset, val_dataset

def _stages():
    stages = {x.strip() for x in HYPERPARAMS["TRAIN_STAGES"].split(",") if x.strip()}
    unknown = stages - {"clip", "prior", "decoder", "student"}
    if unknown or not stages:
        raise ValueError(f"TRAIN_STAGES must be a comma list of clip, prior, decoder, student (got {HYPERPARAMS['TRAIN_STAGES']!r})")
    return stages

def _student_arms():
    """The models the student phase trains (STUDENT_ARMS): teacher + student + ablation, optionally + sam3, or sam3 alone."""
    raw = HYPERPARAMS["STUDENT_ARMS"].replace("+", ",")            # '+' because sbatch --export=... cannot carry a comma inside a value
    arms = {x.strip() for x in raw.split(",") if x.strip()}
    if arms == {"all"}:
        arms = {"teacher", "student", "ablation", "sam3"}
    base = {"teacher", "student", "ablation"}
    if not (arms == {"sam3"} or (base <= arms <= base | {"sam3"})):
        raise ValueError(f"STUDENT_ARMS must be 'teacher,student,ablation' (optionally with ',sam3'; '+' also separates), 'all' or 'sam3' alone (got {HYPERPARAMS['STUDENT_ARMS']!r})")
    return frozenset(arms)


def _student_progress_prefix():
    """Which checkpoint family says how far the student phase is: the distilled student's, or the SAM3 student's when that is the only model."""
    return "student_phase_student_sam3" if _student_arms() == {"sam3"} else "student_phase_student"


def _preflight_segmentation(stages):
    """Everything the decoder/student phases need, checked on every rank before any model or dataset is built: a missing file should stop the
    job in seconds with the exact name, not after the nodes are allocated and the dataset is mapped. Raises with all problems listed."""
    from data.segmentation import SEG_LOCAL_DEFAULT_DIR
    from data.segmentation_pack import pack_exists
    problems = []
    if "decoder" in stages:
        # the decoder phase reads the final CLIP text encoder and Prior from TEACHER_DIR; the student phase reads them too
        for prefix in ("clip_text", "prior"):
            if not glob.glob(os.path.join(HYPERPARAMS["TEACHER_DIR"], f"{prefix}_best_epoch_*")):
                problems.append(f"no {prefix}_best_epoch_* weights in TEACHER_DIR={HYPERPARAMS['TEACHER_DIR']}")
    sam3_alone = "student" in stages and HYPERPARAMS["STUDENT_ARMS"].replace(" ", "") == "sam3"
    if "student" in stages and "decoder" not in stages and not sam3_alone:
        decoder_dir = HYPERPARAMS["DECODER_DIR"] or HYPERPARAMS["CHECKPOINT_DIR"]
        if not glob.glob(os.path.join(decoder_dir, "sam_decoder_best_epoch_*")):
            problems.append(f"the student phase needs a finished decoder phase, but no sam_decoder_best_epoch_* is in {decoder_dir} (DECODER_DIR, else CHECKPOINT_DIR)")
        for prefix in ("clip_text", "prior"):
            if not glob.glob(os.path.join(HYPERPARAMS["TEACHER_DIR"], f"{prefix}_best_epoch_*")):
                problems.append(f"no {prefix}_best_epoch_* weights in TEACHER_DIR={HYPERPARAMS['TEACHER_DIR']}")
    if "student" in stages:
        try:
            arms = _student_arms()
        except ValueError as e:
            problems.append(str(e))
            arms = frozenset({"teacher", "student", "ablation"})
        if HYPERPARAMS["STUDENT_REJECTED_AS"] not in ("shared", "distill_only"):
            problems.append(f"STUDENT_REJECTED_AS must be 'shared' or 'distill_only' (got {HYPERPARAMS['STUDENT_REJECTED_AS']!r})")
        if "sam3" in arms:
            labels = HYPERPARAMS["STUDENT_SAM3_LABELS"]
            if not labels:
                problems.append("STUDENT_ARMS includes sam3: set STUDENT_SAM3_LABELS to the folder of SAM 3's masks (the output of data/sam3_label.sh)")
            elif not any(os.path.exists(os.path.join(d, "DONE")) for d in glob.glob(os.path.join(labels, "shard_*"))):
                problems.append(f"STUDENT_SAM3_LABELS={labels} holds no finished shard_*/ (no DONE marker): run data/sam3_label.sh first")
    if "student" in stages and HYPERPARAMS["STUDENT_REJECTED_DIR"]:
        if not pack_part_dirs(HYPERPARAMS["STUDENT_REJECTED_DIR"]):
            problems.append(f"STUDENT_REJECTED_DIR={HYPERPARAMS['STUDENT_REJECTED_DIR']} holds no shard_NN/pack/train.bin: build the distillation-only pack with data/rejected_pack.sh")
        if not 0 < HYPERPARAMS["STUDENT_REJECTED_FRACTION"] <= 1:
            problems.append(f"STUDENT_REJECTED_FRACTION must be in (0, 1], got {HYPERPARAMS['STUDENT_REJECTED_FRACTION']}")
    if not (pack_exists(SEG_LOCAL_DEFAULT_DIR, "train") and pack_exists(SEG_LOCAL_DEFAULT_DIR, "val")):
        problems.append(f"no packed dataset (pack/train.bin and pack/val.bin) under {SEG_LOCAL_DEFAULT_DIR}; build it with data/finalize_segmentation.sh "
                        f"(or point SEG_LOCAL_DIR at the right place)")
    if problems:
        raise FileNotFoundError("Segmentation phases cannot start:\n  - " + "\n  - ".join(problems))

def get_ddp_segmentation_datasets(val_size):
    # SEG_LOCAL_DEFAULT_DIR/SA1B_RAW_DIR/SAV_RAW_DIR all live on shared GPFS, so
    # unlike LAION (per-node local copies), only the global main process needs to
    # build the cached train/val json.gz files — every other rank just reads them
    # back once they exist. Without this gate, every rank on every node would race
    # to rebuild the dataset from the raw tars concurrently.
    #
    # Returns the raw records lists (not SegmentationDataset instances) -- callers
    # need two different views of the same split (a with_sam3_gt=False one for
    # train_SAM_decoder, which must never see SAM 3 ground truth, and a
    # with_sam3_gt=True one for train_student), and handing back the records lets
    # both views share the same in-memory data instead of each re-reading and
    # re-parsing the split file from disk.
    if is_main_process():
        seg_train_dataset = get_segmentation_dataset(split="train", val_size=val_size)
        seg_val_dataset = get_segmentation_dataset(split="val", val_size=val_size)
    if dist.is_initialized():
        dist.barrier()
    if not is_main_process():
        seg_train_dataset = get_segmentation_dataset(split="train", val_size=val_size)
        seg_val_dataset = get_segmentation_dataset(split="val", val_size=val_size)
    return seg_train_dataset.records, seg_val_dataset.records

def main(hf_token, wandb_key):
    setup_ddp()

    # wandb.login()'s failure modes aren't limited to wandb.errors.UsageError -- a
    # malformed/truncated key (the actual cause of an earlier crash here) raises a
    # plain ValueError from wandb's own key-validation code. Catching only
    # UsageError let that escape uncaught on rank 0: rank 0's process died while
    # every other rank was still waiting at a later collective, which surfaced as
    # 5 confusing "Connection reset by peer" NCCL errors instead of the one real
    # message. Catch broadly and use a broadcast so every rank learns the outcome
    # and exits together with the actual reason printed once.
    wandb_ok = True
    if is_main_process():
        try:
            wandb.login(key=wandb_key)
        except Exception as e:
            wandb_ok = False
            print(f"Failed to log in to W&B ({type(e).__name__}: {e}). Check "
                  f"WANDB_API_KEY in train.sh -- it must be the full ~40-character "
                  f"key from https://wandb.ai/authorize.")
    if dist.is_initialized():
        flag = torch.tensor([1 if wandb_ok else 0], dtype=torch.uint8,
                            device=_local_device())
        dist.broadcast(flag, src=0)
        wandb_ok = bool(flag.item())
    if not wandb_ok:
        if is_main_process():
            print("Aborting: W&B login failed on the main process.")
        if dist.is_initialized():
            dist.destroy_process_group()
        return

    if is_main_process():
        os.makedirs(HYPERPARAMS["CHECKPOINT_DIR"], exist_ok=True)
    dist.barrier()

    if is_main_process():
        # Not a bare wandb.init: with wandb 0.16.6 that raises "CommError: 'NoneType' object has no attribute 'get'" against the current W&B server
        # (job 4884921 died on it before training). wandb_safe goes online with the failing probe made null-safe, else offline, else disabled.
        run = wandb_safe.init_wandb(
            project=HYPERPARAMS["WANDB_PROJECT_NAME"],
            entity=HYPERPARAMS["WANDB_ENTITY_NAME"],
            config=HYPERPARAMS,
            **_wandb_run_identity()                    # a student-only job is its own, separately named run (CHANGES.md 7zzzf)
        )
    else:
        # Other processes get a mock run object that does nothing
        run = wandb.init(mode="disabled")

    # Determine start epochs for each phase by checking for existing checkpoints
    clip_text_start_weights, clip_text_start_epoch, clip_start_batch = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "clip_text")
    clip_img_start_weights, _, _ = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "clip_image")
    clip_wrapper_start_weights, _, _ = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "clip_wrapper")
    prior_start_weights, prior_start_epoch, prior_start_batch = get_latest_epoch_checkpoint(HYPERPARAMS['PRIOR_CHECKPOINT_DIR'], "prior")
    sam_decoder_start_weights, sam_decoder_start_epoch, sam_start_batch = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "sam_decoder")
    teacher_start_weights, _, _ = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "student_phase_teacher")
    student_start_weights, student_start_epoch, student_start_batch = get_latest_epoch_checkpoint(
        HYPERPARAMS['CHECKPOINT_DIR'], _student_progress_prefix() if "student" in _stages() else "student_phase_student")
    ablation_student_start_weights, _, _ = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "student_phase_student_ablation")
    sam3_student_start_weights, _, _ = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "student_phase_student_sam3")

    stages = _stages()
    need_clip = "clip" in stages and clip_text_start_epoch < HYPERPARAMS["CLIP_EPOCHS"]
    need_prior = "prior" in stages and prior_start_epoch < HYPERPARAMS["PRIOR_EPOCHS"]
    if "decoder" in stages or "student" in stages:
        if HYPERPARAMS["ENABLE_SEGMENTATION"]:
            _preflight_segmentation(stages)
    if need_clip or need_prior:
        laion_train_dataset, laion_val_dataset = get_ddp_laion_datasets(hf_token)
        if is_main_process():
            print(f"[LAION] Dataset ready: {len(laion_train_dataset)} train / "
                  f"{len(laion_val_dataset)} val samples")

        if need_clip:
            print0("Starting CLIP Training Phase")
            train_clip(train_dataset=laion_train_dataset,
                       val_dataset=laion_val_dataset,
                       text_start_weights=clip_text_start_weights,
                       img_start_weights=clip_img_start_weights,
                       wrapper_start_weights=clip_wrapper_start_weights,
                       start_epoch=clip_text_start_epoch,
                       start_batch=clip_start_batch,
                       run=run)
        else:
            print0("CLIP training already completed.")

        if need_prior:
            print0("Starting Prior Training Phase")
            train_prior(train_dataset=laion_train_dataset,
                        val_dataset=laion_val_dataset,
                        start_weights=prior_start_weights,
                        start_epoch=prior_start_epoch,
                        start_batch=prior_start_batch,
                        run=run)
        else:
            print0("Prior training already completed.")
    else:
        print0("CLIP and Prior: nothing to do in this job (finished earlier, or not in TRAIN_STAGES)")

    num_workers = 0 if device == 'mps' else HYPERPARAMS["SEG_NUM_WORKERS"]
    need_decoder = "decoder" in stages and sam_decoder_start_epoch < HYPERPARAMS["SAM_DECODER_EPOCHS"]
    need_student = "student" in stages and student_start_epoch < HYPERPARAMS["TEACHER_STUDENT_EPOCHS"]

    if HYPERPARAMS["ENABLE_SEGMENTATION"] and (need_decoder or need_student):
        print0("Initializing SA-1B/SA-V segmentation dataset...")
        seg_train_records, seg_val_records = get_ddp_segmentation_datasets(HYPERPARAMS["SEG_VAL_SIZE"])
        if is_main_process():
            print(f"[Segmentation] {len(seg_train_records)} train / {len(seg_val_records)} val samples")

        use_dist = dist.is_initialized()

        if need_decoder:
            print0("Starting SAM Decoder Training Phase")
            # with_sam3_gt=False: teacher-only training must never see SAM 3 ground
            # truth. Both views below share seg_train_records/seg_val_records by
            # reference (see get_ddp_segmentation_datasets) -- no extra disk I/O.
            seg_train_dataset = SegmentationDataset(split="train", preloaded_records=seg_train_records, with_sam3_gt=False)
            seg_val_dataset = SegmentationDataset(split="val", preloaded_records=seg_val_records, with_sam3_gt=False)
            train_sampler = ResumableDistributedSampler(seg_train_dataset, shuffle=True) if use_dist else None
            train_dataloader = DataLoader(seg_train_dataset,
                                      batch_size=HYPERPARAMS["DECODER_BATCH_SIZE"],
                                      shuffle=(train_sampler is None),
                                      sampler=train_sampler,
                                      num_workers=num_workers,
                                      collate_fn=SAM_adaptive_collate,
                                      pin_memory=True)

            val_sampler = DistributedSampler(seg_val_dataset, shuffle=False) if use_dist else None
            val_dataloader = DataLoader(seg_val_dataset,
                                    batch_size=HYPERPARAMS["DECODER_BATCH_SIZE"],
                                    shuffle=False,
                                    num_workers=num_workers,
                                    collate_fn=SAM_adaptive_collate,
                                    pin_memory=True,
                                    sampler=val_sampler)

            train_SAM_decoder(train_dataloader,
                              val_dataloader,
                              start_weights=sam_decoder_start_weights,
                              start_epoch=sam_decoder_start_epoch,
                              start_batch=sam_start_batch,
                              run=run)
        else:
            print0(_nothing_to_do("SAM Decoder", "decoder" in stages, sam_decoder_start_weights, sam_decoder_start_epoch, HYPERPARAMS["SAM_DECODER_EPOCHS"]))

        if need_student:
            print0("Starting Student Training Phase")
            # with_sam3_gt=True: this is the one phase allowed to see SAM 3 ground
            # truth, for the SAM3-distilled student.
            student_records, use_flags = seg_train_records, False
            if HYPERPARAMS["STUDENT_REJECTED_DIR"]:
                rej_dirs = pack_part_dirs(HYPERPARAMS["STUDENT_REJECTED_DIR"])
                frac = HYPERPARAMS["STUDENT_REJECTED_FRACTION"]
                stride = max(1, int(round(1.0 / frac)))
                student_records = ChainedRecords([seg_train_records] + [PackedRecords(d, "train") for d in rej_dirs], strides=[1] + [stride] * len(rej_dirs))
                use_flags = HYPERPARAMS["STUDENT_REJECTED_AS"] == "distill_only"
                n_rej = len(student_records) - len(seg_train_records)
                if use_flags:
                    print0(f"[Student data] {len(seg_train_records):,} main-pack entries + {n_rej:,} distillation-only entries from {len(rej_dirs)} parts of "
                           f"{HYPERPARAMS['STUDENT_REJECTED_DIR']} (every {stride}th): {len(student_records):,} in all; teacher-term scale on the distillation-only ones "
                           f"{HYPERPARAMS['STUDENT_REJECTED_KD_SCALE']:g}")
                else:
                    print0(f"[Student data] SHARED: {len(seg_train_records):,} main-pack entries + {n_rej:,} entries from {len(rej_dirs)} parts of {HYPERPARAMS['STUDENT_REJECTED_DIR']} "
                           f"(every {stride}th) = {len(student_records):,}; every model trained in this phase sees every one of them with its truth mask, and the models differ only in their loss")
            if "sam3" in _student_arms():
                from data.segmentation_pack import Sam3Overlay
                student_records = Sam3Overlay(student_records, HYPERPARAMS["STUDENT_SAM3_LABELS"], min_score=HYPERPARAMS["STUDENT_SAM3_MIN_SCORE"])
                has, usable = student_records.coverage()
                print0(f"[Student data] SAM 3 masks from {HYPERPARAMS['STUDENT_SAM3_LABELS']}: {student_records.n_label_shards} finished label shards; on a sample of the entries "
                       f"{100 * has:.1f}% have a SAM 3 label and {100 * usable:.1f}% a mask with score >= {HYPERPARAMS['STUDENT_SAM3_MIN_SCORE']:g}; the others train that student on the truth alone")
            seg_train_dataset_sam3 = SegmentationDataset(split="train", preloaded_records=student_records, with_sam3_gt=True, with_distill_flag=use_flags)
            seg_val_dataset_sam3 = SegmentationDataset(split="val", preloaded_records=seg_val_records, with_sam3_gt=True)
            train_sampler = ResumableDistributedSampler(seg_train_dataset_sam3, shuffle=True) if use_dist else None
            train_dataloader = DataLoader(seg_train_dataset_sam3,
                                      batch_size=HYPERPARAMS["STUDENT_BATCH_SIZE"],
                                      shuffle=(train_sampler is None),
                                      sampler=train_sampler,
                                      num_workers=num_workers,
                                      collate_fn=SAM_adaptive_collate_with_sam3_flag if use_flags else SAM_adaptive_collate_with_sam3,
                                      pin_memory=True)

            val_sampler = DistributedSampler(seg_val_dataset_sam3, shuffle=False) if use_dist else None
            val_dataloader = DataLoader(seg_val_dataset_sam3,
                                    batch_size=HYPERPARAMS["STUDENT_BATCH_SIZE"],
                                    shuffle=False,
                                    num_workers=num_workers,
                                    collate_fn=SAM_adaptive_collate_with_sam3,
                                    pin_memory=True,
                                    sampler=val_sampler)
            if _student_arms() == {"sam3"}:
                train_student_sam3_only(train_dataloader, val_dataloader, sam3_student_start_weights=sam3_student_start_weights,
                                        start_epoch=student_start_epoch, start_batch=student_start_batch, run=run)
            else:
                train_student(train_dataloader,
                              val_dataloader,
                              teacher_start_weights=teacher_start_weights,
                              student_start_weights=student_start_weights,
                              ablation_student_start_weights=ablation_student_start_weights,
                              sam3_student_start_weights=sam3_student_start_weights,
                              start_epoch=student_start_epoch,
                              start_batch=student_start_batch,
                              run=run)
        else:
            print0(_nothing_to_do("Student", "student" in stages, student_start_weights, student_start_epoch, HYPERPARAMS["TEACHER_STUDENT_EPOCHS"]))
    elif not HYPERPARAMS["ENABLE_SEGMENTATION"]:
        if is_main_process():
            print("Segmentation/SAM-decoder/student phases skipped: ENABLE_SEGMENTATION "
                  "is not set. The packed segmentation dataset has to exist first (see the README: "
                  "data pipeline); reaching that code without it would fail. Set env "
                  "ENABLE_SEGMENTATION=1 once it has been built (train_seg.sh sets it).")
    else:
        print0(_nothing_to_do("SAM Decoder", "decoder" in stages, sam_decoder_start_weights, sam_decoder_start_epoch, HYPERPARAMS["SAM_DECODER_EPOCHS"]))
        print0(_nothing_to_do("Student", "student" in stages, student_start_weights, student_start_epoch, HYPERPARAMS["TEACHER_STUDENT_EPOCHS"]))

    print0("All training phases completed")
    run.finish()

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

def _nothing_to_do(phase, requested, start_weights, start_epoch, epochs):
    """Why a phase is skipped, naming the checkpoint that makes it count as finished. (Jobs 4923343 / 4923344 ended with a bare 'already trained' and
    trained nothing, because CHECKPOINT_DIR held a finished checkpoint from an earlier smoke run.)"""
    if not requested:
        return f"{phase} phase: not requested in TRAIN_STAGES."
    return (f"{phase} phase: nothing to do. {start_weights or 'a checkpoint'} is already at epoch {start_epoch} of {epochs}, so it counts as finished. "
            f"To train it again use a new CHECKPOINT_DIR (this job's SAM_VARIANT is {os.environ.get('SAM_VARIANT', 'legacy')}; "
            f"the checkpoint holds whatever variant that earlier run trained).")


# ======== Main ========
if __name__ == "__main__":
    # Configure command line interface
    parser = argparse.ArgumentParser(description="Train pipeline for Zero-Shot Segmentation")
    # Both default to the environment (the launchers fill it from .secrets.env, see load_secrets.sh), so no key has to be written on a command line or in a script.
    parser.add_argument("--token", type=str, default=os.environ.get("HF_TOKEN"), help="Hugging Face API token (default: $HF_TOKEN; only a download fallback, the segmentation phases need none)")
    parser.add_argument("--wandb_key", type=str, default=os.environ.get("WANDB_API_KEY"), help="Weights & Biases API key (default: $WANDB_API_KEY; exactly 40 characters)")
    args = parser.parse_args()
    if not args.wandb_key:
        parser.error("no W&B key: pass --wandb_key or set WANDB_API_KEY (fill it in .secrets.env, which train.sh and train_seg.sh read)")
    
    torch.multiprocessing.freeze_support()
    torch.manual_seed(42)
    # Eval-mode no_grad forwards otherwise take nn.TransformerEncoder's inference
    # fast path, while training takes the standard path. Validation was the only
    # place producing non-finite outputs (train loss stayed finite the whole run),
    # so this asymmetry is the leading suspect; turning the fast path off makes
    # eval and train run the same math.
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)

    main(args.token, args.wandb_key)