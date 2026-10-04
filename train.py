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
import glob
import shutil
import wandb
import argparse
from torch.utils.data import DataLoader, DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from models.clip_model import create_text_encoder, create_image_encoder, CLIPWrapper, clip_contrastive_loss
from models.prior_model import create_prior, PriorLoss
from models.SAM_model import iou_loss, create_SAM
from models.distill_model import create_Student
from data.custom400m import adaptive_collate, get_laion_dataset, LAION_LOCAL_DEFAULT_DIR
from data.segmentation import (
    SAM_adaptive_collate, SAM_adaptive_collate_with_sam3,
    SegmentationDataset, get_segmentation_dataset,
)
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
    "SAM_DECODER_EPOCHS": 1,
    "TEACHER_STUDENT_EPOCHS": 2,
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
    "PRIOR_LR": float(os.environ.get("PRIOR_LR", 0.0008905949265036841 * _LR_SCALE)),
    "DECODER_LR": float(os.environ.get("DECODER_LR", 0.00016307606821852968 * _LR_SCALE)), # For SAM Decoder training
    "TEACHER_LR": float(os.environ.get("TEACHER_LR", 1.2712963218218995e-05 * _LR_SCALE)), # For teacher fine-tuning during student training
    "STUDENT_LR": float(os.environ.get("STUDENT_LR", 0.009247940248248328 * _LR_SCALE)),
    "CLIP_WEIGHT_DECAY": 0.0006845865809681968,
    "PRIOR_WEIGHT_DECAY":   3.0316183452561147e-06,
    "DECODER_WEIGHT_DECAY": 0.002503434387763064,
    "TEACHER_WEIGHT_DECAY": 0.004887852632767088,
    "STUDENT_WEIGHT_DECAY": 0.008092493298107342,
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
    "PRIOR_BATCH_SIZE": int(os.environ.get("PRIOR_BATCH_SIZE", 32)),
    "DECODER_BATCH_SIZE": 1,
    "STUDENT_BATCH_SIZE": 1,
    # Cap on LAION training records. 0 = use the entire corpus (the packed dataset
    # from data/build_laion_packed.py is mmap'd, so "all ~40M" costs no extra RAM).
    # A positive value truncates -- applied on a round-robin interleave across
    # shards, so a truncated set stays an even draw. Override with env
    # LAION_TOTAL_SAMPLES. Without a pack/ dir this instead caps the eager
    # train.jsonl.gz read and must be > 0 and <= the file's record count.
    "LAION_TOTAL_SAMPLES": int(os.environ.get("LAION_TOTAL_SAMPLES", 0)),
    "LAION_DOWNLOAD_WORKERS": 16,
    # Segmentation/SAM-decoder/student phases need SA-1B/SA-V (+ SAM-3 ground truth)
    # data that hasn't been generated yet -- leave this off until
    # data/populate_segmentation_dataset.py and data/generate_sam3_ground_truth.py
    # have actually been run, or main() will try to build/read a dataset that isn't
    # there. Override with env ENABLE_SEGMENTATION=1.
    "ENABLE_SEGMENTATION": os.environ.get("ENABLE_SEGMENTATION", "0") == "1",
    "SEG_VAL_SIZE": 2000,
    "SAVE_FREQ": 50,
    "CHECKPOINT_DIR": "weights",
    "WANDB_PROJECT_NAME": "Zero Shot Segmentation",
    "WANDB_ENTITY_NAME": "adityaasuratkal-rensselaer-polytechnic-institute"
}

def get_device():
    if torch.cuda.is_available():
        return 'cuda'
    elif torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'
device = get_device()

def setup_ddp():
    dist.init_process_group(
        backend="nccl",
        timeout=datetime.timedelta(hours=4)
    )
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

def is_main_process():
    return dist.get_rank() == 0

# ======== Helper Function for Checkpoints ========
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
            progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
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
    optimizer = torch.optim.Adam(clip_model.parameters(), lr=HYPERPARAMS["CLIP_LR"], weight_decay=HYPERPARAMS["CLIP_WEIGHT_DECAY"])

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
            # Applied every step (not just when logging) -- see HYPERPARAMS
            # comment. clip_grad_norm_ always returns the pre-clip norm, so this
            # doubles as the same diagnostic the old max_norm=1e10 call gave.
            grad_norm = torch.nn.utils.clip_grad_norm_(clip_model.parameters(), max_norm=HYPERPARAMS["GRAD_CLIP_NORM"])
            log_this_batch = batch_idx % 100 == 0 and is_main_process()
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
            print(f"Saved CLIP epoch {epoch+1}(Val Loss: {avg_val:.4f})")
    if is_main_process():
        print("CLIP training completed.")

# ======== Prior Training ========
def train_prior(train_dataset, val_dataset, start_weights, run: wandb, start_epoch = 0, start_batch = 0):
    if is_main_process():
        print("\n=== Training Prior ===")
    local_device = torch.device(f'cuda:{int(os.environ["LOCAL_RANK"])}') if "LOCAL_RANK" in os.environ else device

    text_encoder = create_text_encoder(num_layers=HYPERPARAMS["CLIP_TEXT_LAYERS"]).to(local_device)
    prior_teacher = create_image_encoder(num_layers=HYPERPARAMS["CLIP_IMAGE_LAYERS"]).to(local_device)
    
    best_clip_text_ckpt, _, _ = get_best_weights_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "clip_text")
    best_clip_image_ckpt, _, _ = get_best_weights_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "clip_image")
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

    prior_model = create_prior(num_layers=HYPERPARAMS["PRIOR_LAYERS"]).to(local_device)

    if start_epoch > 0 or start_batch > 0:
        # See the matching guard/comment in train_clip: start_epoch==0 with
        # start_batch>0 is still a real mid-epoch-0 checkpoint that must be loaded,
        # and a corrupt/truncated file (interrupted save) must not crash the run.
        if start_weights and os.path.exists(start_weights):
            try:
                prior_model.load_weights(start_weights)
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
    optimizer = torch.optim.Adam(prior.parameters(), lr=HYPERPARAMS["PRIOR_LR"], weight_decay=HYPERPARAMS["PRIOR_WEIGHT_DECAY"])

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
                text_emb = text_encoder(texts).float()
                target_grid, _ = prior_teacher(images)
                target_grid = target_grid.float()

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
                iters = 0
                with torch.no_grad():
                    for v_batch in val_loader:
                        if v_batch is None: continue

                        v_images, v_texts = v_batch

                        v_texts = v_texts.to(local_device)
                        v_images = v_images.to(local_device)

                        v_text_emb = text_encoder(v_texts).float()
                        v_target_grid, _ = prior_teacher(v_images)
                        v_target_grid = v_target_grid.float()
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

                        iters += 1

                avg_val = val_loss / iters if iters > 0 else 999.9
                run.log({"prior_val_loss": avg_val, "prior_epoch": epoch + 1, "prior_batch_idx": batch_idx})
                prior.module.store_weights(
                    HYPERPARAMS["CHECKPOINT_DIR"],
                    f"prior_epoch_{epoch+1}_batch_{batch_idx}_{avg_val:.4f}"
                )
                prune_checkpoints(HYPERPARAMS["CHECKPOINT_DIR"], "prior", os.path.join(
                    HYPERPARAMS["CHECKPOINT_DIR"],
                    f"prior_epoch_{epoch+1}_batch_{batch_idx}_{avg_val:.4f}"))
                print(f"Saved Prior partial epoch {epoch+1} batch {batch_idx} (Val Loss: {avg_val:.4f})")
                prior.train()

        if is_main_process():
            avg_epoch_loss = total_loss / max(1, len(train_loader) - batch_start)
            print(f"Prior Epoch {epoch+1} complete. Avg Loss: {avg_epoch_loss:.4f}, "
                  f"LR: {scheduler.get_last_lr()[0]:.2e}")
            prior.eval()
            val_loss = 0.0
            iters = 0
            with torch.no_grad():
                for v_batch in val_loader:
                    if v_batch is None: continue

                    v_images, v_texts = v_batch

                    v_texts = v_texts.to(local_device)
                    v_images = v_images.to(local_device)

                    v_text_emb = text_encoder(v_texts).float()
                    v_target_grid, _ = prior_teacher(v_images)
                    v_target_grid = v_target_grid.float()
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

                    iters += 1

            avg_val = val_loss / iters if iters > 0 else 999.9
            prior.module.store_weights(
                HYPERPARAMS["CHECKPOINT_DIR"],
                f"prior_epoch_{epoch+1}_complete_{avg_val:.4f}")
            prune_checkpoints(HYPERPARAMS["CHECKPOINT_DIR"], "prior", os.path.join(
                HYPERPARAMS["CHECKPOINT_DIR"], f"prior_epoch_{epoch+1}_complete_{avg_val:.4f}"))
            print(f"Saved Prior epoch {epoch+1} (Val Loss: {avg_val:.4f})")
    if is_main_process():
        print("Prior training completed.\n")

# ======== SAM Teacher Training ========
def train_SAM_decoder(train_dataloader, val_dataloader, start_weights, run: wandb, start_epoch = 0, start_batch = 0):
    if is_main_process():
        print("\n=== Training SAM Decoder (Teacher Component) ===")
    local_device = torch.device(f'cuda:{int(os.environ["LOCAL_RANK"])}') if "LOCAL_RANK" in os.environ else device

    text_encoder = create_text_encoder(num_layers=HYPERPARAMS["CLIP_TEXT_LAYERS"]).to(local_device)
    prior = create_prior(num_layers=HYPERPARAMS["PRIOR_LAYERS"]).to(local_device)
    sam_decoder = create_SAM().to(local_device)

    best_clip_text_ckpt, _, _ = get_best_weights_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "clip_text")
    if not best_clip_text_ckpt: raise FileNotFoundError("CLIP text checkpoint not found for SAM Decoder training.")
    if is_main_process():
        print(f"Text encoder weights: {best_clip_text_ckpt}")
    text_encoder.load_weights(best_clip_text_ckpt)

    best_prior_ckpt, _, _ = get_best_weights_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "prior")
    if not best_prior_ckpt: raise FileNotFoundError("Prior checkpoint not found for SAM Decoder training.")
    if is_main_process():
        print(f"Prior model weights: {best_prior_ckpt}")
    prior.load_weights(best_prior_ckpt)

    if start_epoch > 0:
        if os.path.exists(start_weights):
            sam_decoder.load_weights(start_weights)
        else:
            start_epoch = 0
            start_batch = 0

    sam_decoder = DDP(sam_decoder, device_ids=[int(os.environ["LOCAL_RANK"])])

    class TeacherModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.text_encoder = text_encoder
            self.prior = prior
            self.sam_decoder = sam_decoder

        def forward_frame(self, frame, text_tokens, memory, t=0):
            with torch.no_grad():
                text_emb  = self.text_encoder(text_tokens)
                prior_emb = self.prior(text_emb).float()
            mask, new_memory = self.sam_decoder.module.forward(frame, prior_emb, memory, t)
            return mask, new_memory
 
        def init_memory(self, B, device):
            return self.sam_decoder.module.init_memory(B, device)

    teacher = TeacherModel().to(local_device)

    # Kept in fp32 -- see the matching comment/reasoning in train_prior.
    for param in teacher.text_encoder.parameters(): param.requires_grad_(False)
    for param in teacher.prior.parameters(): param.requires_grad_(False)
    teacher.text_encoder.eval()
    teacher.prior.eval()
            
    optimizer_sam_decoder = torch.optim.Adam(teacher.sam_decoder.parameters(), lr=HYPERPARAMS["DECODER_LR"], weight_decay=HYPERPARAMS["DECODER_WEIGHT_DECAY"])

    estimated_total_steps = HYPERPARAMS["SAM_DECODER_EPOCHS"] * 2000
    scheduler = create_lr_warmup_cosine_scheduler(
        optimizer_sam_decoder, HYPERPARAMS["WARMUP_STEPS"], estimated_total_steps, HYPERPARAMS["MIN_LR_RATIO"]
    )
    if start_epoch > 0 or start_batch > 0:
        skip_steps = start_epoch * 2000 + start_batch
        for _ in range(skip_steps):
            scheduler.step()

    if dist.is_initialized():
        dist.barrier()
        if is_main_process():
            print("[Sync] All ranks ready. Starting SAM decoder training loop.")

    for epoch in range(start_epoch, HYPERPARAMS["SAM_DECODER_EPOCHS"]):
        teacher.sam_decoder.train()
        total_loss = 0.0
        batch_count = 0
        
        for batch_idx, batch in enumerate(train_dataloader):
            if epoch == start_epoch and batch_idx <= start_batch and start_batch > 0:
                print(f"Skipping batch {batch_idx}")
                continue
            if batch is None: continue

            images, true_masks, texts = batch
            current_batch_loss_sum = 0
            num_samples_in_batch = 0
            optimizer_sam_decoder.zero_grad()

            for img, mask, txt in zip(images, true_masks, texts):
                mask = mask.to(local_device).float()
                img = img.to(local_device)
                txt = txt.to(local_device)
                T = img.shape[1]
                memory = teacher.init_memory(img.shape[0], local_device)

                for t in range(T):
                    pred_mask, new_memory = teacher.forward_frame(img[:, t], txt, memory, t)
                    loss = iou_loss(pred_mask, mask[:, t])
                    loss.backward()
                    memory = new_memory.detach()
                
                    current_batch_loss_sum += loss.item()
                num_samples_in_batch += 1
        
            optimizer_sam_decoder.step()
            scheduler.step()

            avg_batch_item_loss = current_batch_loss_sum / max(1, num_samples_in_batch)
            total_loss += avg_batch_item_loss
            batch_count += 1

            if batch_idx % 100 == 0 and is_main_process():
                current_lr = scheduler.get_last_lr()[0]
                print(f"SAM Decoder Epoch {epoch+1}/{HYPERPARAMS['SAM_DECODER_EPOCHS']} | Batch {batch_idx} Avg Item Loss: {avg_batch_item_loss:.4f}")
                run.log({
                    "sam_decoder_batch_avg_item_loss": avg_batch_item_loss,
                    "sam_decoder_epoch": epoch + 1,
                    "sam_decoder_batch_idx": batch_idx,
                    "sam_decoder_lr": current_lr
                })

            if batch_idx > 0 and batch_idx % HYPERPARAMS["SAVE_FREQ"] == 0 and is_main_process():
                teacher.sam_decoder.eval()
                val_loss = 0.0
                num_val_samples = 0
                with torch.no_grad():
                    for v_batch in val_dataloader:
                        if v_batch is None: continue
                        v_images, v_true_masks, v_texts = v_batch

                        for v_img, v_mask, v_txt in zip(v_images, v_true_masks, v_texts):
                            v_mask = v_mask.to(local_device).float()
                            v_img = v_img.to(local_device)
                            v_txt = v_txt.to(local_device)

                            T = v_img.shape[1]
                            memory = teacher.init_memory(v_img.shape[0], local_device)

                            for t in range(T):
                                v_pred, memory = teacher.forward_frame(v_img[:, t], v_txt, memory, t)
                                val_loss += iou_loss(v_pred, v_mask[:,t]).item()
                            num_val_samples += 1
                        
                avg_val = val_loss / num_val_samples if num_val_samples > 0 else 999.9
                teacher.sam_decoder.module.store_weights(
                    HYPERPARAMS["CHECKPOINT_DIR"],
                    f"sam_decoder_epoch_{epoch+1}_batch_{batch_idx}_{avg_val:.4f}"
                )
                prune_checkpoints(HYPERPARAMS["CHECKPOINT_DIR"], "sam_decoder", os.path.join(
                    HYPERPARAMS["CHECKPOINT_DIR"],
                    f"sam_decoder_epoch_{epoch+1}_batch_{batch_idx}_{avg_val:.4f}"))
                print(f"Saved SAM Decoder partial epoch {epoch+1} batch {batch_idx} (Val Loss: {avg_val:.4f})")
                teacher.sam_decoder.train()
            
        if is_main_process():
            avg_epoch_loss = total_loss / batch_count if batch_count > 0 else 0
            print(f"SAM Decoder Epoch {epoch+1} Average Loss: {avg_epoch_loss:.4f}")
            teacher.sam_decoder.eval()
            val_loss = 0.0
            num_val_samples = 0
            with torch.no_grad():
                for v_batch in val_dataloader:
                    if v_batch is None: continue
                    v_images, v_true_masks, v_texts = v_batch

                    for v_img, v_mask, v_txt in zip(v_images, v_true_masks, v_texts):
                        v_mask = v_mask.to(local_device).float()
                        v_img = v_img.to(local_device)
                        v_txt = v_txt.to(local_device)

                        T = v_img.shape[1]
                        memory = teacher.init_memory(v_img.shape[0], local_device)

                        for t in range(T):
                            v_pred, memory = teacher.forward_frame(v_img[:, t], v_txt, memory, t)
                            val_loss += iou_loss(v_pred, v_mask[:,t]).item()

                        num_val_samples += 1
                        
            avg_val = val_loss / num_val_samples if num_val_samples > 0 else 999.9
            teacher.sam_decoder.module.store_weights(
                HYPERPARAMS["CHECKPOINT_DIR"],
                f"sam_decoder_epoch_{epoch+1}_complete_{avg_val:.4f}"
            )
            prune_checkpoints(HYPERPARAMS["CHECKPOINT_DIR"], "sam_decoder", os.path.join(
                HYPERPARAMS["CHECKPOINT_DIR"], f"sam_decoder_epoch_{epoch+1}_complete_{avg_val:.4f}"))
            print(f"Saved SAM Decoder epoch {epoch+1} (Val Loss: {avg_val:.4f})")
    if is_main_process():
        print("SAM Decoder training completed.\n")

# ======== SAM Student Training ========
def train_student(train_dataloader, val_dataloader, teacher_start_weights, student_start_weights,
                   ablation_student_start_weights, sam3_student_start_weights,
                   run:wandb, start_epoch = 0, start_batch = 0):
    if is_main_process():
        print("\n=== Training Student (with Teacher Fine-tuning) ===")
    local_device = torch.device(f'cuda:{int(os.environ["LOCAL_RANK"])}') if "LOCAL_RANK" in os.environ else device

    text_encoder = create_text_encoder(num_layers=HYPERPARAMS["CLIP_TEXT_LAYERS"]).to(local_device)
    prior = create_prior(num_layers=HYPERPARAMS["PRIOR_LAYERS"]).to(local_device)
    sam_decoder = create_SAM().to(local_device)

    best_clip_text_ckpt, _, _ = get_best_weights_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "clip_text")
    best_prior_ckpt, _, _ = get_best_weights_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "prior")
    best_sam_decoder_ckpt, _, _ = get_best_weights_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "sam_decoder")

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

    sam_decoder = DDP(sam_decoder, device_ids=[int(os.environ["LOCAL_RANK"])])

    class TeacherModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.text_encoder = text_encoder
            self.prior = prior
            self.sam_decoder = sam_decoder

        def forward_frame(self, frame, text_tokens, memory, t=0):
            with torch.no_grad():
                text_emb  = self.text_encoder(text_tokens)
                prior_emb = self.prior(text_emb).float()
            mask, new_memory = self.sam_decoder.module.forward(frame, prior_emb, memory, t)
            return mask, new_memory

        def init_memory(self, B, device):
            return self.sam_decoder.module.init_memory(B, device)

    teacher = TeacherModel().to(local_device)
    student = create_Student().to(local_device)
    # Ablation baseline: a completely separate student instance trained on the exact
    # same batches/frames as `student`, but with no teacher influence at all (no
    # distillation term, ground-truth supervision only) — for comparing against the
    # distilled student's performance.
    ablation_student = create_Student().to(local_device)
    # SAM3-distilled student: a third, separate student instance oriented toward a
    # frozen, external SAM 3 model instead of `teacher` (this repo's own, co-trained
    # SAM decoder). Uses the exact same loss shape as the codistillation `student`
    # (compute_distill_loss), just fed SAM 3's precomputed mask (from
    # data/generate_sam3_ground_truth.py, via the dataloader's 4th element) as the
    # "teacher" side instead of a live forward pass -- SAM 3 itself is never loaded
    # or run here, only its offline output is consumed. When a sample has no SAM 3
    # ground truth for the caption it was given (not yet generated, or no confident
    # match), the real ground-truth mask is used in its place, which makes that
    # term degenerate to plain supervised training for that one step.
    sam3_student = create_Student().to(local_device)

    if start_epoch > 0:
        if os.path.exists(student_start_weights):
            student.load_weights(student_start_weights)
            if os.path.exists(teacher_start_weights):
                teacher.sam_decoder.load_weights(teacher_start_weights)
            if os.path.exists(ablation_student_start_weights):
                ablation_student.load_weights(ablation_student_start_weights)
            if os.path.exists(sam3_student_start_weights):
                sam3_student.load_weights(sam3_student_start_weights)
        else:
            start_epoch = 0
            start_batch = 0

    student = DDP(student, device_ids=[int(os.environ["LOCAL_RANK"])])
    ablation_student = DDP(ablation_student, device_ids=[int(os.environ["LOCAL_RANK"])])
    sam3_student = DDP(sam3_student, device_ids=[int(os.environ["LOCAL_RANK"])])

    optimizer_teacher_finetune = torch.optim.Adam(teacher.sam_decoder.parameters(), lr=HYPERPARAMS["TEACHER_LR"], weight_decay=HYPERPARAMS["TEACHER_WEIGHT_DECAY"])
    optimizer_student = torch.optim.Adam(student.parameters(), lr=HYPERPARAMS["STUDENT_LR"], weight_decay=HYPERPARAMS["STUDENT_WEIGHT_DECAY"])
    # Same LR/weight decay/optimizer type as the distilled student — the only
    # intended difference between the two is the loss they're trained on.
    optimizer_ablation_student = torch.optim.Adam(ablation_student.parameters(), lr=HYPERPARAMS["STUDENT_LR"], weight_decay=HYPERPARAMS["STUDENT_WEIGHT_DECAY"])
    # Same again for the SAM3-distilled student — only the distillation target differs.
    optimizer_sam3_student = torch.optim.Adam(sam3_student.parameters(), lr=HYPERPARAMS["STUDENT_LR"], weight_decay=HYPERPARAMS["STUDENT_WEIGHT_DECAY"])

    estimated_total_steps = HYPERPARAMS["TEACHER_STUDENT_EPOCHS"] * 2000
    scheduler_teacher = create_lr_warmup_cosine_scheduler(
        optimizer_teacher_finetune, HYPERPARAMS["WARMUP_STEPS"], estimated_total_steps, HYPERPARAMS["MIN_LR_RATIO"]
    )
    scheduler_student = create_lr_warmup_cosine_scheduler(
        optimizer_student, HYPERPARAMS["WARMUP_STEPS"], estimated_total_steps, HYPERPARAMS["MIN_LR_RATIO"]
    )
    scheduler_ablation_student = create_lr_warmup_cosine_scheduler(
        optimizer_ablation_student, HYPERPARAMS["WARMUP_STEPS"], estimated_total_steps, HYPERPARAMS["MIN_LR_RATIO"]
    )
    scheduler_sam3_student = create_lr_warmup_cosine_scheduler(
        optimizer_sam3_student, HYPERPARAMS["WARMUP_STEPS"], estimated_total_steps, HYPERPARAMS["MIN_LR_RATIO"]
    )
    if start_epoch > 0 or start_batch > 0:
        skip_steps = start_epoch * 2000 + start_batch
        for _ in range(skip_steps):
            scheduler_teacher.step()
            scheduler_student.step()
            scheduler_ablation_student.step()
            scheduler_sam3_student.step()

    if dist.is_initialized():
        dist.barrier()
        if is_main_process():
            print("[Sync] All ranks ready. Starting joint training loop.")

    for epoch in range(start_epoch, HYPERPARAMS["TEACHER_STUDENT_EPOCHS"]):
        teacher.sam_decoder.train()
        student.train()
        ablation_student.train()
        sam3_student.train()

        total_teacher_loss = 0.0
        total_student_loss = 0.0
        total_ablation_loss = 0.0
        total_sam3_student_loss = 0.0
        batch_count = 0

        for batch_idx, batch in enumerate(train_dataloader):
            if epoch == start_epoch and batch_idx <= start_batch and start_batch > 0:
                print(f"Skipping batch {batch_idx}")
                continue
            if batch is None: continue

            images, true_masks, texts, sam3_masks = batch

            current_batch_teacher_loss_sum = 0
            current_batch_student_loss_sum = 0
            current_batch_ablation_loss_sum = 0
            current_batch_sam3_student_loss_sum = 0
            num_samples_in_batch = 0

            optimizer_teacher_finetune.zero_grad()
            optimizer_student.zero_grad()
            optimizer_ablation_student.zero_grad()
            optimizer_sam3_student.zero_grad()

            for img, mask, txt, sam3_mask in zip(images, true_masks, texts, sam3_masks):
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
                mem_3 = sam3_student.module.init_memory(img.shape[0], local_device)

                for t in range(T):
                    teacher_out, mem_t_new = teacher.forward_frame(img[:, t], txt, mem_t, t)
                    student_out, mem_s_new = student.forward(img[:, t], txt, mem_s, t)
                    ablation_out, mem_a_new = ablation_student.forward(img[:, t], txt, mem_a, t)
                    sam3_student_out, mem_3_new = sam3_student.forward(img[:, t], txt, mem_3, t)

                    with torch.no_grad():
                        teacher_out_for_student = teacher_out.detach()

                    teacher_loss = iou_loss(teacher_out, mask[:, t])
                    student_loss = student.module.compute_distill_loss(student_out, teacher_out_for_student, mask[:, t])
                    # No teacher influence whatsoever: ground-truth supervision only.
                    ablation_loss = iou_loss(ablation_out, mask[:, t])
                    sam3_teacher_target = sam3_target if sam3_target is not None else mask[:, t]
                    sam3_student_loss = sam3_student.module.compute_distill_loss(
                        sam3_student_out, sam3_teacher_target, mask[:, t]
                    )

                    teacher_loss.backward(retain_graph=True)
                    student_loss.backward()
                    ablation_loss.backward()
                    sam3_student_loss.backward()

                    current_batch_teacher_loss_sum += teacher_loss.item()
                    current_batch_student_loss_sum += student_loss.item()
                    current_batch_ablation_loss_sum += ablation_loss.item()
                    current_batch_sam3_student_loss_sum += sam3_student_loss.item()

                    mem_t = mem_t_new.detach()
                    mem_s = mem_s_new.detach()
                    mem_a = mem_a_new.detach()
                    mem_3 = mem_3_new.detach()
                num_samples_in_batch += 1

            optimizer_teacher_finetune.step()
            optimizer_student.step()
            optimizer_ablation_student.step()
            optimizer_sam3_student.step()
            scheduler_teacher.step()
            scheduler_student.step()
            scheduler_ablation_student.step()
            scheduler_sam3_student.step()

            batch_count += 1
            avg_batch_teacher_loss = current_batch_teacher_loss_sum / max(1, num_samples_in_batch)
            avg_batch_student_loss = current_batch_student_loss_sum / max(1, num_samples_in_batch)
            avg_batch_ablation_loss = current_batch_ablation_loss_sum / max(1, num_samples_in_batch)
            avg_batch_sam3_student_loss = current_batch_sam3_student_loss_sum / max(1, num_samples_in_batch)
            total_teacher_loss += avg_batch_teacher_loss
            total_student_loss += avg_batch_student_loss
            total_ablation_loss += avg_batch_ablation_loss
            total_sam3_student_loss += avg_batch_sam3_student_loss

            if batch_idx % 100 == 0 and is_main_process():
                t_lr = scheduler_teacher.get_last_lr()[0]
                s_lr = scheduler_student.get_last_lr()[0]
                a_lr = scheduler_ablation_student.get_last_lr()[0]
                sam3_lr = scheduler_sam3_student.get_last_lr()[0]
                print(f"Student Epoch {epoch+1}/{HYPERPARAMS['TEACHER_STUDENT_EPOCHS']} | Batch {batch_idx} | Teacher Loss: {avg_batch_teacher_loss:.4f}, Student Loss: {avg_batch_student_loss:.4f}, Ablation Loss: {avg_batch_ablation_loss:.4f}, SAM3-Distilled Loss: {avg_batch_sam3_student_loss:.4f}")
                run.log({
                    "student_phase_batch_teacher_loss": avg_batch_teacher_loss,
                    "student_phase_batch_student_loss": avg_batch_student_loss,
                    "student_phase_batch_ablation_loss": avg_batch_ablation_loss,
                    "student_phase_batch_sam3_student_loss": avg_batch_sam3_student_loss,
                    "student_phase_epoch": epoch + 1,
                    "student_phase_batch_idx": batch_idx,
                    "student_phase_teacher_lr": t_lr,
                    "student_phase_student_lr": s_lr,
                    "student_phase_ablation_lr": a_lr,
                    "student_phase_sam3_student_lr": sam3_lr
                })

            if batch_idx > 0 and batch_idx % HYPERPARAMS["SAVE_FREQ"] == 0 and is_main_process():
                teacher.sam_decoder.eval()
                student.eval()
                ablation_student.eval()
                sam3_student.eval()
                val_t_loss, val_s_loss, val_a_loss, val_3_loss = 0.0, 0.0, 0.0, 0.0
                num_val_samples = 0
                with torch.no_grad():
                    for v_batch in val_dataloader:
                        if v_batch is None: continue
                        v_images, v_true_masks, v_texts, v_sam3_masks = v_batch
                        for v_img, v_mask, v_txt, v_sam3_mask in zip(v_images, v_true_masks, v_texts, v_sam3_masks):
                            v_mask = v_mask.to(local_device).float()
                            v_img = v_img.to(local_device)
                            v_txt = v_txt.to(local_device)
                            v_sam3_target = v_sam3_mask.to(local_device).float().unsqueeze(0) if v_sam3_mask is not None else None

                            T = v_img.shape[1]
                            mem_t = teacher.init_memory(v_img.shape[0], local_device)
                            mem_s = student.module.init_memory(v_img.shape[0], local_device)
                            mem_a = ablation_student.module.init_memory(v_img.shape[0], local_device)
                            mem_3 = sam3_student.module.init_memory(v_img.shape[0], local_device)

                            for t in range(T):
                                teacher_out, mem_t = teacher.forward_frame(v_img[:, t], v_txt, mem_t, t)
                                student_out, mem_s = student.forward(v_img[:, t], v_txt, mem_s, t)
                                ablation_out, mem_a = ablation_student.forward(v_img[:, t], v_txt, mem_a, t)
                                sam3_student_out, mem_3 = sam3_student.forward(v_img[:, t], v_txt, mem_3, t)

                                val_t_loss += iou_loss(teacher_out, v_mask[:, t]).item()
                                val_s_loss += student.module.compute_distill_loss(student_out, teacher_out, v_mask[:, t]).item()
                                val_a_loss += iou_loss(ablation_out, v_mask[:, t]).item()
                                v_sam3_teacher_target = v_sam3_target if v_sam3_target is not None else v_mask[:, t]
                                val_3_loss += sam3_student.module.compute_distill_loss(
                                    sam3_student_out, v_sam3_teacher_target, v_mask[:, t]
                                ).item()

                            num_val_samples += 1

                avg_t_val = val_t_loss / num_val_samples if num_val_samples > 0 else 999.9
                avg_s_val = val_s_loss / num_val_samples if num_val_samples > 0 else 999.9
                avg_a_val = val_a_loss / num_val_samples if num_val_samples > 0 else 999.9
                avg_3_val = val_3_loss / num_val_samples if num_val_samples > 0 else 999.9

                teacher.sam_decoder.module.store_weights(
                    HYPERPARAMS["CHECKPOINT_DIR"],
                    f"student_phase_teacher_epoch_{epoch+1}_batch_{batch_idx}_{avg_t_val:.4f}")
                student.module.store_weights(
                    HYPERPARAMS["CHECKPOINT_DIR"],
                    f"student_phase_student_epoch_{epoch+1}_batch_{batch_idx}_{avg_s_val:.4f}")
                ablation_student.module.store_weights(
                    HYPERPARAMS["CHECKPOINT_DIR"],
                    f"student_phase_student_ablation_epoch_{epoch+1}_batch_{batch_idx}_{avg_a_val:.4f}")
                sam3_student.module.store_weights(
                    HYPERPARAMS["CHECKPOINT_DIR"],
                    f"student_phase_student_sam3_epoch_{epoch+1}_batch_{batch_idx}_{avg_3_val:.4f}")
                for _prefix, _fname in (
                    ("student_phase_teacher", f"student_phase_teacher_epoch_{epoch+1}_batch_{batch_idx}_{avg_t_val:.4f}"),
                    ("student_phase_student", f"student_phase_student_epoch_{epoch+1}_batch_{batch_idx}_{avg_s_val:.4f}"),
                    ("student_phase_student_ablation", f"student_phase_student_ablation_epoch_{epoch+1}_batch_{batch_idx}_{avg_a_val:.4f}"),
                    ("student_phase_student_sam3", f"student_phase_student_sam3_epoch_{epoch+1}_batch_{batch_idx}_{avg_3_val:.4f}"),
                ):
                    prune_checkpoints(HYPERPARAMS["CHECKPOINT_DIR"], _prefix,
                                      os.path.join(HYPERPARAMS["CHECKPOINT_DIR"], _fname))
                print(f"Saved Joint Phase partial epoch {epoch+1} batch {batch_idx}(Teacher Val Loss: {avg_t_val:.4f}, Student Val Loss: {avg_s_val:.4f}, Ablation Val Loss: {avg_a_val:.4f}, SAM3-Distilled Val Loss: {avg_3_val:.4f})")

                teacher.sam_decoder.train()
                student.train()
                ablation_student.train()
                sam3_student.train()

        if is_main_process():
            avg_epoch_teacher_loss = total_teacher_loss / batch_count if batch_count > 0 else 0
            avg_epoch_student_loss = total_student_loss / batch_count if batch_count > 0 else 0
            avg_epoch_ablation_loss = total_ablation_loss / batch_count if batch_count > 0 else 0
            avg_epoch_sam3_student_loss = total_sam3_student_loss / batch_count if batch_count > 0 else 0
            print(f"Student Epoch {epoch+1} Avg Losses - Teacher: {avg_epoch_teacher_loss:.4f}, Student: {avg_epoch_student_loss:.4f}, Ablation: {avg_epoch_ablation_loss:.4f}, SAM3-Distilled: {avg_epoch_sam3_student_loss:.4f}")
            teacher.sam_decoder.eval()
            student.eval()
            ablation_student.eval()
            sam3_student.eval()
            val_t_loss, val_s_loss, val_a_loss, val_3_loss = 0.0, 0.0, 0.0, 0.0
            num_val_samples = 0
            with torch.no_grad():
                for v_batch in val_dataloader:
                    if v_batch is None: continue
                    v_images, v_true_masks, v_texts, v_sam3_masks = v_batch
                    for v_img, v_mask, v_txt, v_sam3_mask in zip(v_images, v_true_masks, v_texts, v_sam3_masks):
                        v_mask = v_mask.to(local_device).float()
                        v_img = v_img.to(local_device)
                        v_txt = v_txt.to(local_device)
                        v_sam3_target = v_sam3_mask.to(local_device).float().unsqueeze(0) if v_sam3_mask is not None else None

                        T = v_img.shape[1]
                        mem_t = teacher.init_memory(v_img.shape[0], local_device)
                        mem_s = student.module.init_memory(v_img.shape[0], local_device)
                        mem_a = ablation_student.module.init_memory(v_img.shape[0], local_device)
                        mem_3 = sam3_student.module.init_memory(v_img.shape[0], local_device)

                        for t in range(T):
                            teacher_out, mem_t = teacher.forward_frame(v_img[:, t], v_txt, mem_t, t)
                            student_out, mem_s = student.forward(v_img[:, t], v_txt, mem_s, t)
                            ablation_out, mem_a = ablation_student.forward(v_img[:, t], v_txt, mem_a, t)
                            sam3_student_out, mem_3 = sam3_student.forward(v_img[:, t], v_txt, mem_3, t)

                            val_t_loss += iou_loss(teacher_out, v_mask[:, t]).item()
                            val_s_loss += student.module.compute_distill_loss(student_out, teacher_out, v_mask[:, t]).item()
                            val_a_loss += iou_loss(ablation_out, v_mask[:, t]).item()
                            v_sam3_teacher_target = v_sam3_target if v_sam3_target is not None else v_mask[:, t]
                            val_3_loss += sam3_student.module.compute_distill_loss(
                                sam3_student_out, v_sam3_teacher_target, v_mask[:, t]
                            ).item()

                        num_val_samples += 1

            avg_t_val = val_t_loss / num_val_samples if num_val_samples > 0 else 999.9
            avg_s_val = val_s_loss / num_val_samples if num_val_samples > 0 else 999.9
            avg_a_val = val_a_loss / num_val_samples if num_val_samples > 0 else 999.9
            avg_3_val = val_3_loss / num_val_samples if num_val_samples > 0 else 999.9
            teacher.sam_decoder.module.store_weights(
                HYPERPARAMS["CHECKPOINT_DIR"],
                f"student_phase_teacher_epoch_{epoch+1}_complete_{avg_t_val:.4f}")
            student.module.store_weights(
                HYPERPARAMS["CHECKPOINT_DIR"],
                f"student_phase_student_epoch_{epoch+1}_complete_{avg_s_val:.4f}")
            ablation_student.module.store_weights(
                HYPERPARAMS["CHECKPOINT_DIR"],
                f"student_phase_student_ablation_epoch_{epoch+1}_complete_{avg_a_val:.4f}")
            sam3_student.module.store_weights(
                HYPERPARAMS["CHECKPOINT_DIR"],
                f"student_phase_student_sam3_epoch_{epoch+1}_complete_{avg_3_val:.4f}")
            for _prefix, _fname in (
                ("student_phase_teacher", f"student_phase_teacher_epoch_{epoch+1}_complete_{avg_t_val:.4f}"),
                ("student_phase_student", f"student_phase_student_epoch_{epoch+1}_complete_{avg_s_val:.4f}"),
                ("student_phase_student_ablation", f"student_phase_student_ablation_epoch_{epoch+1}_complete_{avg_a_val:.4f}"),
                ("student_phase_student_sam3", f"student_phase_student_sam3_epoch_{epoch+1}_complete_{avg_3_val:.4f}"),
            ):
                prune_checkpoints(HYPERPARAMS["CHECKPOINT_DIR"], _prefix,
                                  os.path.join(HYPERPARAMS["CHECKPOINT_DIR"], _fname))
            print(f"Saved Joint Phase partial epoch {epoch+1} batch {batch_idx}(Teacher Val Loss: {avg_t_val:.4f}, Student Val Loss: {avg_s_val:.4f}, Ablation Val Loss: {avg_a_val:.4f}, SAM3-Distilled Val Loss: {avg_3_val:.4f})")
    if is_main_process():
        print("Student training completed.\n")

def _laion_train_done(train_path):
    # Packed mode (data/build_laion_packed.py) leaves no train.jsonl.gz -- its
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
                            device=torch.cuda.current_device())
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
        run = wandb.init(
            project=HYPERPARAMS["WANDB_PROJECT_NAME"],
            entity=HYPERPARAMS["WANDB_ENTITY_NAME"],
            config=HYPERPARAMS
        )
    else:
        # Other processes get a mock run object that does nothing
        run = wandb.init(mode="disabled")

    # Determine start epochs for each phase by checking for existing checkpoints
    clip_text_start_weights, clip_text_start_epoch, clip_start_batch = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "clip_text")
    clip_img_start_weights, _, _ = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "clip_image")
    clip_wrapper_start_weights, _, _ = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "clip_wrapper")
    prior_start_weights, prior_start_epoch, prior_start_batch = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "prior")
    sam_decoder_start_weights, sam_decoder_start_epoch, sam_start_batch = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "sam_decoder")
    teacher_start_weights, _, _ = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "student_phase_teacher")
    student_start_weights, student_start_epoch, student_start_batch = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "student_phase_student")
    ablation_student_start_weights, _, _ = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "student_phase_student_ablation")
    sam3_student_start_weights, _, _ = get_latest_epoch_checkpoint(HYPERPARAMS['CHECKPOINT_DIR'], "student_phase_student_sam3")

    if clip_text_start_epoch < HYPERPARAMS["CLIP_EPOCHS"] or prior_start_epoch < HYPERPARAMS["PRIOR_EPOCHS"]:
        laion_train_dataset, laion_val_dataset = get_ddp_laion_datasets(hf_token)
        if is_main_process():
            print(f"[LAION] Dataset ready: {len(laion_train_dataset)} train / "
                  f"{len(laion_val_dataset)} val samples")

        if clip_text_start_epoch < HYPERPARAMS["CLIP_EPOCHS"]:
            print("Starting CLIP Training Phase")
            train_clip(train_dataset=laion_train_dataset,
                       val_dataset=laion_val_dataset,
                       text_start_weights=clip_text_start_weights,
                       img_start_weights=clip_img_start_weights,
                       wrapper_start_weights=clip_wrapper_start_weights,
                       start_epoch=clip_text_start_epoch,
                       start_batch=clip_start_batch,
                       run=run)
        else:
            print("CLIP training already completed.")

        if prior_start_epoch < HYPERPARAMS["PRIOR_EPOCHS"]:
            print("Starting Prior Training Phase")
            train_prior(train_dataset=laion_train_dataset,
                        val_dataset=laion_val_dataset,
                        start_weights=prior_start_weights,
                        start_epoch=prior_start_epoch,
                        start_batch=prior_start_batch,
                        run=run)
        else:
            print("Prior training already completed.")
    else:
        print("CLIP and Prior already trained")

    num_workers = 0 if device == 'mps' else 4

    if HYPERPARAMS["ENABLE_SEGMENTATION"] and (sam_decoder_start_epoch < HYPERPARAMS["SAM_DECODER_EPOCHS"] or student_start_epoch < HYPERPARAMS["TEACHER_STUDENT_EPOCHS"]):
        print("Initializing SA-1B/SA-V segmentation dataset...")
        seg_train_records, seg_val_records = get_ddp_segmentation_datasets(HYPERPARAMS["SEG_VAL_SIZE"])
        if is_main_process():
            print(f"[Segmentation] {len(seg_train_records)} train / {len(seg_val_records)} val samples")

        use_dist = dist.is_initialized()

        if sam_decoder_start_epoch < HYPERPARAMS["SAM_DECODER_EPOCHS"]:
            print("Starting SAM Decoder Training Phase")
            # with_sam3_gt=False: teacher-only training must never see SAM 3 ground
            # truth. Both views below share seg_train_records/seg_val_records by
            # reference (see get_ddp_segmentation_datasets) -- no extra disk I/O.
            seg_train_dataset = SegmentationDataset(split="train", preloaded_records=seg_train_records, with_sam3_gt=False)
            seg_val_dataset = SegmentationDataset(split="val", preloaded_records=seg_val_records, with_sam3_gt=False)
            train_sampler = DistributedSampler(seg_train_dataset, shuffle=True) if use_dist else None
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
            print("SAM Decoder training already completed.")

        if student_start_epoch < HYPERPARAMS["TEACHER_STUDENT_EPOCHS"]:
            print("Starting Student Training Phase")
            # with_sam3_gt=True: this is the one phase allowed to see SAM 3 ground
            # truth, for the SAM3-distilled student.
            seg_train_dataset_sam3 = SegmentationDataset(split="train", preloaded_records=seg_train_records, with_sam3_gt=True)
            seg_val_dataset_sam3 = SegmentationDataset(split="val", preloaded_records=seg_val_records, with_sam3_gt=True)
            train_sampler = DistributedSampler(seg_train_dataset_sam3, shuffle=True) if use_dist else None
            train_dataloader = DataLoader(seg_train_dataset_sam3,
                                      batch_size=HYPERPARAMS["STUDENT_BATCH_SIZE"],
                                      shuffle=(train_sampler is None),
                                      sampler=train_sampler,
                                      num_workers=num_workers,
                                      collate_fn=SAM_adaptive_collate_with_sam3,
                                      pin_memory=True)

            val_sampler = DistributedSampler(seg_val_dataset_sam3, shuffle=False) if use_dist else None
            val_dataloader = DataLoader(seg_val_dataset_sam3,
                                    batch_size=HYPERPARAMS["STUDENT_BATCH_SIZE"],
                                    shuffle=False,
                                    num_workers=num_workers,
                                    collate_fn=SAM_adaptive_collate_with_sam3,
                                    pin_memory=True,
                                    sampler=val_sampler)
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
            print("Student training already completed.")
    elif not HYPERPARAMS["ENABLE_SEGMENTATION"]:
        if is_main_process():
            print("Segmentation/SAM-decoder/student phases skipped: ENABLE_SEGMENTATION "
                  "is not set. The SA-1B/SA-V/SAM-3 ground-truth dataset hasn't been "
                  "generated yet (see data/populate_segmentation_dataset.py and "
                  "data/generate_sam3_ground_truth.py) -- reaching that code without it "
                  "would fail. Set env ENABLE_SEGMENTATION=1 once it has been built.")
    else:
        print("SAM Decoder and Student already trained")

    print("All training phases completed")
    run.finish()

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

# ======== Main ========
if __name__ == "__main__":
    # Configure command line interface
    parser = argparse.ArgumentParser(description="Train pipeline for Zero-Shot Segmentation")
    parser.add_argument("--token", type=str, required=True, help="Hugging Face API token")
    parser.add_argument("--wandb_key", type=str, required=True, help="Weights & Biases API key")
    args = parser.parse_args()
    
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