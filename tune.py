# tune.py
#
# Sequential hyperparameter tuning for a 4-phase pipeline:
#   Phase 1 (clip)    — tunes from scratch
#   Phase 2 (prior)   — loads trained CLIP text encoder
#   Phase 3 (decoder) — loads trained CLIP text encoder + Prior
#   Phase 4 (student) — loads full trained teacher (CLIP + Prior + SAM w/ 3 epochs),
#                        warms up teacher, then tunes student hyperparameters
#
# Usage examples:
#   python tune.py --token HF_TOKEN --phase clip --trials 30
#   python tune.py --token HF_TOKEN --phase prior --trials 30 --txt_enc_layers 12
#   python tune.py --token HF_TOKEN --phase decoder --trials 30 \
#       --txt_enc_layers 12 --prior_layers 10
#   python tune.py --token HF_TOKEN --phase student --trials 30 \
#       --txt_enc_layers 12 --prior_layers 10 \
#       --sam_layers 8 --sam_memory 10 --teacher_warmup_epochs 3
#
# --- How this connects to train.py (read this before trusting a tuning result) ---
#
# Data: phase "clip"/"prior" now read LAION directly from data/build_laion_packed.py's
# packed dataset at LAION_LOCAL_DEFAULT_DIR (mmap'd, no download, --token not needed
# once pack/manifest.json exists there) instead of triggering a fresh HuggingFace
# download -- the old download path needed outbound internet access CCI's compute
# nodes don't have, so this phase could not actually run on the cluster before. val
# is the real, disjoint data/build_laion_packed.py val.jsonl.gz (the same one
# train.py uses), not a random split carved out of the tuning subset.
#
# LR scale: every lr trial.suggest_float here is a SINGLE-GPU rate (this script
# never touches torch.distributed). train.py's HYPERPARAMS instead treats its
# *_LR entries as base rates it multiplies by _DDP_WORLD_SIZE**_LR_SCALE_EXPONENT
# (see train.py) to account for DDP world size. A fresh best `lr` from here is the
# right value for that BASE (e.g. `sbatch --export=ALL,CLIP_LR=<best_lr> train.sh`
# to pin it exactly, bypassing scaling -- or update the literal default in
# train.py's HYPERPARAMS if you want it scaled by world size as before).
#
# What this script CANNOT tell you: it trains single-GPU, so it cannot reproduce
# train.py's DDP-scale training dynamics -- a real run collapsed (representation
# collapse: embeddings stopped discriminating any image/caption pair, confirmed via
# clip_sim_margin staying ~0) specifically once DDP world-size LR scaling pushed
# the rate far past what any single-GPU trial here would ever see. Re-tuning here
# gives you a trustworthy *base* rate and architecture size; still verify at actual
# DDP scale with a short sbatch smoke test (watching clip_sim_margin/clip_grad_norm/
# clip_logit_scale in train.py's own instrumentation) before a full run.
#
# Precision mismatch: phases "clip"/"prior" below train under torch.cuda.amp
# autocast + GradScaler (fp16); train.py's train_clip/train_prior run in plain
# fp32 (no autocast/GradScaler anywhere in that file). This is a genuine, currently
# unresolved mismatch -- a tuned LR/etc. that's stable under fp16's loss scaling
# is not guaranteed to be equally stable in train.py's fp32 loop, or vice versa.
# Neither side has been changed here; if results still look unstable in train.py
# after retuning, this mismatch is a next thing to look at.
#
# Checkpoint compatibility: --weights_dir defaults to "weights", the same
# directory train.py's HYPERPARAMS["CHECKPOINT_DIR"] writes to, and load_trained_*
# below now look for train.py's "{prefix}_best_epoch_..." naming (see
# prune_checkpoints() in train.py) first -- so a phase-2+ tuning run can pick up
# weights straight from an actual train.py run with no manual copying. Falls back
# to the legacy fixed filenames (txtEncWeights etc.) if present, for compatibility
# with an existing models/trained/ directory from before this change.

import torch
import gc
import os
import re
import glob
import shutil
import optuna
import argparse
import warnings
warnings.filterwarnings('ignore')
import json
from torch.utils.data import DataLoader
from models.clip_model import create_text_encoder, create_image_encoder, CLIPWrapper, clip_contrastive_loss
from models.prior_model import create_prior, PriorLoss
from models.SAM_model import iou_loss, create_SAM
from models.distill_model import create_Student
from data.custom400m import get_laion_dataset, adaptive_collate, LAION_LOCAL_DEFAULT_DIR
# StaticSA1BDataset/StaticSAVDataset (the old classes this used to import) were
# removed when data/segmentation.py was refactored to the pooled-and-cached
# SegmentationDataset design train.py itself uses -- get_segmentation_dataset is
# that replacement (see _get_sam_datasets below). This import used to break
# EVERY phase, including "clip"/"prior" which never touch SAM/segmentation at
# all, because it's a top-level import Python evaluates before __main__ runs.
from data.segmentation import (
    SAM_adaptive_collate, get_segmentation_dataset,
    SA1B_RAW_DIR, SAV_RAW_DIR, SEG_LOCAL_DEFAULT_DIR,
)

# Hardware Setup (Single Node)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Micro-Sweep Configurations. Override with env TUNE_EPOCHS/TUNE_TOTAL_SAMPLES/
# TUNE_VAL_RATIO -- a real run at the defaults below (2500 samples, 1 epoch) gave
# every "clip" trial only ~15-62 gradient steps (batch-size dependent), nowhere
# near enough for randomly-initialized encoders to develop any real signal:
# clip_sim_margin came back ~0 (collapsed/uninformative) for every trial tried,
# regardless of hyperparameters, so Optuna was left ranking trials by their
# batch size's ln(N) baseline alone rather than anything the trial actually
# learned. Raise TUNE_TOTAL_SAMPLES and/or TUNE_EPOCHS for a sweep whose results
# are actually trustworthy -- more steps per trial, which costs wall-clock (the
# tradeoff --trials also has, just along a different axis: more trials samples
# the hyperparameter space wider, more steps/trial samples the loss curve deep
# enough to tell trials apart at all).
TUNE_EPOCHS = int(os.environ.get("TUNE_EPOCHS", 1))
# Same gradient-clip bound train.py applies every step (env GRAD_CLIP_NORM), so a tuned
# learning rate is tuned under the clipping it will actually be trained with.
GRAD_CLIP_NORM = float(os.environ.get("GRAD_CLIP_NORM", 1.0))
TUNE_TOTAL_SAMPLES = int(os.environ.get("TUNE_TOTAL_SAMPLES", 2500))
MAX_TUNE_FRAMES = int(os.environ.get("MAX_TUNE_FRAMES", 8))
TUNE_VAL_RATIO = float(os.environ.get("TUNE_VAL_RATIO", 0.2))

# Legacy fixed weight filenames -- still used for tune.py's OWN trial-weight
# saves (save_trial_weights, below) and as a load_trained_* fallback for an
# existing models/trained/ directory predating the change below.
CLIP_TXT_FILENAME = "txtEncWeights"
CLIP_IMG_FILENAME = "imgEncWeights"
CLIP_WRAPPER_FILENAME = "CLIPWrapperWeights"
PRIOR_FILENAME = "PriorWeights"
SAM_FILENAME = "SAMWeights"

def _find_best_checkpoint(directory, prefix):
    """Locates the checkpoint train.py's prune_checkpoints() leaves for `prefix`
    (e.g. "clip_text", "prior") -- a dedicated "{prefix}_best_epoch_..." file,
    or its "{prefix}_epoch_..." (latest) file if no best-copy exists yet. Lets
    load_trained_* below pick up weights straight from a real train.py run in
    HYPERPARAMS["CHECKPOINT_DIR"] (default "weights") with no manual copying.
    Returns None if nothing matches (caller falls back to the legacy fixed
    filename)."""
    for pattern in (f"{prefix}_best_epoch_*", f"{prefix}_epoch_*"):
        matches = glob.glob(os.path.join(directory, pattern))
        if not matches:
            continue
        def _loss_of(path):
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)$", os.path.basename(path))
            return float(m.group(1)) if m else float("inf")
        return min(matches, key=_loss_of)
    return None

# ======================== Dataset Caching ========================
# Loaded once on first call, reused across all trials.

_laion_cache = {}
_sam_cache = {}
_decoder_frozen_cache = {}

PHASE_BATCH_SIZES = {
    "clip":    [32, 64, 128],
    "prior":   [16, 32, 64],
    "decoder": [1],
    "student": [1],
}

PHASE_MEM_BUDGET = {
    "clip":    2048,
    "prior":   1024,
    "decoder": 512,
    "student": 256,
}

def _get_laion_datasets(hf_token):
    """train: a TUNE_TOTAL_SAMPLES-record slice of the packed LAION corpus at
    LAION_LOCAL_DEFAULT_DIR (mmap'd, no download -- get_laion_dataset/LAIONDataset
    picks packed mode up automatically when pack/manifest.json is there, which is
    what data/build_laion_packed.py produces). val: the real held-out
    val.jsonl.gz, genuinely disjoint from every training record, not a random
    split of the tuning subset. hf_token is only actually needed as a download
    fallback if the packed dataset isn't present yet."""
    if 'train' not in _laion_cache:
        val_size = max(1, int(TUNE_TOTAL_SAMPLES * TUNE_VAL_RATIO))
        print(f"[Cache] Loading {TUNE_TOTAL_SAMPLES} LAION train / {val_size} val "
              f"samples from {LAION_LOCAL_DEFAULT_DIR} (one-time)...")
        _laion_cache['train'] = get_laion_dataset(
            split="train", data_dir=LAION_LOCAL_DEFAULT_DIR,
            hf_token=hf_token, total_samples=TUNE_TOTAL_SAMPLES,
        )
        _laion_cache['val'] = get_laion_dataset(
            split="val", data_dir=LAION_LOCAL_DEFAULT_DIR,
            hf_token=hf_token, val_size=val_size,
        )
        print(f"[Cache] {len(_laion_cache['train'])} train / "
              f"{len(_laion_cache['val'])} val samples ready")

    return _laion_cache['train'], _laion_cache['val']

def get_laion_loaders(hf_token, batch_size):
    train_dataset, val_dataset = _get_laion_datasets(hf_token)
    # drop_last on both: clip_contrastive_loss's baseline is ln(batch_size), so an
    # uneven last batch has a systematically different (lower-N) baseline that
    # would otherwise skew a per-batch-averaged loss regardless of model quality.
    train_loader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=adaptive_collate, shuffle=True, num_workers=4, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=adaptive_collate, shuffle=False, num_workers=4, drop_last=True)
    return train_loader, val_loader

# Records withheld from the combined SA-1B+SA-V pool for this micro-sweep's own
# val split (get_segmentation_dataset's val_size) -- roughly matches the old
# StaticSA1BDataset/StaticSAVDataset call's combined val_sample_count (250+60).
TUNE_SEG_VAL_SIZE = int(os.environ.get("TUNE_SEG_VAL_SIZE", 300))

def _get_sam_datasets():
    """SA-1B + SA-V pool via data/segmentation.py's current SegmentationDataset /
    get_segmentation_dataset -- the same data path train.py's own segmentation
    phase uses. This replaces a StaticSA1BDataset/StaticSAVDataset(file_list=...,
    cache_dir=..., local_tar_dir=...) call: those classes were removed when
    data/segmentation.py was refactored to the pooled-and-cached
    SegmentationDataset design (see that file's docstring) and no longer exist,
    which is why tune.py couldn't even be imported. SegmentationDataset builds
    <SEG_LOCAL_DIR>/train.json.gz + val.json.gz from SA1B_RAW_DIR/SAV_RAW_DIR
    (tar/tar.gz files) the first time it's called if no cached dump exists yet,
    same as train.py -- see data/segmentation.py for those env vars."""
    if 'train' not in _sam_cache:
        print(f"[Cache] Loading SA-1B/SA-V dataset (val_size={TUNE_SEG_VAL_SIZE}, one-time)...")
        _sam_cache['train'] = get_segmentation_dataset(split="train", val_size=TUNE_SEG_VAL_SIZE)
        _sam_cache['val'] = get_segmentation_dataset(split="val", val_size=TUNE_SEG_VAL_SIZE)
        print(f"[Cache] {len(_sam_cache['train'])} train / {len(_sam_cache['val'])} val samples")

        if len(_sam_cache['train']) == 0:
            print("[SAM] ERROR: Train dataset is empty!")
            print(f"  Check that SA1B_RAW_DIR ({SA1B_RAW_DIR}) and SAV_RAW_DIR "
                  f"({SAV_RAW_DIR}) each contain at least one non-empty tar/tar.gz "
                  f"file, or that the segmentation pipeline of data/ (see README) has already "
                  f"produced a cached dump under SEG_LOCAL_DIR ({SEG_LOCAL_DEFAULT_DIR}).")

    return _sam_cache['train'], _sam_cache['val']

def _random_slice(dataset, n, seed=42):
    """A fixed random n-record slice of a dataset. The packed segmentation dataset has millions of records; a trial that walked all of it
    (TUNE_EPOCHS passes) would never finish, so every decoder/student trial trains on TUNE_TOTAL_SAMPLES of them, the same ones each time."""
    import random
    if len(dataset) <= n:
        return dataset
    return torch.utils.data.Subset(dataset, sorted(random.Random(seed).sample(range(len(dataset)), n)))

def get_sam_loaders(batch_size):
    train_dataset, val_dataset = _get_sam_datasets()
    if len(train_dataset) == 0:
        raise ValueError(
            "[SAM] Training dataset is empty (0 samples). See the [SAM] ERROR "
            "message above for what to check."
        )
    train_dataset = _random_slice(train_dataset, TUNE_TOTAL_SAMPLES)
    val_dataset = _random_slice(val_dataset, max(1, int(TUNE_TOTAL_SAMPLES * TUNE_VAL_RATIO)))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=SAM_adaptive_collate, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=SAM_adaptive_collate, shuffle=False, num_workers=4)
    return train_loader, val_loader

# ======================== Helpers ========================

def gpu_cleanup():
    """Free GPU memory between trials to prevent fragmentation."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

# Base directory for saving trial weights
TUNE_CHECKPOINT_DIR = "weights/tune"

def save_trial_weights(phase, trial, val_loss, models_dict, extra_params=None):
    trial_dir = os.path.join(
        TUNE_CHECKPOINT_DIR, phase,
        f"trial_{trial.number:02d}_loss_{val_loss:.4f}"
    )
    os.makedirs(trial_dir, exist_ok=True)
    
    # Save each model's weights
    for filename, model in models_dict.items():
        if filename == "clip_wrapper":
            # CLIPWrapper has its own multi-file save
            model.store_weights(
                trial_dir, 
                CLIP_TXT_FILENAME, CLIP_IMG_FILENAME, CLIP_WRAPPER_FILENAME
            )
        elif hasattr(model, 'store_weights'):
            model.store_weights(trial_dir, filename)
        else:
            # Fallback: raw state_dict save
            torch.save(model.state_dict(), os.path.join(trial_dir, filename))
    
    # Save hyperparameters alongside weights
    params = dict(trial.params)
    params["val_loss"] = val_loss
    params["trial_number"] = trial.number
    if extra_params:
        params.update(extra_params)
    with open(os.path.join(trial_dir, "params.json"), 'w') as f:
        json.dump(params, f, indent=2)
    
    print(f"  [Save] Trial {trial.number} weights saved to {trial_dir} (val_loss={val_loss:.4f})")

def load_trained_encoders(args):
    txt_path = (_find_best_checkpoint(args.weights_dir, "clip_text")
               or os.path.join(args.weights_dir, CLIP_TXT_FILENAME))
    img_path = (_find_best_checkpoint(args.weights_dir, "clip_image")
               or os.path.join(args.weights_dir, CLIP_IMG_FILENAME))
    text_encoder = create_text_encoder(num_layers=args.txt_enc_layers).to(device)
    img_encoder = create_image_encoder(num_layers=args.img_enc_layers).to(device)
    if os.path.exists(txt_path) and os.path.exists(img_path):
        print(f"[Weights] Loading trained text encoder ({args.txt_enc_layers} layers) from {txt_path}")
        print(f"[Weights] Loading trained image encoder ({args.img_enc_layers} layers) from {img_path}")
        text_encoder.load_weights(txt_path)
        img_encoder.load_weights(img_path)
    else:
        print(f"[Weights] WARNING: Trained one or both encoder weights not found")
        print(f"  Using random initialization. Tuning results will approximate — retune after CLIP training for best accuracy.")
    text_encoder.eval()
    for p in text_encoder.parameters():
        p.requires_grad = False
    img_encoder.eval()
    for p in img_encoder.parameters():
        p.requires_grad = False
    # fp32, matching train.py. They used to be cast to fp16 here, which is the raw .half() path
    # that was removed from train.py as a suspected source of non-finite outputs.
    return text_encoder, img_encoder

def load_trained_text_encoder(args):
    txt_path = (_find_best_checkpoint(args.weights_dir, "clip_text")
               or os.path.join(args.weights_dir, CLIP_TXT_FILENAME))
    text_encoder = create_text_encoder(num_layers=args.txt_enc_layers).to(device)
    if os.path.exists(txt_path):
        print(f"[Weights] Loading trained text encoder ({args.txt_enc_layers} layers) from {txt_path}")
        text_encoder.load_weights(txt_path)
    else:
        print(f"[Weights] WARNING: Trained text encoder weights not found")
        print(f"  Using random initialization. Tuning results will approximate — retune after CLIP training for best accuracy.")
    text_encoder.eval()
    for p in text_encoder.parameters():
        p.requires_grad = False
    return text_encoder.half()

def load_trained_prior(args):
    prior_path = (_find_best_checkpoint(args.weights_dir, "prior")
                 or os.path.join(args.weights_dir, PRIOR_FILENAME))
    prior = create_prior(num_layers=args.prior_layers).to(device)
    if os.path.exists(prior_path):
        print(f"[Weights] Loading trained prior ({args.prior_layers} layers) from {prior_path}")
        prior.load_weights(prior_path)
    else:
        print(f"[Weights] WARNING: Trained prior not found at {prior_path}")
        print(f"  Using random initialization. Tuning results will approximate — retune after Prior training for best accuracy.")
    prior.eval()
    for p in prior.parameters():
        p.requires_grad = False
    return prior.half()

def load_trained_sam(args):
    # "sam_decoder" matches train.py's train_SAM_decoder (the standalone teacher
    # phase this corresponds to); the joint teacher+student phase saves under
    # "student_phase_teacher" instead, which isn't what a phase-4 tune trial
    # should bootstrap from.
    sam_path = (_find_best_checkpoint(args.weights_dir, "sam_decoder")
               or os.path.join(args.weights_dir, SAM_FILENAME))
    sam_decoder = create_SAM(max_memory_length=args.sam_memory, enc_num_layers=args.sam_enc_layers, dec_num_layers=args.sam_dec_layers).to(device)
    if os.path.exists(sam_path):
        print(f"[Weights] Loading trained SAM decoder ({args.sam_enc_layers} encoder layers, {args.sam_dec_layers} decoder layers, memory={args.sam_memory}) from {sam_path}")
        sam_decoder.load_weights(sam_path)
    else:
        print(f"[Weights] WARNING: Trained SAM decoder not found at {sam_path}")
        print(f"  Using random initialization. Tuning results will approximate — retune after SAM training for best accuracy.")
    return sam_decoder

# ======================== PHASE 1: CLIP ========================
def objective_clip(trial, hf_token):
    lr = trial.suggest_float("lr", 1e-6, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
    num_text_layers = trial.suggest_int("num_text_layers", 1, 24)
    num_image_layers = trial.suggest_int("num_image_layers", 1, 6)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)

    if batch_size * (num_text_layers + num_image_layers) > PHASE_MEM_BUDGET["clip"]:
        raise optuna.exceptions.TrialPruned()
    
    gpu_cleanup()
    scaler = torch.cuda.amp.GradScaler()
    train_loader, val_loader = get_laion_loaders(hf_token, batch_size)
    
    text_encoder = create_text_encoder(num_layers=num_text_layers).to(device)
    image_encoder = create_image_encoder(num_layers=num_image_layers).to(device)
    model = CLIPWrapper(text_encoder, image_encoder).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(TUNE_EPOCHS):
        model.train()
        for batch in train_loader:
            if batch is None: continue
            images, texts = batch
            images = images.to(device)
            texts = texts.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                text_features, image_features, logit_scale = model(texts, images)
                logits_per_image = logit_scale * image_features @ text_features.t()
                logits_per_text  = logit_scale * text_features  @ image_features.t()
                loss = clip_contrastive_loss(logits_per_image, logits_per_text)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
        model.eval()
        val_loss, iters = 0.0, 0
        margin_sum, margin_n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                if batch is None: continue
                images, texts = batch
                images = images.to(device)
                texts = texts.to(device)
                with torch.cuda.amp.autocast():
                    text_features, image_features, logit_scale = model(texts, images)
                    logits_per_image = logit_scale * image_features @ text_features.t()
                    logits_per_text  = logit_scale * text_features  @ image_features.t()
                    val_loss += clip_contrastive_loss(logits_per_image, logits_per_text).item()
                iters += 1
                # Collapse diagnostic (see train.py's clip_sim_margin): if the
                # embeddings collapse to a single point, diag and offdiag
                # similarity converge to the same value and margin -> 0 --
                # exactly what happened in a real DDP run of this model despite
                # a numerically low val loss. A trial can reach a low loss this
                # way without the model actually discriminating any pair, so
                # this is tracked and reported alongside loss, not folded into
                # it -- Optuna still optimizes val_loss here; check
                # clip_sim_margin in the printed/saved results before trusting
                # a "best" trial.
                sim_matrix = (logits_per_image.detach() / logit_scale).float()
                n = sim_matrix.size(0)
                if n > 1:
                    diag = sim_matrix.diagonal().mean()
                    offdiag = (sim_matrix.sum() - sim_matrix.diagonal().sum()) / (n * (n - 1))
                    margin_sum += (diag - offdiag).item()
                    margin_n += 1

        val_loss = val_loss / max(1, iters)
        avg_margin = margin_sum / max(1, margin_n)
        trial.report(val_loss, epoch)
        if trial.should_prune(): raise optuna.exceptions.TrialPruned()

    if abs(avg_margin) < 1e-3:
        print(f"  [WARNING] trial {trial.number}: clip_sim_margin={avg_margin:.6f} "
              f"(~0) -- embeddings likely collapsed despite val_loss={val_loss:.4f}. "
              f"A low loss here does not mean this trial actually learned anything.")

    save_trial_weights("clip", trial, val_loss, {"clip_wrapper": model},
                       extra_params={"clip_sim_margin": avg_margin})

    return val_loss

# ======================== PHASE 2: Prior ========================
# Depends on: trained CLIP text encoder (frozen).
def objective_prior(trial, hf_token, args):
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    num_layers = trial.suggest_int("num_layers", 1, 24)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    # AdamW decoupled decay (train.py default 0.01), so this range sits well above the old
    # L2 range of 1e-6..1e-2 that was searched under plain Adam.
    weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
    
    if batch_size * num_layers > PHASE_MEM_BUDGET["prior"]:
        raise optuna.exceptions.TrialPruned()

    gpu_cleanup()
    train_loader, val_loader = get_laion_loaders(hf_token, batch_size=batch_size)
    
    # Load trained text encoder from CLIP phase (frozen)
    text_encoder, teacher = load_trained_encoders(args)
    
    prior = create_prior(num_layers=num_layers).to(device)
    optimizer = torch.optim.AdamW(prior.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(TUNE_EPOCHS):
        prior.train()
        for batch in train_loader:
            if batch is None: continue
            images, texts = batch

            images = images.to(device)
            texts = texts.to(device)
            optimizer.zero_grad()

            # fp32 throughout, like train_prior (no autocast / GradScaler).
            with torch.no_grad():
                text_emb = text_encoder(texts).float()
                target_grid, _ = teacher(images)
                target_grid = target_grid.float()
            prior_grid = prior(text_emb)
            loss = PriorLoss(prior_grid, target_grid)
            if not torch.isfinite(loss):
                raise optuna.exceptions.TrialPruned()   # diverged: no point scoring it
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior.parameters(), max_norm=GRAD_CLIP_NORM)
            optimizer.step()
            
        prior.eval()
        val_loss, iters = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                if batch is None: continue
                images, texts = batch

                images = images.to(device)
                texts = texts.to(device)

                text_emb = text_encoder(texts).float()
                target_grid, _ = teacher(images)
                target_grid = target_grid.float()
                prior_grid = prior(text_emb)
                v_loss = PriorLoss(prior_grid, target_grid).item()
                if v_loss != v_loss or v_loss in (float("inf"), float("-inf")):
                    continue   # non-finite batch: leave it out, as train.py does
                val_loss += v_loss
                iters += 1

        if iters == 0:
            raise optuna.exceptions.TrialPruned()   # every validation batch was non-finite; 0/0 must not score as 0.0
        val_loss = val_loss / iters
        trial.report(val_loss, epoch)
        if trial.should_prune(): raise optuna.exceptions.TrialPruned()
        
    save_trial_weights("prior", trial, val_loss, {PRIOR_FILENAME: prior})

    return val_loss

# ======================== PHASE 3: SAM Decoder ========================
# Depends on: trained CLIP text encoder + Prior (both frozen).
def objective_decoder(trial, args):
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", PHASE_BATCH_SIZES["decoder"])
    max_memory_length = trial.suggest_int("Max Memory Length", 1, 3)
    enc_num_layers = trial.suggest_int("encoder num layers", 1, 4)
    dec_num_layers = trial.suggest_int("decoder num layers", 1, 4)
    
    if max_memory_length > 3:
        raise optuna.exceptions.TrialPruned()
    if batch_size > 4:
        raise optuna.exceptions.TrialPruned()

    gpu_cleanup()
    scaler = torch.cuda.amp.GradScaler()
    train_loader, val_loader = get_sam_loaders(batch_size)
    
    # Load trained components from previous phases (frozen)
    global _decoder_frozen_cache
    if 'text_encoder' not in _decoder_frozen_cache:
        _decoder_frozen_cache['text_encoder'] = load_trained_text_encoder(args)
        _decoder_frozen_cache['prior']        = load_trained_prior(args)
    text_encoder = _decoder_frozen_cache['text_encoder']
    prior = _decoder_frozen_cache['prior']
    
    # SAM decoder is what we're tuning — fresh init
    sam_decoder = create_SAM(max_memory_length=max_memory_length, 
                             enc_num_layers=enc_num_layers, 
                             dec_num_layers=dec_num_layers).to(device)

    class TeacherModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.text_encoder = text_encoder
            self.prior = prior
            self.sam_decoder = sam_decoder

        def forward_frame(self, frame, text_tokens, memory, t=0):
            with torch.no_grad():
                text_emb  = self.text_encoder(text_tokens)
                prior_emb = self.prior(text_emb)
            mask, new_memory = self.sam_decoder(frame, prior_emb, memory, t)
            return mask, new_memory
 
        def init_memory(self, B, device):
            return self.sam_decoder.init_memory(B, device)

    teacher = TeacherModel().to(device)

    optimizer = torch.optim.Adam(sam_decoder.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(TUNE_EPOCHS):
        sam_decoder.train()
        for batch in train_loader:
            if batch is None: continue
            images, masks, texts = batch
            optimizer.zero_grad()
            
            for img, mask, txt in zip(images, masks, texts):
                mask = mask.to(device).float()
                img = img.to(device)
                txt = txt.to(device)

                T = min(img.shape[1], MAX_TUNE_FRAMES)
                memory = teacher.init_memory(img.shape[0], device)

                for t in range(T):
                    with torch.cuda.amp.autocast():
                        pred_mask, new_memory = teacher.forward_frame(img[:, t], txt, memory, t)
                        loss = iou_loss(pred_mask, mask[:, t])
                    scaler.scale(loss).backward()
                    memory = new_memory.detach()
            scaler.step(optimizer)
            scaler.update()
            
        sam_decoder.eval()
        val_loss, iters = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                if batch is None: continue
                images, masks, texts = batch
                for img, mask, txt in zip(images, masks, texts):
                    mask = mask.to(device).float()
                    img = img.to(device)
                    txt = txt.to(device)

                    T = min(img.shape[1], MAX_TUNE_FRAMES)
                    memory = teacher.init_memory(img.shape[0], device)

                    for t in range(T):
                        with torch.cuda.amp.autocast():
                            pred_mask, memory = teacher.forward_frame(img[:, t], txt, memory, t)
                            val_loss += iou_loss(pred_mask, mask[:, t]).item()
                        iters += 1

        val_loss = val_loss / max(1, iters)
        trial.report(val_loss, epoch)
        if trial.should_prune(): raise optuna.exceptions.TrialPruned()

    save_trial_weights("decoder", trial, val_loss, {SAM_FILENAME: sam_decoder})
        
    return val_loss

# ======================== PHASE 4: Student (Co-Distillation) ========================
# Depends on: full trained teacher pipeline (CLIP + Prior + SAM with 3 epochs).
_student_frozen_cache = {}

def objective_student(trial, args):
    teacher_lr = trial.suggest_float("teacher_lr", 1e-5, 1e-2, log=True)
    student_lr = trial.suggest_float("student_lr", 1e-5, 1e-2, log=True)
    teacher_weight_decay = trial.suggest_float("teacher_weight_decay", 1e-6, 1e-2, log=True)
    student_weight_decay = trial.suggest_float("student_weight_decay", 1e-6, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", PHASE_BATCH_SIZES["student"])
    input_layers = trial.suggest_int("input layers", 1, 10)
    num_encoder_layers = trial.suggest_int("num_encoder_layers", 1, 8)
    num_decoder_layers = trial.suggest_int("num_decoder_layers", 1, 8)
    max_memory_length = trial.suggest_int("Max Memory Length", 1, 20)

    if batch_size * (input_layers + num_decoder_layers) > PHASE_MEM_BUDGET["student"]:
        raise optuna.exceptions.TrialPruned()

    gpu_cleanup()
    scaler_teacher = torch.cuda.amp.GradScaler()
    scaler_student = torch.cuda.amp.GradScaler()
    train_loader, val_loader = get_sam_loaders(batch_size)

    # Get cached components
    global _student_frozen_cache
    if 'text_encoder' not in _student_frozen_cache:
        _student_frozen_cache['text_encoder'] = load_trained_text_encoder(args)
        _student_frozen_cache['prior']        = load_trained_prior(args)
        _student_frozen_cache['decoder_state'] = {
            k: v.float()
            for k, v in load_trained_sam(args).state_dict().items()
        }
    text_encoder = _student_frozen_cache['text_encoder']
    prior        = _student_frozen_cache['prior']
 
    sam_decoder = create_SAM(
        max_memory_length=args.sam_memory,
        enc_num_layers=args.sam_enc_layers,
        dec_num_layers=args.sam_dec_layers,
    ).to(device)
    sam_decoder.load_state_dict(_student_frozen_cache['decoder_state'])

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
            mask, new_memory = self.sam_decoder(frame, prior_emb, memory, t)
            return mask, new_memory
 
        def init_memory(self, B, device):
            return self.sam_decoder.init_memory(B, device)

    teacher = TeacherModel().to(device)

    student = create_Student(
        text_transformer_layers=input_layers, 
        max_memory_length=max_memory_length,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers
    ).to(device)

    # Co-distillation: both the teacher SAM decoder and student train jointly
    optimizer_teacher = torch.optim.Adam(teacher.sam_decoder.parameters(), lr=teacher_lr, weight_decay=teacher_weight_decay)
    optimizer_student = torch.optim.Adam(student.parameters(), lr=student_lr, weight_decay=student_weight_decay)

    for epoch in range(TUNE_EPOCHS):
        teacher.sam_decoder.train()
        student.train()

        for _, batch in enumerate(train_loader):
            if batch is None: continue
            images, true_masks, texts = batch

            optimizer_teacher.zero_grad()
            optimizer_student.zero_grad()

            for img, mask, txt in zip(images, true_masks, texts):
                mask = mask.to(device).float()
                img = img.to(device)
                txt = txt.to(device)

                img.unsqueeze(2)
                mask.unsqueeze(2)

                # if len(img.shape) == 4:
                #     img.unsqueeze(1)
                #     mask.unsqueeze(1)

                T = img.shape[1]
                mem_t = teacher.init_memory(img.shape[0], device)
                mem_s = student.init_memory(img.shape[0], device)

                for t in range(T):
                    with torch.cuda.amp.autocast():
                        teacher_out, mem_t_new = teacher.forward_frame(img[:, t], txt, mem_t, t)
                        student_out, mem_s_new = student.forward(img[:, t], txt, mem_s, t)
                
                        with torch.no_grad():
                            teacher_out_for_student = teacher_out.detach()

                        teacher_loss = iou_loss(teacher_out, mask[:, t])
                        student_loss = student.compute_distill_loss(student_out, teacher_out_for_student, mask[:, t])
               
                    scaler_teacher.scale(teacher_loss).backward(retain_graph=True)
                    scaler_student.scale(student_loss).backward()
                    mem_t = mem_t_new.detach()
                    mem_s = mem_s_new.detach()
 
            scaler_teacher.step(optimizer_teacher)
            scaler_teacher.update()
            scaler_student.step(optimizer_student)
            scaler_student.update()

        teacher.sam_decoder.eval()
        student.eval()
        val_t_loss, val_s_loss, iters = 0.0, 0.0, 0
        with torch.no_grad():
            for v_batch in val_loader:
                if v_batch is None: continue
                v_images, v_true_masks, v_texts = v_batch
                for v_img, v_mask, v_txt in zip(v_images, v_true_masks, v_texts):
                    v_mask = v_mask.to(device).float()
                    v_img = v_img.to(device)
                    v_txt = v_txt.to(device)

                    # Bug fix: this loop previously used the train loop's
                    # leftover img/mask/txt/T (identical names, easy to miss)
                    # instead of v_img/v_mask/v_txt -- it was silently scoring
                    # the last training batch, never the actual val data.
                    T = v_img.shape[1]
                    mem_t = teacher.init_memory(v_img.shape[0], device)
                    mem_s = student.init_memory(v_img.shape[0], device)

                    for t in range(T):
                        with torch.cuda.amp.autocast():
                            teacher_out, mem_t = teacher.forward_frame(v_img[:, t], v_txt, mem_t, t)
                            student_out, mem_s = student.forward(v_img[:, t], v_txt, mem_s, t)

                            val_t_loss += iou_loss(teacher_out, v_mask[:, t]).item()
                            val_s_loss += student.compute_distill_loss(student_out, teacher_out, v_mask[:, t]).item()
                        iters += 1

        val_loss = (val_t_loss + val_s_loss) / max(1, iters)
        trial.report(val_loss, epoch)
        if trial.should_prune(): raise optuna.exceptions.TrialPruned()
    
    save_trial_weights("student", trial, val_loss, {
        "StudentWeights": student,
        SAM_FILENAME: sam_decoder,  # co-distilled teacher SAM
    })

    return val_loss

# ======================== Main ========================
if __name__ == "__main__":
    # Same as train.py: eval-mode forwards otherwise take the transformer inference fast path,
    # which training does not, and validation was the only place non-finite outputs appeared.
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)
    parser = argparse.ArgumentParser(description="Optuna hyperparameter tuning for sequential model pipeline")
    
    # Required
    parser.add_argument("--token", type=str, default=os.environ.get("HF_TOKEN"),
                        help="HuggingFace API token. Only actually needed as a download "
                             "fallback if the packed dataset at LAION_LOCAL_DEFAULT_DIR "
                             "(see README) isn't there yet.")
    parser.add_argument("--phase", type=str, choices=["clip", "prior", "decoder", "student"], required=True)
    parser.add_argument("--trials", type=int, default=30)
    
    # Weight loading (required for phases after clip). Defaults to the same
    # directory train.py's HYPERPARAMS["CHECKPOINT_DIR"] writes to, so a
    # phase-2+ tuning run picks up an actual train.py run's checkpoints with no
    # manual copying (see _find_best_checkpoint). Point this at
    # weights/tune/clip/trial_NN_loss_X instead to bootstrap from a specific
    # tune.py "clip" trial rather than a production train.py run.
    parser.add_argument("--weights_dir", type=str, default="weights",
                        help="Directory containing trained weights from previous phases")
    
    # Structural params from previous tuning results (must match saved weights).
    # img_enc_layers/sam_enc_layers/sam_dec_layers used to be missing here
    # entirely (load_trained_encoders/load_trained_sam referenced
    # args.img_enc_layers/args.sam_enc_layers/args.sam_dec_layers, and a stale
    # single --sam_layers stood in for what's actually two separate counts) --
    # every phase past "clip" hit an AttributeError the moment it tried to load
    # upstream weights. Defaults below match create_image_encoder/create_SAM's
    # own factory defaults (models/clip_model.py, models/SAM_model.py).
    parser.add_argument("--txt_enc_layers", type=int, default=19,
                        help="num_layers for the trained text encoder (from CLIP tuning best trial)")
    parser.add_argument("--img_enc_layers", type=int, default=5,
                        help="num_layers for the trained image encoder (from CLIP tuning best trial)")
    parser.add_argument("--prior_layers", type=int, default=12,
                        help="num_layers for the trained prior (from Prior tuning best trial)")
    parser.add_argument("--sam_enc_layers", type=int, default=1,
                        help="encoder num_layers for the trained SAM decoder (from Decoder tuning best trial)")
    parser.add_argument("--sam_dec_layers", type=int, default=4,
                        help="decoder num_layers for the trained SAM decoder (from Decoder tuning best trial)")
    parser.add_argument("--sam_memory", type=int, default=10,
                        help="max_memory_length for the trained SAM decoder (from Decoder tuning best trial)")
    
    # Student-specific. NOTE: accepted but currently unused -- objective_student
    # co-distills teacher+student jointly from the start, it doesn't implement a
    # separate teacher-only warmup phase despite this flag/the module docstring
    # describing one. Left in (harmless) rather than silently dropped, since
    # phase "student" needs SAM/segmentation data that doesn't exist yet anyway
    # (see ENABLE_SEGMENTATION in train.py) and isn't testable right now either
    # way -- flagging the gap here for whoever wires this phase up for real.
    parser.add_argument("--teacher_warmup_epochs", type=int, default=3,
                        help="Epochs to warm up teacher SAM decoder before student tuning. "
                             "Set to 0 if SAM weights already have sufficient training.")
    
    args = parser.parse_args()
    
    # Validate that weights exist for phases that need them
    if args.phase in ("prior", "decoder", "student"):
        os.makedirs(args.weights_dir, exist_ok=True)
        
        # Check which weights exist and warn about missing ones upfront -- same
        # _find_best_checkpoint lookup (with the legacy-filename fallback) that
        # load_trained_* actually uses, so this warning doesn't falsely claim
        # weights are missing when they're just under train.py's naming.
        required_weights = {}
        if args.phase in ("prior", "decoder", "student"):
            required_weights["Text encoder"] = (_find_best_checkpoint(args.weights_dir, "clip_text")
                                                or os.path.join(args.weights_dir, CLIP_TXT_FILENAME))
        if args.phase in ("decoder", "student"):
            required_weights["Prior"] = (_find_best_checkpoint(args.weights_dir, "prior")
                                         or os.path.join(args.weights_dir, PRIOR_FILENAME))
        if args.phase == "student":
            required_weights["SAM decoder"] = (_find_best_checkpoint(args.weights_dir, "sam_decoder")
                                               or os.path.join(args.weights_dir, SAM_FILENAME))

        missing = [name for name, path in required_weights.items() if not os.path.exists(path)]
        if missing:
            print(f"\n{'='*60}")
            print(f"  WARNING: Missing trained weights for phase '{args.phase}':")
            for name in missing:
                print(f"    - {name}: {required_weights[name]}")
            print(f"\n  Tuning will proceed with RANDOM initialization for these")
            print(f"  components. Results are approximate — consider retuning")
            print(f"  after full training for best accuracy.")
            print(f"{'='*60}\n")
    
    study = optuna.create_study(direction="minimize", pruner=optuna.pruners.MedianPruner())
    catch_errors = (torch.cuda.OutOfMemoryError, RuntimeError, ValueError)
    
    print(f"=== Starting Optuna Micro-Sweep for Phase: {args.phase.upper()} ===")
    if args.phase != "clip":
        print(f"  Loading pretrained weights from: {args.weights_dir}")
    
    if args.phase == "clip":
        study.optimize(lambda t: objective_clip(t, args.token), n_trials=args.trials, catch=catch_errors)
    elif args.phase == "prior":
        study.optimize(lambda t: objective_prior(t, args.token, args), n_trials=args.trials, catch=catch_errors)
    elif args.phase == "decoder":
        study.optimize(lambda t: objective_decoder(t, args), n_trials=args.trials, catch=catch_errors)
    elif args.phase == "student":
        study.optimize(lambda t: objective_student(t, args), n_trials=args.trials, catch=catch_errors)
        
    print(f"\nBest {args.phase} trial:")
    print(f"  Value (Validation Loss): {study.best_trial.value}")
    print("  Best Hyperparameters:")
    for key, value in study.best_trial.params.items():
        print(f"    {key}: {value}")
    
    best_dir = os.path.join(
        TUNE_CHECKPOINT_DIR, args.phase,
        f"trial_{study.best_trial.number:02d}_loss_{study.best_trial.value:.4f}"
    )
    if os.path.isdir(best_dir):
        print(f"  Best trial weights: {best_dir}")
    
    # Prune saved trial weights: save_trial_weights keeps every trial's weights
    # unconditionally (each is a full model checkpoint -- CLIP's is ~640MB across
    # its 3 files), so repeated sweeps for the same phase accumulate forever
    # (two sweeps run so far left 26 directories / ~15GB+ under weights/tune/clip
    # before this existed). Keep only the single best-by-loss directory
    # currently on disk for this phase, compared across this run's trials AND
    # any earlier run's leftovers -- not just this study's own best, in case an
    # earlier sweep already found something better.
    phase_dir = os.path.join(TUNE_CHECKPOINT_DIR, args.phase)
    if os.path.isdir(phase_dir):
        def _dir_loss(name):
            m = re.search(r"_loss_([0-9]+(?:\.[0-9]+)?)$", name)
            return float(m.group(1)) if m else float("inf")
        all_dirs = [d for d in os.listdir(phase_dir)
                   if os.path.isdir(os.path.join(phase_dir, d))]
        if all_dirs:
            keep = min(all_dirs, key=_dir_loss)
            removed = [d for d in all_dirs if d != keep]
            for d in removed:
                shutil.rmtree(os.path.join(phase_dir, d))
            print(f"\n  Kept best trial weights on disk: {keep}")
            if removed:
                print(f"  [Cleanup] Removed {len(removed)} other saved trial "
                      f"director{'y' if len(removed) == 1 else 'ies'} under "
                      f"{phase_dir} (each is a full checkpoint -- these don't "
                      f"get pruned automatically otherwise).")