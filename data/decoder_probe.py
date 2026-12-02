"""Probe the decoder's optimizer and design with short runs on the real data, judged by how well the masks are RANKED, not by the loss.

    python data/decoder_probe.py cache  --cache-dir <scratch>/probe_cache          # once: 64,000 training samples + the validation split, resized, with the Prior grids
    python data/decoder_probe.py run    --cache-dir ... --out-dir diagnostics/probe_x --worker 0 --workers 6
    python data/decoder_probe.py report --out-dir diagnostics/probe_x
    (data/decoder_probe.sh does all three, one job, six GPUs)

Why. Job 4919984 trained the decoder for 5.2 hours with torch.optim.Adam(lr=1.6e-4, weight_decay=0.0025). The loss stayed at about 1.18 from step 200 and every weight ended below 0.17
(CHANGES.md 7zw: that Adam adds the decay to the gradient, so any weight with a small loss-gradient is pulled to zero at about the learning rate per step). The 'best' checkpoint
(step 30,000) ranks masks at IoU 0.215 against 0.119 for a position prior, and nothing below 2% of the image. The loss cannot tell a good decoder from one that predicts the average
mask, so every setting here is judged on the validation split by 'ranked IoU' (the best k pixels by score, k = the true mask size), by size of mask, with a wrong text and no text as
controls, and by how far the weights shrank (the LayerNorm gains start at 1.0).

What is compared (data/decoder_probe.py CONFIGS; all see the same samples in the same order, the same initialisation seed, linear warm-up then cosine, gradient clipping at 1.0):
  legacy-*   the decoder of the first run (models/SAM_model.py VideoSAM) with the old recipe, with no decay, with decoupled AdamW, with a higher learning rate;
  grid-*     GridSAM: the 14 x 14 grid used directly, deeper, a learned upsampling head; with the old recipe (to see whether the design alone is enough), with AdamW at three learning
             rates, and a deeper one; grid28-*: the same on a 28 x 28 grid.
Everything is at 224 x 224 (the validation images are resized too), so the numbers are comparable with each other, and with the first run's best checkpoint evaluated the same way
(`ref-*` rows), but not exactly with the native-size numbers of diagnose_decoder.py.
Training uses fp16 autocast with a gradient scaler (all configurations alike) to keep the grid28 run affordable; evaluation is fp32.
"""
import argparse
import collections
import glob
import json
import math
import os
SCRATCH_ROOT = os.environ.get("SCRATCH") or os.path.join(os.environ.get("CLUSTER_HOME", ""), "scratch")   # the cluster home comes from .secrets.env (see README)
import queue
import sys
import threading
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

SIZE = 224                       # every image and mask is resized to this square (the Prior and the CLIP encoder work at 224 as well)
SEQ = 77
PRIOR_SHAPE = (196, 768)
AREA_BINS = (("tiny <2%", 0.0, 0.02), ("small 2-10%", 0.02, 0.10), ("medium 10-30%", 0.10, 0.30), ("large >30%", 0.30, 1.01))

# name -> settings. lr 1.63e-4 and wd 0.0025 are the values of the first run (HYPERPARAMS DECODER_LR / DECODER_WEIGHT_DECAY).
CONFIGS = collections.OrderedDict([
    ("legacy-adam-l2",       dict(variant="legacy", opt="adam", lr=1.63e-4, wd=0.0025, note="the recipe of job 4919984: does it collapse again?")),
    ("legacy-adam-nodecay",  dict(variant="legacy", opt="adam", lr=1.63e-4, wd=0.0, note="the same without any decay")),
    ("legacy-adamw",         dict(variant="legacy", opt="adamw", lr=3e-4, wd=0.01, note="decoupled decay on every tensor, as CLIP and the Prior use")),
    ("legacy-adamw-lr1e-3",  dict(variant="legacy", opt="adamw", lr=1e-3, wd=0.01, note="a higher learning rate")),
    ("grid-adam-l2",         dict(variant="grid", opt="adam", lr=1.63e-4, wd=0.0025, note="the new design with the old recipe")),
    ("grid-adamw",           dict(variant="grid", opt="adamw_grouped", lr=3e-4, wd=0.01, note="the new design, decoupled decay, none on norms/embeddings/queries")),
    ("grid-adamw-lr1e-3",    dict(variant="grid", opt="adamw_grouped", lr=1e-3, wd=0.01, note="higher learning rate")),
    ("grid-adamw-lr1e-4",    dict(variant="grid", opt="adamw_grouped", lr=1e-4, wd=0.01, note="lower learning rate")),
    ("grid-adamw-deep",      dict(variant="grid", opt="adamw_grouped", lr=3e-4, wd=0.01, enc=6, dec=6, note="6 + 6 layers")),
    ("grid28-adamw",         dict(variant="grid28", opt="adamw_grouped", lr=3e-4, wd=0.01, note="a 28 x 28 grid: finer masks, 4 times the tokens")),
])

# The CAPTION-NOISE suite (`--configs noise`, data/caption_noise_probe.sh): the best decoder configuration of the first probe (grid, AdamW, lr 1e-4) trained with a fraction `noise` of its
# training captions replaced by the caption of ANOTHER training sample (a wrong caption for that mask); validation always uses the true captions. Two seeds per level (the seed changes the
# initialisation, the order of the samples and which captions are replaced; at one seed the replaced captions of a lower level are a subset of a higher level's), so that a difference can be
# compared with the spread between seeds. noise 0, seed 42 is the same run as grid-adamw-lr1e-4 of the first probe (a check on the harness).
NOISE_LEVELS = (0.0, 0.05, 0.10, 0.20, 0.35, 0.50)
NOISE_SEEDS = (42, 43)
NOISE_CONFIGS = collections.OrderedDict(
    (f"noise-p{int(round(100 * lv)):02d}-s{k + 1}", dict(variant="grid", opt="adamw_grouped", lr=1e-4, wd=0.01, noise=lv, seed=sd, note=f"{int(round(100 * lv))}% of the training captions replaced by another sample's, seed {sd}"))
    for lv in NOISE_LEVELS for k, sd in enumerate(NOISE_SEEDS))

# The SCALING suite (`--configs scale`, data/decoder_scaling_probe.sh): is a SECOND EPOCH of the full decoder run (about 17 hours) worth it? The decoder run saw 7.08 million samples once. This probe
# has 64,000 unique cached samples, so more steps means repeating them, and the two effects have to be told apart:
#   steps series  the best configuration of the first probe (grid, AdamW, lr 1e-4) at 6,000 / 12,000 / 24,000 steps on all 64,000 samples (3 / 6 / 12 passes over them): what more compute buys
#   data series   6,000 steps on 32,000 / 16,000 / 8,000 of the samples (6 / 12 / 24 passes): what repeating costs at equal compute (compare with 64,000 unique = 3 passes)
#   extras        lr 3e-4 at 24,000 steps (does the best rate move with the horizon?) and the 28 x 28 grid at lr 1e-4 (the job-4923716 decoder's design, never probed at that rate)
# The schedule is warm-up (300 steps) then cosine over the run, as everywhere in this file; two seeds per point (not for the extras).
def _scale(**kw):
    base = dict(variant="grid", opt="adamw_grouped", lr=1e-4, wd=0.01, steps=6000, seed=42)
    base.update(kw)
    return base


SCALE_CONFIGS = collections.OrderedDict([
    ("scale-s24k-s1", _scale(steps=24000, note="24,000 steps on all 64,000 samples (12 passes), seed 42")),
    ("scale-s24k-s2", _scale(steps=24000, seed=43, note="24,000 steps (12 passes), seed 43")),
    ("scale-s24k-lr3e-4", _scale(steps=24000, lr=3e-4, note="24,000 steps at lr 3e-4: does the best rate move with the horizon?")),
    ("scale-grid28-lr1e-4", _scale(variant="grid28", note="the 28 x 28 grid at lr 1e-4, 6,000 steps (the first probe tried it only at 3e-4)")),
    ("scale-s12k-s1", _scale(steps=12000, note="12,000 steps (6 passes), seed 42")),
    ("scale-s12k-s2", _scale(steps=12000, seed=43, note="12,000 steps (6 passes), seed 43")),
    ("scale-u8k-s1", _scale(unique=8000, note="6,000 steps on 8,000 unique samples (24 passes), seed 42")),
    ("scale-u8k-s2", _scale(unique=8000, seed=43, note="6,000 steps on 8,000 unique samples (24 passes), seed 43")),
    ("scale-u16k-s1", _scale(unique=16000, note="6,000 steps on 16,000 unique samples (12 passes), seed 42")),
    ("scale-u16k-s2", _scale(unique=16000, seed=43, note="6,000 steps on 16,000 unique samples (12 passes), seed 43")),
    ("scale-u32k-s1", _scale(unique=32000, note="6,000 steps on 32,000 unique samples (6 passes), seed 42")),
    ("scale-u32k-s2", _scale(unique=32000, seed=43, note="6,000 steps on 32,000 unique samples (6 passes), seed 43")),
    ("scale-s6k-s1", _scale(note="6,000 steps on all 64,000 samples (3 passes), seed 42: the reference point")),
    ("scale-s6k-s2", _scale(seed=43, note="6,000 steps (3 passes), seed 43")),
])
ALL_CONFIGS = collections.OrderedDict(list(CONFIGS.items()) + list(NOISE_CONFIGS.items()) + list(SCALE_CONFIGS.items()))


# ----------------------------------------------------------------------------------------------------------------------- the cache
def cache_files(d, split):
    return {k: os.path.join(d, f"{split}_{k}.npy") for k in ("img", "mask", "tok", "prior")}


_WORKER = {}


def _load_one(job):
    """(split, index, seg_dir) -> (index, uint8 image [S,S,3], uint8 mask [S,S], int64 tokens [77]) or None for a record that is not a single image."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    split, i, seg_dir = job
    torch.set_num_threads(1)
    if split not in _WORKER:
        from data.segmentation import SegmentationDataset
        _WORKER[split] = SegmentationDataset(split=split, data_dir=seg_dir, with_sam3_gt=False)
    try:
        item = _WORKER[split][i]
    except Exception as e:                                       # noqa: BLE001 -- a bad record costs one sample
        print(f"[cache] {split} {i}: {type(e).__name__}: {e}", flush=True)
        return None
    img, mask, tokens = item[0], item[1], item[2]
    if img.shape[1] != 1:
        return None
    x = F.interpolate(img[0].float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True).clamp(0, 255).round().to(torch.uint8)      # [1,3,S,S]
    m = F.interpolate(mask.float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True) > 0.5                                     # mask is [1,1,H,W] -> [1,1,S,S]
    return i, x[0].permute(1, 2, 0).numpy(), m[0, 0].numpy().astype(np.uint8), tokens.reshape(-1)[:SEQ].numpy().astype(np.int64)


def cmd_cache(args):
    import numpy as np
    import torch
    from data.diagnose_decoder import LAYERS, best_checkpoint
    from data.segmentation import SegmentationDataset
    from models.clip_model import create_text_encoder
    from models.prior_model import create_prior
    os.makedirs(args.cache_dir, exist_ok=True)
    meta_path = os.path.join(args.cache_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    plan = {"train": args.n_train, "val": args.n_val}
    for split, want in plan.items():
        if meta.get(split, {}).get("n_ok") is not None and meta[split].get("wanted") == want:
            print(f"[cache] {split}: images and tokens already built ({meta[split]['n_ok']} samples){'' if meta[split].get('prior_done') else '; the Prior grids are still to do'}", flush=True)
            continue
        ds = SegmentationDataset(split=split, data_dir=args.seg_dir, with_sam3_gt=False)
        total = len(ds)
        n = min(want, total)
        indices = [int(round(k * (total - 1) / max(n - 1, 1))) for k in range(n)] if n < total else list(range(total))      # spread over the whole pack, i.e. over every shard
        files = cache_files(args.cache_dir, split)
        arrays = {"img": np.lib.format.open_memmap(files["img"], mode="w+", dtype=np.uint8, shape=(n, SIZE, SIZE, 3)),
                  "mask": np.lib.format.open_memmap(files["mask"], mode="w+", dtype=np.uint8, shape=(n, SIZE, SIZE)),
                  "tok": np.lib.format.open_memmap(files["tok"], mode="w+", dtype=np.int64, shape=(n, SEQ))}
        t0, ok = time.time(), 0
        jobs = [(split, i, args.seg_dir) for i in indices]
        if args.workers > 1:
            import multiprocessing as mp
            pool = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn").Pool(args.workers)
            results = pool.imap(_load_one, jobs, chunksize=32)
        else:
            pool, results = None, map(_load_one, jobs)
        for r in results:
            if r is None:
                continue
            _, im, mk, tk = r
            arrays["img"][ok], arrays["mask"][ok], arrays["tok"][ok] = im, mk, tk
            ok += 1
            if ok % 5000 == 0:
                print(f"[cache] {split}: {ok}/{n} ({ok / (time.time() - t0):.0f}/s)", flush=True)
        if pool:
            pool.close()
            pool.join()
        for a in arrays.values():
            a.flush()
        meta[split] = {"n_ok": ok, "wanted": want, "total_in_pack": total, "indices": [indices[0], indices[-1]], "prior_done": False, "seconds": round(time.time() - t0)}
        json.dump(meta, open(meta_path, "w"), indent=1)
        print(f"[cache] {split}: {ok} samples in {time.time() - t0:.0f} s", flush=True)

    # the Prior's grid for every caption: the frozen text encoder and Prior run once here, not in every step of every configuration
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    todo = [s for s in plan if not meta[s].get("prior_done")]
    if todo:
        text_encoder = create_text_encoder(num_layers=LAYERS["clip_text"]).to(device).eval()
        prior = create_prior(num_layers=LAYERS["prior"], dropout=LAYERS["prior_dropout"]).to(device).eval()
        text_ckpt, prior_ckpt = best_checkpoint(args.teacher_dir, "clip_text"), best_checkpoint(args.teacher_dir, "prior")
        if not text_ckpt or not prior_ckpt:
            sys.exit(f"CLIP text / Prior checkpoints not found in {args.teacher_dir}")
        text_encoder.load_weights(text_ckpt)
        prior.load_weights(prior_ckpt)
        print(f"[cache] text encoder {text_ckpt}\n[cache] prior {prior_ckpt}", flush=True)
        for split in todo:
            files = cache_files(args.cache_dir, split)
            n = meta[split]["n_ok"]
            tok = np.load(files["tok"], mmap_mode="r")[:n]                  # the arrays are allocated for the samples wanted; only the first n_ok rows hold one
            out = np.lib.format.open_memmap(files["prior"], mode="w+", dtype=np.float16, shape=(n,) + PRIOR_SHAPE)
            t0 = time.time()
            with torch.no_grad():
                for a in range(0, n, 128):
                    batch = torch.from_numpy(np.ascontiguousarray(tok[a:a + 128])).to(device)
                    out[a:a + 128] = prior(text_encoder(batch)).float().cpu().numpy().astype(np.float16)
                    if (a // 128) % 100 == 0:
                        print(f"[cache] prior grids {split}: {min(a + 128, n)}/{n} ({time.time() - t0:.0f} s)", flush=True)
            out.flush()
            meta[split]["prior_done"] = True
            meta[split]["prior_text_ckpt"], meta[split]["prior_ckpt"] = text_ckpt, prior_ckpt
            json.dump(meta, open(meta_path, "w"), indent=1)
    print(f"[cache] done: {args.cache_dir}", flush=True)


class Data:
    """The memory-mapped cache of one split. batch(indices) -> (images [B,3,S,S] in 0..1, masks [B,S,S], priors [B,196,768]) on the device."""

    def __init__(self, cache_dir, split, device):
        import numpy as np
        files = cache_files(cache_dir, split)
        meta = json.load(open(os.path.join(cache_dir, "meta.json")))[split]
        self.n = meta["n_ok"]
        self.img = np.load(files["img"], mmap_mode="r")
        self.mask = np.load(files["mask"], mmap_mode="r")
        self.prior = np.load(files["prior"], mmap_mode="r")
        self.device = device

    def batch_cpu(self, idx):
        import numpy as np
        idx = np.sort(np.asarray(idx))
        return np.ascontiguousarray(self.img[idx]), np.ascontiguousarray(self.mask[idx]), np.ascontiguousarray(self.prior[idx])

    def to_device(self, arrays):
        import torch
        img, mask, prior = arrays
        d = self.device
        return (torch.from_numpy(img).to(d, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0), torch.from_numpy(mask).to(d, non_blocking=True).float(),
                torch.from_numpy(prior).to(d, non_blocking=True).float())


# ------------------------------------------------------------------------------------------------------------------- measurements
def ranked_iou_batch(logits, mask):
    """Per-sample ranked IoU, hard IoU at 0, and mask fraction for [B,H,W] tensors. Ranked: the k best pixels by score, k = the true mask size (nan for an empty or a full mask)."""
    import torch
    B = logits.shape[0]
    flat, gt = logits.reshape(B, -1), (mask.reshape(B, -1) > 0.5)
    k = gt.sum(dim=1)
    rank = flat.argsort(dim=1, descending=True).argsort(dim=1)
    sel = rank < k.unsqueeze(1)
    inter, union = (sel & gt).sum(dim=1).float(), (sel | gt).sum(dim=1).float()
    ranked = torch.where((k > 0) & (k < gt.shape[1]), inter / union.clamp(min=1), torch.full_like(inter, float("nan")))
    pred = flat > 0
    hard = torch.where(union > 0, (pred & gt).sum(dim=1).float() / (pred | gt).sum(dim=1).clamp(min=1).float(), torch.full_like(inter, float("nan")))
    return ranked, hard, gt.float().mean(dim=1)


def evaluate(model, data, bs=100, wrong_text=False, no_text=False):
    """Validation metrics in fp32, eval mode. loss = the training loss (1 - soft IoU + BCE) over the samples whose output is finite."""
    import torch
    from models.SAM_model import iou_loss
    model.eval()
    ranked, hard, frac, loss_sum, loss_n, bad = [], [], [], 0.0, 0, 0
    with torch.no_grad():
        for a in range(0, data.n, bs):
            img, mask, prior = data.to_device(data.batch_cpu(range(a, min(a + bs, data.n))))
            if wrong_text:
                prior = prior.roll(1, dims=0)
            if no_text:
                prior = torch.zeros_like(prior)
            logits = model(img, prior, model.init_memory(img.shape[0], img.device), 0)[0]
            finite = torch.isfinite(logits).flatten(1).all(dim=1)
            bad += int((~finite).sum())
            if finite.any():
                loss_sum += iou_loss(logits[finite], mask[finite]).item() * int(finite.sum())
                loss_n += int(finite.sum())
                r, h, f = ranked_iou_batch(logits[finite], mask[finite])
                ranked.append(r), hard.append(h), frac.append(f)
    model.train()
    mean = lambda xs: float(xs[~torch.isnan(xs)].mean()) if len(xs) and bool((~torch.isnan(xs)).any()) else float("nan")      # noqa: E731
    r, h, f = (torch.cat(x) if x else torch.zeros(0) for x in (ranked, hard, frac))
    by_size = {}
    for name, lo, hi in AREA_BINS:
        sel = (f >= lo) & (f < hi)
        if bool(sel.any()):
            by_size[name] = mean(r[sel])
    return {"loss": loss_sum / loss_n if loss_n else float("nan"), "iou_at_0": mean(h), "ranked_iou": mean(r), "ranked_by_size": by_size, "nonfinite": bad, "n": data.n}


def weight_stats(model):
    """How far the weights shrank. LayerNorm gains start at 1.0; a healthy run keeps them near it."""
    import torch
    gains = [p.detach() for n, p in model.named_parameters() if p.ndim == 1 and "norm" in n and n.endswith("weight")]
    mats = [p.detach() for n, p in model.named_parameters() if p.ndim >= 2]
    allp = list(model.named_parameters())
    return {"norm_gain_min": min(float(g.min()) for g in gains) if gains else None, "norm_gain_mean": float(torch.cat([g.flatten() for g in gains]).mean()) if gains else None,
            "norm_gain_max": max(float(g.max()) for g in gains) if gains else None,
            "mean_abs_matrices": float(torch.cat([m.flatten().abs() for m in mats]).mean()), "max_abs_overall": max(float(p.detach().abs().max()) for _, p in allp),
            "gains_collapsed": sum(1 for g in gains if float(g.max()) < 0.5), "gain_tensors": len(gains)}


# ------------------------------------------------------------------------------------------------------------------------ training
def build_model(cfg, args):
    import models.SAM_model as M
    if cfg["variant"] == "legacy":
        return M.create_SAM(variant="legacy")
    grid = 14 if cfg["variant"] == "grid" else 28
    dim = args.grid_dim
    return M.GridSAM(embed_dim=dim, grid=grid, enc_layers=cfg.get("enc", args.grid_layers or 4), dec_layers=cfg.get("dec", args.grid_layers or 4), num_heads=max(4, dim // 64))


def corrupt_captions(prior, p, rng):
    """Replaces the caption (the Prior's grid) of each sample, with probability p, by that of another sample of the batch: a wrong caption for the mask. The draws are made whatever p is, so the
    stream is the same for every level of one seed and a lower level corrupts a subset of what a higher level corrupts."""
    import numpy as np
    import torch
    B = prior.shape[0]
    u, shift = rng.rand(B), rng.randint(1, max(B, 2), size=B)
    idx = np.where(u < p, (np.arange(B) + shift) % B, np.arange(B))
    return prior[torch.from_numpy(idx).to(prior.device)]


def train_config(name, cfg, train, val, args, device):
    import torch
    import models.SAM_model as M
    from torch.optim.lr_scheduler import LambdaLR
    seed, noise = cfg.get("seed", args.seed), cfg.get("noise", 0.0)
    torch.manual_seed(seed)
    model = build_model(cfg, args).to(device).train()
    opt = M.make_optimizer(model, cfg["lr"], cfg["wd"], cfg["opt"])
    steps = max(10, int(cfg.get("steps", args.steps) * args.step_scale)) if cfg.get("steps") else args.steps
    warm = min(args.warmup, max(1, steps // 10))
    sched = LambdaLR(opt, lambda s: (s / max(1, warm)) if s < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, steps - warm)))))
    use_amp = args.amp and device.startswith("cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    eval_at = sorted({s for s in list(args.eval_at) + ([8000, 12000, 18000] if steps > 6000 else []) if s < steps} | {steps})
    import numpy as np
    unique = cfg.get("unique")
    pool = np.arange(train.n)[::max(1, train.n // unique)][:unique] if unique else np.arange(train.n)        # a subset keeps the spread over the whole pack (the cache rows are spread over it)
    print(f"[{name}] {cfg['variant']} {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, {cfg['opt']} lr {cfg['lr']:g} wd {cfg['wd']:g}, {steps} steps x batch {args.batch}"
          f"{', fp16 autocast' if use_amp else ''}{f', {100 * noise:.0f}% of the captions replaced' if noise else ''}; {len(pool)} unique samples, {steps * args.batch / len(pool):.1f} passes; seed {seed}; evaluating at {eval_at}", flush=True)

    # the samples are the same for every configuration: same seed, same order. A thread reads and stacks the next batches while the GPU works.
    rng = np.random.RandomState(seed)
    nrng = np.random.RandomState(seed + 1000)               # which captions are replaced, and by whose (drawn every step, so the levels of one seed are nested)
    order = np.concatenate([rng.permutation(pool) for _ in range(math.ceil(steps * args.batch / len(pool)))])
    q = queue.Queue(maxsize=6)

    def producer():
        for s in range(steps):
            q.put(train.batch_cpu(order[s * args.batch:(s + 1) * args.batch]))
        q.put(None)

    threading.Thread(target=producer, daemon=True).start()
    result = {"name": name, "cfg": cfg, "steps": steps, "batch": args.batch, "evals": [], "skipped": 0, "diverged": False, "amp": use_amp, "seed": seed, "noise": noise, "unique": int(len(pool)), "passes": round(steps * args.batch / len(pool), 1)}
    losses, t0, step = [], time.time(), 0
    while True:
        arrays = q.get()
        if arrays is None:
            break
        img, mask, prior = train.to_device(arrays)
        if noise > 0:
            prior = corrupt_captions(prior, noise, nrng)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(img, prior, model.init_memory(img.shape[0], device), 0)[0]
        loss = M.iou_loss(logits.float(), mask)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        if torch.isfinite(gnorm):
            scaler.step(opt)
        else:
            result["skipped"] += 1
        scaler.update()
        sched.step()
        step += 1
        lv = loss.item()
        if math.isfinite(lv):
            losses.append(lv)
        if not math.isfinite(lv):
            result["bad_streak"] = result.get("bad_streak", 0) + 1
            if result["bad_streak"] >= 50:
                result["diverged"] = True
                print(f"[{name}] step {step}: 50 non-finite losses in a row; stopping this configuration", flush=True)
                break
        else:
            result["bad_streak"] = 0
        if step in eval_at:
            ev = evaluate(model, val)
            ev.update(step=step, train_loss=sum(losses[-200:]) / max(1, len(losses[-200:])), seconds=round(time.time() - t0))
            result["evals"].append(ev)
            print(f"[{name}] step {step}: train loss {ev['train_loss']:.3f} | val loss {ev['loss']:.3f} IoU@0 {ev['iou_at_0']:.3f} ranked IoU {ev['ranked_iou']:.3f} "
                  f"({ev['seconds']} s; non-finite {ev['nonfinite']}, skipped steps {result['skipped']})", flush=True)
    result["seconds"] = round(time.time() - t0)
    result["weights"] = weight_stats(model)
    if not result["diverged"]:
        result["wrong_text"] = evaluate(model, val, wrong_text=True)
        result["no_text"] = evaluate(model, val, no_text=True)
    if args.save_weights:
        model.store_weights(args.out_dir, f"probe_{name}")
    print(f"[{name}] done in {result['seconds']} s; norm gains {result['weights']['norm_gain_min']:.3f}..{result['weights']['norm_gain_max']:.3f}; "
          f"ranked IoU with a wrong text {result.get('wrong_text', {}).get('ranked_iou', float('nan')):.3f}, with no text {result.get('no_text', {}).get('ranked_iou', float('nan')):.3f}", flush=True)
    return result


def reference_rows(args, val, device):
    """The first run's decoders evaluated by the same protocol (224 x 224), so that the probe's numbers can be read against what is already known."""
    from data.diagnose_decoder import find_decoders
    import models.SAM_model as M
    import torch
    rows = []
    for label, path in (("ref-job4919984-best-step30000", (find_decoders(args.checkpoint_dir) or (None, None))[1]), ("ref-untrained-legacy", None)):
        torch.manual_seed(args.seed)
        model = M.create_SAM(variant="legacy").to(device)
        if path:
            model.load_weights(path)
        elif label != "ref-untrained-legacy":
            continue
        ev = evaluate(model, val)
        ev["weights"] = weight_stats(model)
        wt, nt = evaluate(model, val, wrong_text=True), evaluate(model, val, no_text=True)
        rows.append({"name": label, "reference": True, "checkpoint": path, "evals": [dict(ev, step=0)], "final_eval": ev, "wrong_text": wt, "no_text": nt, "weights": ev["weights"], "cfg": {"variant": "legacy"}})
        print(f"[{label}] ranked IoU {ev['ranked_iou']:.3f} (wrong text {wt['ranked_iou']:.3f}, no text {nt['ranked_iou']:.3f}), loss {ev['loss']:.3f}, norm gains {ev['weights']['norm_gain_min']:.3f}..{ev['weights']['norm_gain_max']:.3f}", flush=True)
    return rows


def cmd_run(args):
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    names = list(CONFIGS) if args.configs in ("all", None) else list(NOISE_CONFIGS) if args.configs == "noise" else list(SCALE_CONFIGS) if args.configs == "scale" else [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [n for n in names if n not in ALL_CONFIGS]
    if unknown:
        sys.exit(f"unknown configuration(s) {unknown}; known: {list(ALL_CONFIGS)}")
    mine = names[args.worker::args.workers]
    train, val = Data(args.cache_dir, "train", device), Data(args.cache_dir, "val", device)
    print(f"worker {args.worker}/{args.workers} on {device}: {mine}; {train.n} training and {val.n} validation samples", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    if args.worker == 0 and not args.no_reference:
        rows += reference_rows(args, val, device)
    for r in rows:
        json.dump(r, open(os.path.join(args.out_dir, f"{r['name']}.json"), "w"), indent=1)
    for name in mine:
        res = train_config(name, ALL_CONFIGS[name], train, val, args, device)
        json.dump(res, open(os.path.join(args.out_dir, f"{name}.json"), "w"), indent=1)


# ------------------------------------------------------------------------------------------------------------------------- report
def noise_summary(rows, final, args):
    """The caption-noise suite: ranked IoU against the share of training captions replaced by a wrong one, averaged over the seeds, with the spread between seeds as the yardstick for a difference."""
    nrows = [r for r in rows if str(r.get("name", "")).startswith("noise-") and not r.get("diverged") and final(r).get("ranked_iou") == final(r).get("ranked_iou")]
    if not nrows:
        return
    by = collections.defaultdict(list)
    for r in nrows:
        by[float(r.get("noise", 0.0))].append(r)
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")      # noqa: E731
    base_bad = args.base_bad
    eff = lambda p: base_bad + (1 - base_bad) * p                       # noqa: E731  (a replaced caption is wrong; one that was already wrong stays wrong)
    print("\n" + "-" * 150)
    print(f"CAPTION NOISE: ranked IoU against the share of training captions replaced by another sample's (validation uses the true captions). The pack's captions are already about {100 * base_bad:.0f}% wrong "
          f"(first review: 'kept' captions 67% good, n=100), so 'wrong share' = {100 * base_bad:.0f}% + (1 - {base_bad:.2f}) x added noise.")
    print(f"{'added noise':>11} {'wrong share':>11} {'seeds':>5} | {'ranked (mean)':>13} {'min..max':>13} {'spread':>6} | {'IoU@0':>6} {'small':>6} {'medium':>6} {'large':>6} | {'wrong txt':>9} {'drop vs 0':>9}")
    levels = sorted(by)
    ref = mean([final(r)["ranked_iou"] for r in by[levels[0]]]) if levels[0] == 0.0 else float("nan")
    points = []
    for lv in levels:
        rs = by[lv]
        rk = [final(r)["ranked_iou"] for r in rs]
        sz = lambda k: mean([final(r).get("ranked_by_size", {}).get(k, float("nan")) for r in rs])      # noqa: E731
        wt = mean([(r.get("wrong_text") or {}).get("ranked_iou", float("nan")) for r in rs])
        points.append((lv, mean(rk)))
        print(f"{100 * lv:10.0f}% {100 * eff(lv):10.0f}% {len(rs):>5} | {mean(rk):13.3f} {min(rk):6.3f}..{max(rk):5.3f} {max(rk) - min(rk):6.3f} | {mean([final(r)['iou_at_0'] for r in rs]):6.3f} "
              f"{sz('small 2-10%'):6.3f} {sz('medium 10-30%'):6.3f} {sz('large >30%'):6.3f} | {wt:9.3f} {mean(rk) - ref:+9.3f}")
    spread = max((max(final(r)["ranked_iou"] for r in by[lv]) - min(final(r)["ranked_iou"] for r in by[lv])) for lv in levels if len(by[lv]) > 1) if any(len(by[lv]) > 1 for lv in levels) else float("nan")
    print(f"\nThe largest difference between two seeds at one level is {spread:.3f}: a drop smaller than that is not distinguishable from seed-to-seed noise (two seeds per level is a small sample).")
    ten = next((pt for pt in points if abs(pt[0] - 0.10) < 1e-9), None)
    if ten and levels[0] == 0.0:
        d = ten[1] - points[0][1]
        print(f"Closest to the pack's own noise level: 10% added noise (wrong share {100 * eff(0):.0f}% -> {100 * eff(0.10):.0f}%) changes ranked IoU by {d:+.3f}, i.e. {d / (100 * (eff(0.10) - eff(0)) / 10):+.3f} per 10 points of wrong captions. "
              f"Cleaning the pack is the opposite direction and outside the tested range; this local slope is the only guide to it, and it need not stay constant.")
    pack, extra, filt = args.pack, args.extra, args.filtered
    unfilt_total = (pack * base_bad + extra * args.extra_bad) / (pack + extra)
    filt_total = (pack * base_bad + filt * args.filtered_bad) / (pack + filt)
    equiv = lambda total: max(0.0, (total - base_bad) / (1 - base_bad))                                        # noqa: E731
    print(f"Scenarios (the recaption review of 7zzh): adding all {extra:,} recaptions unfiltered ({100 * args.extra_bad:.0f}% wrong) makes the pack {100 * unfilt_total:.0f}% wrong, about {100 * equiv(unfilt_total):.0f}% added noise; "
          f"adding the {filt:,} kept at P(yes) >= 0.84 ({100 * args.filtered_bad:.0f}% wrong, an optimistic estimate) makes it {100 * filt_total:.0f}% wrong, about {100 * equiv(filt_total):.0f}% added noise. "
          f"Read the table at those levels: if the drop there is within the seed spread, the added captions cost nothing measurable at this scale; the benefit of MORE data is not measured here.")
    print("-" * 150)


def scaling_summary(rows, final):
    """The scaling suite: what more steps buy, what repeating the same samples costs, and two extras. See the comment above SCALE_CONFIGS."""
    srows = [r for r in rows if str(r.get("name", "")).startswith("scale-") and not r.get("diverged") and final(r).get("ranked_iou") == final(r).get("ranked_iou")]
    if not srows:
        return
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")      # noqa: E731
    is_grid_1e4 = lambda r: r["cfg"]["variant"] == "grid" and abs(r["cfg"]["lr"] - 1e-4) < 1e-12      # noqa: E731
    steps_of = lambda r: r["cfg"].get("steps", r.get("steps"))                                         # noqa: E731

    def point(rs):
        rk = [final(r)["ranked_iou"] for r in rs]
        return (mean(rk), min(rk), max(rk), len(rk)) if rk else None
    full = max((r.get("unique") or 0) for r in srows) or 64000
    steps_series = [(st, point([r for r in srows if is_grid_1e4(r) and not r["cfg"].get("unique") and steps_of(r) == st])) for st in (6000, 12000, 24000)]
    data_series = [(u, point([r for r in srows if is_grid_1e4(r) and steps_of(r) == 6000 and (r["cfg"].get("unique") or full) == u])) for u in (full, full // 2, full // 4, full // 8)]
    print("\n" + "-" * 150)
    print(f"SCALING (grid decoder, AdamW, lr 1e-4, batch 32; ranked IoU on the 1,200 validation images; mean over seeds, the range in brackets)")
    print(f"  more steps on all {full:,} cached samples (so also more passes over them):")
    prev = None
    for st, pt in steps_series:
        if pt:
            print(f"    {st:>6} steps ({st * 32 / full:4.1f} passes): {pt[0]:.3f}  ({pt[1]:.3f}..{pt[2]:.3f}, {pt[3]} seeds)" + (f"   {pt[0] - prev:+.3f} for the doubling" if prev is not None else ""))
            prev = pt[0]
    print(f"  the same 6,000 steps on fewer unique samples (what repeating costs at equal compute):")
    ref = data_series[0][1][0] if data_series[0][1] else None
    for u, pt in data_series:
        if pt:
            print(f"    {u:>6,} unique ({6000 * 32 / u:4.1f} passes): {pt[0]:.3f}  ({pt[1]:.3f}..{pt[2]:.3f}, {pt[3]} seeds)" + (f"   {pt[0] - ref:+.3f} against {full:,} unique" if ref is not None and u != full else ""))
    extras = []
    a, b = point([r for r in srows if r["cfg"]["variant"] == "grid" and abs(r["cfg"]["lr"] - 3e-4) < 1e-12 and steps_of(r) == 24000]), steps_series[2][1]
    if a and b:
        extras.append(f"  lr 3e-4 at 24,000 steps: {a[0]:.3f}, against {b[0]:.3f} for lr 1e-4 at 24,000 steps: the best rate {'does not move up with the horizon' if a[0] < b[0] else 'moves up with the horizon'} (one seed for 3e-4).")
    g28, g14 = point([r for r in srows if r["cfg"]["variant"] == "grid28"]), steps_series[0][1]
    if g28 and g14:
        extras.append(f"  28 x 28 grid at lr 1e-4, 6,000 steps: {g28[0]:.3f}, against {g14[0]:.3f} for the 14 x 14 grid at the same rate (one seed for the 28 x 28 grid; the full decoder run used it at 8 steps/s against 14).")
    for e in extras:
        print(e)
    s6, s12, s24 = (steps_series[0][1], steps_series[1][1], steps_series[2][1])
    print("  How to read it: the steps series mixes two things, more compute and more repetition of the same 64,000 samples; the data series isolates repetition. If 32,000 unique is within the seed range of "
          f"{full:,} unique, repeating is nearly free at these passes and the steps series is the value of more compute. A second epoch of the real run repeats each of 7.08 million samples ONCE (2 passes), far less than any "
          "point here (3 to 24 passes of 64,000), and the doublings here are from 3% to 12% of the real run's length, not from 100% to 200%: returns shrink with length, so a gain that is small here is an upper bound there; "
          "a gain that is large here is encouraging, not proof.")
    print("-" * 150)


def cmd_report(args):
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.out_dir, "*.json")))]
    if not rows:
        sys.exit(f"no results in {args.out_dir}")
    f3 = lambda x: "  -  " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:5.3f}"      # noqa: E731

    def final(r):
        return r.get("final_eval") or (r["evals"][-1] if r.get("evals") else {})

    def score(r):
        v = final(r).get("ranked_iou")
        return -1.0 if v is None or v != v else v                 # a configuration whose output is non-finite sorts last, not first

    rows.sort(key=lambda r: -score(r))
    print("=" * 150)
    print(f"{len(rows)} configurations, sorted by ranked IoU on the validation split at the end of training (224 x 224; a position prior scores about 0.12; the first run's best checkpoint is the ref- row). The 'tiny <2%' bin is left out: the validation split has ONE such image (CHANGES.md 7zzf).")
    print(f"{'configuration':24} {'steps':>6} {'val loss':>8} {'IoU@0':>6} {'ranked':>6} | {'small':>5} {'medium':>6} {'large':>5} | {'wrong txt':>9} {'no txt':>6} | {'gain min..max':>14} {'gains<.5':>9} {'skip':>4} {'s':>5}")
    for r in rows:
        e = final(r)
        sz = e.get("ranked_by_size", {})
        w = r.get("weights") or {}
        wt, nt = (r.get("wrong_text") or {}).get("ranked_iou"), (r.get("no_text") or {}).get("ranked_iou")
        tag = " DIVERGED" if r.get("diverged") else (f" NON-FINITE OUTPUT on {e.get('nonfinite')} of {e.get('n')} validation images" if e.get("nonfinite") else "")
        print(f"{r['name']:24} {r.get('steps', 0):>6} {f3(e.get('loss')):>8} {f3(e.get('iou_at_0')):>6} {f3(e.get('ranked_iou')):>6} | {f3(sz.get('small 2-10%')):>5} "
              f"{f3(sz.get('medium 10-30%')):>6} {f3(sz.get('large >30%')):>5} | {f3(wt):>9} {f3(nt):>6} | {f3(w.get('norm_gain_min'))}..{f3(w.get('norm_gain_max'))} "
              f"{w.get('gains_collapsed', 0):>4}/{w.get('gain_tensors', 0):<4} {r.get('skipped', 0):>4} {r.get('seconds', 0):>5}{tag}")
    print("\nranked IoU along the run (step: value):")
    for r in rows:
        if not r.get("reference") and r.get("evals"):
            print(f"  {r['name']:24} " + "  ".join(f"{e['step']}: {e['ranked_iou']:.3f}" for e in r["evals"]))
    print("\nHow to read it: 'gain min..max' are the LayerNorm gains (1.0 at the start): near 0 means the weights collapsed as in job 4919984. 'wrong txt' / 'no txt' are the ranked IoU with the previous\n"
          "sample's caption / no caption: the gap to 'ranked' is how much the decoder uses the text. 'gains<.5' counts the LayerNorm gain tensors whose largest value fell below 0.5 (all of them start at 1.0).")
    best = [r for r in rows if not r.get("reference") and not r.get("diverged") and score(r) >= 0]
    if best:
        b = best[0]
        print(f"\nbest: {b['name']} ({ALL_CONFIGS.get(b['name'], {}).get('note', '')}), ranked IoU {final(b).get('ranked_iou'):.3f}")
    noise_summary(rows, final, args)
    scaling_summary(rows, final)
    print("=" * 150)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache", help="build the memory-mapped samples and the Prior grids (once)")
    c.add_argument("--cache-dir", required=True)
    c.add_argument("--seg-dir", default=os.environ.get("SEG_DIR", os.path.join(SCRATCH_ROOT, "segmentation")))
    c.add_argument("--teacher-dir", default=os.environ.get("TEACHER_DIR", os.path.join(REPO_ROOT, "weights")))
    c.add_argument("--n-train", type=int, default=64000)
    c.add_argument("--n-val", type=int, default=1200)
    c.add_argument("--workers", type=int, default=8)
    c.add_argument("--device", default=None)
    c.set_defaults(fn=cmd_cache)

    r = sub.add_parser("run", help="train and evaluate configurations")
    r.add_argument("--cache-dir", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--configs", default="all", help="comma separated names; all = the ten decoder configurations: " + ", ".join(CONFIGS) + "; noise = the caption-noise suite: " + ", ".join(NOISE_CONFIGS) + "; scale = the scaling suite: " + ", ".join(SCALE_CONFIGS))
    r.add_argument("--worker", type=int, default=0)
    r.add_argument("--workers", type=int, default=1, help="this process takes every workers-th configuration, starting at --worker")
    r.add_argument("--steps", type=int, default=6000)
    r.add_argument("--step-scale", type=float, default=1.0, help="multiplies the step count of the scale suite's configurations (a small value is for tests)")
    r.add_argument("--batch", type=int, default=32)
    r.add_argument("--warmup", type=int, default=300)
    r.add_argument("--clip", type=float, default=1.0)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--eval-at", type=lambda s: [int(x) for x in s.split(",")], default=[500, 1000, 2000, 4000])
    r.add_argument("--no-amp", dest="amp", action="store_false")
    r.add_argument("--grid-dim", type=int, default=512, help="width of the grid decoders (a small value is for tests)")
    r.add_argument("--grid-layers", type=int, default=None, help="layers of the grid decoders (a small value is for tests); overrides the 4 + 4 default")
    r.add_argument("--checkpoint-dir", default=os.environ.get("CHECKPOINT_DIR", os.path.join(SCRATCH_ROOT, "weights_seg")), help="where the first run's decoder checkpoints are (the ref- rows)")
    r.add_argument("--no-reference", action="store_true")
    r.add_argument("--save-weights", action="store_true", help="also keep each configuration's final weights in --out-dir")
    r.add_argument("--device", default=None)
    r.set_defaults(fn=cmd_run)

    g = sub.add_parser("report", help="the table")
    g.add_argument("--out-dir", required=True)
    g.add_argument("--base-bad", type=float, default=0.33, help="share of the pack's captions that are wrong (first review: 67% of the kept captions good, n=100)")
    g.add_argument("--pack", type=int, default=7081185, help="captions in the pack")
    g.add_argument("--extra", type=int, default=4174803, help="recaptions that would be added unfiltered")
    g.add_argument("--extra-bad", type=float, default=0.55, help="share of those that are wrong (review_v3, weighted: 44.9% good)")
    g.add_argument("--filtered", type=int, default=1070000, help="recaptions kept by the checker at P(yes) >= 0.84")
    g.add_argument("--filtered-bad", type=float, default=0.28, help="share of those that are wrong (72% good on the same labels it was chosen on)")
    g.set_defaults(fn=cmd_report)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
