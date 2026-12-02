"""Probe the STUDENT's optimizer with short runs on the real data, judged by how well the masks are RANKED, not by the loss.

    python data/student_probe.py teacher-cache --cache-dir <scratch>/probe_cache --init-only      # once: the teacher's masks for the cached samples (see below)
    python data/student_probe.py teacher-cache --cache-dir ... --shard 0 --shards 6               # fills a sixth of them (one process per GPU)
    python data/student_probe.py run    --cache-dir ... --out-dir diagnostics/student_probe_x --worker 0 --workers 6
    python data/student_probe.py report --out-dir diagnostics/student_probe_x
    (data/student_probe.sh does all of it, one job, six GPUs)

Why. The student phase trains three small students (models/distill_model.py, about 10 million parameters, 128 wide: the DISTILLED student that learns from the teacher decoder and the truth, the
ABLATION that learns from the truth only, and the SAM3-DISTILLED one) with torch.optim.Adam(lr=0.00925, weight_decay=0.0081). That is the form (Adam with the decay ADDED TO THE GRADIENT) that
shrank every weight of the first decoder to almost nothing (CHANGES.md 7zw, 7zy), and 0.00925 is a very large learning rate for Adam on a transformer. It was tuned (tune.py) under that
same optimizer, so it cannot simply be kept when the optimizer is changed. This probe measures what the students do under each choice, so that STUDENT_OPT / STUDENT_LR /
STUDENT_WEIGHT_DECAY (train.py HYPERPARAMS, train_seg.sh) can be set from numbers.

What is compared (CONFIGS below; every configuration sees the same samples in the same order, the same initialisation seed, linear warm-up then cosine to 1%, gradient clipping at 1.0):
  d-*   the distilled student (loss = compute_distill_loss: L1 between its probabilities and the teacher's, plus 1 - soft IoU + BCE against the truth): the old recipe, the same learning rate
        under decoupled decay, lower rates, a larger decay, no decay;
  s-*   the ablation (1 - soft IoU + BCE against the truth only) under the old recipe and two others, to see whether the recipe that is best for one is best for the other, and whether the teacher helps at all.
The TEACHER is the decoder of job 4923716 (grid28, ranked IoU 0.512), run once over the cached samples (`teacher-cache`); its masks are stored as logits and fed to compute_distill_loss as
the real phase does. In the real phase the teacher is also fine-tuned and sees full-size images; here it is frozen and sees the 224 x 224 cached image (upsampled by the decoder to 448), so the
distillation target is a little worse than the real one: fine for ranking optimizers, not for the absolute numbers.
Everything is at 224 x 224 (the students accept any size; the real phase uses the native size), fp32 (the real phase is fp32; --amp for fp16), 6,000 steps x batch 32 = 192,000 samples
(about 3% of an epoch, as in the decoder probe). Judged on the 1,200 validation images by ranked IoU (the best k pixels by score, k = the true mask size), by size of mask (the dataset has
no masks below 2%, CHANGES.md 7zzf, so the bins are <10%, 10-30%, >30%), by how close the student's mask is to the teacher's, with a wrong text and no text as controls, and by how far the
weights shrank. Reference rows: the teacher itself on the same cached inputs, a position prior (the average mask), and an untrained student.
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

from data.decoder_probe import SIZE, SEQ, cache_files, ranked_iou_batch      # noqa: E402  (the same cache and the same ranked-IoU measure as the decoder probe)

BINS = (("small <10%", 0.0, 0.10), ("medium 10-30%", 0.10, 0.30), ("large >30%", 0.30, 1.01))

# name -> settings. 0.00925 and 0.0081 are the values of the real phase (HYPERPARAMS STUDENT_LR / STUDENT_WEIGHT_DECAY, tuned under torch.optim.Adam).
CONFIGS = collections.OrderedDict([
    ("d-adam-l2-current",     dict(kind="distill", opt="adam", lr=9.25e-3, wd=0.0081, note="the real phase's recipe today (Adam, decay added to the gradient)")),
    ("d-adam-l2-lr1e-3",      dict(kind="distill", opt="adam", lr=1e-3, wd=0.0081, note="the same, a lower learning rate")),
    ("d-adam-nodecay-lr1e-3", dict(kind="distill", opt="adam", lr=1e-3, wd=0.0, note="no decay at all")),
    ("d-adamw-lr9e-3",        dict(kind="distill", opt="adamw_grouped", lr=9.25e-3, wd=0.01, note="the current learning rate, decoupled decay")),
    ("d-adamw-lr3e-3",        dict(kind="distill", opt="adamw_grouped", lr=3e-3, wd=0.01, note="decoupled decay (none on norms/embeddings), lr 3e-3")),
    ("d-adamw-lr1e-3",        dict(kind="distill", opt="adamw_grouped", lr=1e-3, wd=0.01, note="lr 1e-3")),
    ("d-adamw-lr3e-4",        dict(kind="distill", opt="adamw_grouped", lr=3e-4, wd=0.01, note="lr 3e-4")),
    ("d-adamw-lr1e-4",        dict(kind="distill", opt="adamw_grouped", lr=1e-4, wd=0.01, note="lr 1e-4")),
    ("d-adamw-lr1e-3-wd0.1",  dict(kind="distill", opt="adamw_grouped", lr=1e-3, wd=0.1, note="ten times the decay")),
    ("s-adam-l2-current",     dict(kind="sup", opt="adam", lr=9.25e-3, wd=0.0081, note="the ablation (no teacher) under the current recipe")),
    ("s-adamw-lr1e-3",        dict(kind="sup", opt="adamw_grouped", lr=1e-3, wd=0.01, note="the ablation, lr 1e-3")),
    ("s-adamw-lr3e-4",        dict(kind="sup", opt="adamw_grouped", lr=3e-4, wd=0.01, note="the ablation, lr 3e-4")),
])

# ROUND 2 (`--configs round2`, data/student_probe_round2.sh), after job 4936280 (CHANGES.md 7zzj): there only AdamW at lr 1e-4 left the position-prior plateau (ranked IoU 0.217 at 6,000 steps, still
# rising), the ranking was monotone in the learning rate and the lowest rate tried won, the Adam-with-L2 recipe collapsed. So: lower rates and one higher one to bracket the optimum, a 12,000-step
# horizon (the plateau ended after about 2,000 to 4,000 steps at lr 1e-4), the no-teacher ablation at the best rates (does the teacher help at all?), no decay / ten times the decay and a second seed at
# lr 1e-4 (is a difference real?), and a PROBE-ONLY change of initialisation (`embed_std`: the token and position embeddings, standard deviation 1 in models/distill_model.py, redrawn with a small
# standard deviation) to test whether the plateau is the model's conditioning and not the optimizer. Nothing in the model file is changed by this; if the variant helps it becomes a proposal.
ROUND2 = collections.OrderedDict([
    ("r2-d-adamw-lr2e-4",         dict(kind="distill", opt="adamw_grouped", lr=2e-4, wd=0.01, note="brackets the optimum from above")),
    ("r2-d-adamw-lr1e-4",         dict(kind="distill", opt="adamw_grouped", lr=1e-4, wd=0.01, note="the best of round 1, at the longer horizon")),
    ("r2-d-adamw-lr5e-5",         dict(kind="distill", opt="adamw_grouped", lr=5e-5, wd=0.01, note="lr 5e-5")),
    ("r2-d-adamw-lr3e-5",         dict(kind="distill", opt="adamw_grouped", lr=3e-5, wd=0.01, note="lr 3e-5")),
    ("r2-d-adamw-lr1e-5",         dict(kind="distill", opt="adamw_grouped", lr=1e-5, wd=0.01, note="lr 1e-5")),
    ("r2-d-adamw-lr1e-4-wd0",     dict(kind="distill", opt="adamw_grouped", lr=1e-4, wd=0.0, note="no decay at lr 1e-4")),
    ("r2-d-adamw-lr1e-4-wd0.1",   dict(kind="distill", opt="adamw_grouped", lr=1e-4, wd=0.1, note="ten times the decay at lr 1e-4")),
    ("r2-d-adamw-lr1e-4-seed2",   dict(kind="distill", opt="adamw_grouped", lr=1e-4, wd=0.01, seed=43, note="a second seed of the lr 1e-4 run: the yardstick for a difference")),
    ("r2-s-adamw-lr1e-4",         dict(kind="sup", opt="adamw_grouped", lr=1e-4, wd=0.01, note="the ablation (truth only) at lr 1e-4: does the teacher help?")),
    ("r2-s-adamw-lr5e-5",         dict(kind="sup", opt="adamw_grouped", lr=5e-5, wd=0.01, note="the ablation at lr 5e-5")),
    ("r2-d-adamw-lr1e-4-emb0.02", dict(kind="distill", opt="adamw_grouped", lr=1e-4, wd=0.01, embed_std=0.02, note="PROBE-ONLY: token and position embeddings redrawn with std 0.02 (model default 1)")),
    ("r2-d-adamw-lr3e-4-emb0.02", dict(kind="distill", opt="adamw_grouped", lr=3e-4, wd=0.01, embed_std=0.02, note="PROBE-ONLY: the same init at lr 3e-4 (it failed at the default init)")),
])

# ROUND 3 (`--configs round3`, data/student_probe_round3.sh), after round 2 (CHANGES.md 7zzl) showed that the teacher does NOT help the student as it is built: 0.277 for the no-teacher ablation against 0.276 for
# the distilled student at lr 1e-4. 7zzm explains why and changes the student: (1) the padding mask (the text pathway attended to 70 padding tokens out of 77); (2) a training-only readout that makes the
# distilled student's text features predict the TEACHER's Prior grid, the pretrained text knowledge the labels cannot carry (the grids are in the sample cache already); (3) a second way of using the
# teacher's mask (soft-label cross-entropy at temperature 2). Every run: 12,000 steps x batch 32, AdamW grouped, decay 0.01, lr 1e-4 unless the name says otherwise, padding mask on. A run's gradient
# diagnostic (how strong the teacher's terms are against the truth term, and in what direction) is printed at every evaluation. Compare with round 2 (same cache, teacher, seeds, steps; no padding mask):
# ablation 0.277, distilled L1 0.276 and 0.245 (seeds 42 and 43), lr 5e-5 0.270 / 0.269.
def _r3(**kw):
    base = dict(kind="distill", opt="adamw_grouped", lr=1e-4, wd=0.01, pad_mask=True, kd_mode="l1", kd_weight=1.0, kd_temp=1.0, prior_weight=0.0)
    base.update(kw)
    return base


ROUND3 = collections.OrderedDict([
    ("r3-abl-pad-s42",         _r3(kind="sup", seed=42, note="NO teacher, padding mask only: the control for everything below")),
    ("r3-abl-pad-s43",         _r3(kind="sup", seed=43, note="the control, second seed")),
    ("r3-l1-pad-s42",          _r3(seed=42, note="the original teacher term (L1 on probabilities) + padding mask")),
    ("r3-prior-pad-s42",       _r3(prior_weight=1.0, seed=42, note="L1 + the Prior readout (weight 1) + padding mask: the recipe now in train.py")),
    ("r3-prior-pad-s43",       _r3(prior_weight=1.0, seed=43, note="the same, second seed")),
    ("r3-supprior-pad-s42",    _r3(kind="sup", prior_weight=1.0, seed=42, note="the Prior readout ALONE (truth loss + readout, no teacher mask term): isolates the text-pathway transfer")),
    ("r3-bce-pad-s42",         _r3(kd_mode="bce", kd_temp=2.0, seed=42, note="soft-label cross-entropy to the teacher's masks (T=2) + padding mask")),
    ("r3-prior-bce-pad-s42",   _r3(kd_mode="bce", kd_temp=2.0, prior_weight=1.0, seed=42, note="the Prior readout and the soft-label mask term")),
    ("r3-prior3-pad-s42",      _r3(prior_weight=3.0, seed=42, note="Prior readout weight 3")),
    ("r3-prior0.3-pad-s42",    _r3(prior_weight=0.3, seed=42, note="Prior readout weight 0.3")),
    ("r3-prior-pad-lr5e-5",    _r3(prior_weight=1.0, lr=5e-5, seed=42, note="the recipe at the trainer's default learning rate 5e-5")),
    ("r3-abl-pad-lr5e-5",      _r3(kind="sup", lr=5e-5, seed=42, note="the control at lr 5e-5")),
])
ALL_CONFIGS = collections.OrderedDict(list(CONFIGS.items()) + list(ROUND2.items()) + list(ROUND3.items()))


# ----------------------------------------------------------------------------------------------------------------------- the teacher cache
def teacher_file(d, split):
    return os.path.join(d, f"{split}_teacher.npy")


def teacher_meta_path(d):
    return os.path.join(d, "teacher_meta.json")


def cache_meta(d):
    p = os.path.join(d, "meta.json")
    if not os.path.exists(p):
        sys.exit(f"{d} has no meta.json: build the sample cache first (data/decoder_probe.py cache --cache-dir {d}, or sbatch data/student_probe.sh, which does it).")
    return json.load(open(p))


def build_teacher(args, device):
    """The frozen decoder (GridSAM) with the weights of the finished decoder run. Returns (model, checkpoint path)."""
    import models.SAM_model as M
    from data.diagnose_decoder import best_checkpoint
    path = args.teacher_checkpoint or best_checkpoint(args.checkpoint_dir, "sam_decoder")
    if not path:
        sys.exit(f"no sam_decoder checkpoint in {args.checkpoint_dir} (set --checkpoint-dir or --teacher-checkpoint)")
    if args.teacher_dim:                                                   # a small value is for tests
        grid = 14 if args.teacher_variant == "grid" else 28
        model = M.GridSAM(embed_dim=args.teacher_dim, grid=grid, enc_layers=args.teacher_layers or 4, dec_layers=args.teacher_layers or 4, num_heads=max(4, args.teacher_dim // 64))
    else:
        model = M.create_SAM(variant=args.teacher_variant)
    model.load_weights(path)
    return model.to(device).eval(), path


def teacher_status(args):
    """(complete?, why not). Complete = the meta file, both memory maps and a done marker for every shard, written by the same checkpoint and variant as asked for now."""
    cm = cache_meta(args.cache_dir)
    mp = teacher_meta_path(args.cache_dir)
    if not os.path.exists(mp):
        return False, "no teacher cache yet"
    tm = json.load(open(mp))
    if tm.get("variant") != args.teacher_variant:
        return False, f"the cached teacher is a {tm.get('variant')} decoder, not {args.teacher_variant}"
    if not args.teacher_checkpoint and tm.get("checkpoint") != _newest_best(args):
        return False, f"the cached teacher came from {tm.get('checkpoint')}, the current best is {_newest_best(args)}"
    for split in ("train", "val"):
        if not os.path.exists(teacher_file(args.cache_dir, split)) or tm.get("n", {}).get(split) != cm[split]["n_ok"]:
            return False, f"the {split} teacher masks are missing or for a different number of samples"
        for g in range(tm.get("shards", 0)):
            if not os.path.exists(os.path.join(args.cache_dir, f"teacher_done_{split}_{g}of{tm['shards']}")):
                return False, f"shard {g} of the {split} teacher masks is not finished"
    return tm.get("shards", 0) > 0, "ok" if tm.get("shards", 0) > 0 else "no shards recorded"


def _newest_best(args):
    from data.diagnose_decoder import best_checkpoint
    return best_checkpoint(args.checkpoint_dir, "sam_decoder")


def cmd_teacher_cache(args):
    import numpy as np
    import torch
    cm = cache_meta(args.cache_dir)
    if args.check:
        ok, why = teacher_status(args)
        print(f"[teacher-cache] {'complete' if ok else 'not complete'}: {why}")
        sys.exit(0 if ok else 1)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.init_only:
        ok, why = teacher_status(args)
        if ok:
            print("[teacher-cache] already complete for this checkpoint; nothing to do", flush=True)
            return
        path = args.teacher_checkpoint or _newest_best(args)
        if not path:
            sys.exit(f"no sam_decoder checkpoint in {args.checkpoint_dir}")
        for split in ("train", "val"):
            n = cm[split]["n_ok"]
            np.lib.format.open_memmap(teacher_file(args.cache_dir, split), mode="w+", dtype=np.float16, shape=(n, SIZE, SIZE)).flush()
        for old in glob.glob(os.path.join(args.cache_dir, "teacher_done_*")):          # markers of an older teacher (a file of the cache only; nothing of the user's)
            os.remove(old)
        json.dump({"checkpoint": path, "variant": args.teacher_variant, "n": {s: cm[s]["n_ok"] for s in ("train", "val")}, "shards": args.shards, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
                  open(teacher_meta_path(args.cache_dir), "w"), indent=1)
        print(f"[teacher-cache] initialised for {path} ({args.teacher_variant}), {args.shards} shard(s)", flush=True)
        return

    tm = json.load(open(teacher_meta_path(args.cache_dir))) if os.path.exists(teacher_meta_path(args.cache_dir)) else None
    if tm is None or tm.get("shards") != args.shards:
        sys.exit("run teacher-cache --init-only --shards <the same number> first")
    model, path = build_teacher(args, device)
    if path != tm["checkpoint"]:
        sys.exit(f"the cache was initialised for {tm['checkpoint']}, this process would use {path}")
    print(f"[teacher-cache] shard {args.shard}/{args.shards} on {device}: {path}", flush=True)
    for split in ("train", "val"):
        n = tm["n"][split]
        lo, hi = args.shard * n // args.shards, (args.shard + 1) * n // args.shards
        files = cache_files(args.cache_dir, split)
        img, prior = np.load(files["img"], mmap_mode="r"), np.load(files["prior"], mmap_mode="r")
        out = np.load(teacher_file(args.cache_dir, split), mmap_mode="r+")
        t0 = time.time()
        with torch.no_grad():
            for a in range(lo, hi, args.batch):
                b = min(a + args.batch, hi)
                x = torch.from_numpy(np.ascontiguousarray(img[a:b])).to(device).permute(0, 3, 1, 2).float().div_(255.0)
                p = torch.from_numpy(np.ascontiguousarray(prior[a:b])).to(device).float()
                with torch.autocast("cuda", dtype=torch.float16, enabled=bool(args.amp and device.startswith("cuda"))):
                    logits = model(x, p, model.init_memory(x.shape[0], device), 0)[0]
                out[a:b] = logits.float().clamp(-30, 30).cpu().numpy().astype(np.float16)
                if ((a - lo) // args.batch) % 50 == 0:
                    print(f"[teacher-cache] {split} shard {args.shard}: {b - lo}/{hi - lo} ({time.time() - t0:.0f} s)", flush=True)
        out.flush()
        open(os.path.join(args.cache_dir, f"teacher_done_{split}_{args.shard}of{args.shards}"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        print(f"[teacher-cache] {split} shard {args.shard} done: rows {lo}..{hi - 1} in {time.time() - t0:.0f} s", flush=True)


# ----------------------------------------------------------------------------------------------------------------------- data
class StudentData:
    """The memory-mapped cache of one split: images, masks, caption tokens and (when present) the teacher's logits. batch_cpu(indices) -> arrays; to_device(arrays) -> tensors."""

    def __init__(self, cache_dir, split, device, with_teacher=True):
        import numpy as np
        files = cache_files(cache_dir, split)
        meta = cache_meta(cache_dir)[split]
        self.n = meta["n_ok"]
        self.img = np.load(files["img"], mmap_mode="r")
        self.mask = np.load(files["mask"], mmap_mode="r")
        self.tok = np.load(files["tok"], mmap_mode="r")
        self.teacher = np.load(teacher_file(cache_dir, split), mmap_mode="r") if with_teacher else None
        self.prior = np.load(files["prior"], mmap_mode="r") if os.path.exists(files["prior"]) else None            # [n,196,768] fp16: the teacher's Prior grid of each caption
        self.device = device

    def batch_cpu(self, idx, with_prior=False):
        import numpy as np
        idx = np.sort(np.asarray(idx))
        arrays = (self.img, self.mask, self.tok) + ((self.teacher,) if self.teacher is not None else ())
        if with_prior:
            if self.prior is None:
                raise SystemExit("this configuration needs the Prior grids ({split}_prior.npy of the sample cache), which are missing")
            arrays = arrays + (self.prior,)
        return tuple(np.ascontiguousarray(a[idx]) for a in arrays)

    def to_device(self, arrays, with_prior=False):
        import torch
        d = self.device
        img, mask, tok = arrays[:3]
        teacher = torch.from_numpy(arrays[3]).to(d, non_blocking=True).float() if len(arrays) > 3 else None
        out = (torch.from_numpy(img).to(d, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0), torch.from_numpy(mask).to(d, non_blocking=True).float(),
               torch.from_numpy(tok).to(d, non_blocking=True).long(), teacher)
        return out + (torch.from_numpy(arrays[4]).to(d, non_blocking=True).float(),) if with_prior else out


# ----------------------------------------------------------------------------------------------------------------------- measurements
def score_batches(batches, loss_fn):
    """batches yields (logits [B,H,W], mask [B,H,W], teacher logits or None). Returns the validation metrics over the samples whose output is finite."""
    import torch
    ranked, hard, frac, l1s = [], [], [], []
    loss_sum, loss_n, bad, n = 0.0, 0, 0, 0
    for logits, mask, teacher in batches:
        n += logits.shape[0]
        finite = torch.isfinite(logits).flatten(1).all(dim=1)
        bad += int((~finite).sum())
        if not bool(finite.any()):
            continue
        lg, mk = logits[finite], mask[finite]
        loss_sum += loss_fn(lg, mk).item() * int(finite.sum())
        loss_n += int(finite.sum())
        r, h, f = ranked_iou_batch(lg, mk)
        ranked.append(r), hard.append(h), frac.append(f)
        if teacher is not None:
            l1s.append((torch.sigmoid(lg) - torch.sigmoid(teacher[finite])).abs().flatten(1).mean(dim=1))
    mean = lambda xs: float(xs[~torch.isnan(xs)].mean()) if len(xs) and bool((~torch.isnan(xs)).any()) else float("nan")      # noqa: E731
    r, h, f = (torch.cat(x) if x else torch.zeros(0) for x in (ranked, hard, frac))
    by_size = {}
    for name, lo, hi in BINS:
        sel = (f >= lo) & (f < hi)
        if bool(sel.any()):
            by_size[name] = mean(r[sel])
    return {"loss": loss_sum / loss_n if loss_n else float("nan"), "iou_at_0": mean(h), "ranked_iou": mean(r), "ranked_by_size": by_size, "nonfinite": bad, "n": n,
            "l1_to_teacher": float(torch.cat(l1s).mean()) if l1s else float("nan")}


def evaluate(model, data, empty_tokens, bs=100, wrong_text=False, no_text=False):
    """Validation metrics in eval mode (no dropout). loss = 1 - soft IoU + BCE, the same loss the real phase reports for the ablation."""
    import torch
    import models.SAM_model as M
    model.eval()

    def gen():
        with torch.no_grad():
            for a in range(0, data.n, bs):
                img, mask, tok, teacher = data.to_device(data.batch_cpu(range(a, min(a + bs, data.n))))
                if wrong_text:
                    tok = tok.roll(1, dims=0)
                if no_text:
                    tok = empty_tokens.expand(tok.shape[0], -1)
                yield model(img, tok, model.init_memory(img.shape[0], img.device), 0)[0], mask, teacher
    out = score_batches(gen(), M.iou_loss)
    model.train()
    return out


def weight_stats(model):
    """How far the weights shrank. LayerNorm gains start at 1.0. The token embedding (6.3 of the 10 million weights, drawn from N(0,1)) is left out of the matrices' mean and reported alone."""
    import torch
    named = list(model.named_parameters())
    gains = [p.detach() for n, p in named if p.ndim == 1 and "norm" in n and n.endswith("weight")]
    mats = [p.detach() for n, p in named if p.ndim >= 2 and "token_embed" not in n]
    emb = [p.detach() for n, p in named if "token_embed" in n]
    return {"norm_gain_min": min(float(g.min()) for g in gains) if gains else None, "norm_gain_max": max(float(g.max()) for g in gains) if gains else None,
            "mean_abs_matrices": float(torch.cat([m.flatten().abs() for m in mats]).mean()), "mean_abs_token_embed": float(emb[0].abs().mean()) if emb else None,
            "max_abs_overall": max(float(p.detach().abs().max()) for _, p in named), "gains_collapsed": sum(1 for g in gains if float(g.max()) < 0.5), "gain_tensors": len(gains)}


# ----------------------------------------------------------------------------------------------------------------------- training
def build_student(args, cfg=None):
    import torch
    from models.distill_model import create_Student, DistilledMemoryStudent
    cfg = cfg or {}
    extra = dict(use_pad_mask=bool(cfg.get("pad_mask")), prior_head=cfg.get("prior_weight", 0) > 0, kd_mode=cfg.get("kd_mode", "l1"), kd_weight=cfg.get("kd_weight", 1.0), kd_temp=cfg.get("kd_temp", 1.0))
    if args.small:                                                          # tests only
        model = DistilledMemoryStudent(text_transformer_layers=1, num_encoder_layers=1, num_decoder_layers=1, max_memory_length=9, **extra)
    else:
        model = create_Student(**extra)
    std = cfg.get("embed_std")
    if std:                                                                 # probe-only: redraw the token and position embeddings (models/distill_model.py draws them with std 1)
        torch.nn.init.normal_(model.token_embed.weight, std=std)
        torch.nn.init.normal_(model.pos_embed, std=std)
    return model


def empty_caption(device):
    import torch
    from models.clip_model import CLIPTokenize
    return CLIPTokenize("").reshape(1, -1)[:, :SEQ].long().to(device)


def grad_diagnostic(model, train, device, cfg):
    """How strong is the teacher's influence on the weights, and in what direction? On a fixed batch of 32 training samples (training mode, as in training) the gradient of each loss term
    with respect to the student's parameters: the norm of the teacher's mask term and of the Prior readout against the norm of the supervised (truth) term, and the cosine between the teacher's
    mask term and the truth term (+1 = the same direction: the teacher only repeats the labels, 0 = independent information). For the Prior readout the comparison is on the text pathway only
    (token and position embeddings and the text transformer), the only part of the student the readout reaches besides its own head."""
    import numpy as np
    import torch
    import models.SAM_model as M
    need_prior = cfg.get("prior_weight", 0) > 0
    dev = train.to_device(train.batch_cpu(np.arange(32), with_prior=need_prior), with_prior=need_prior)
    img, mask, tok, teacher = dev[:4]
    was_training = model.training
    model.train()
    out = model(img, tok, model.init_memory(img.shape[0], device), 0)[0]
    terms = {"sup": M.iou_loss(out, mask)}
    if cfg["kind"] == "distill":
        terms["kd"] = model.kd_weight * model.kd_loss(out, teacher)
    if need_prior:
        terms["prior"] = cfg["prior_weight"] * model.prior_loss(dev[4])
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    is_text = [n.startswith(("text_transformer", "token_embed", "pos_embed")) for n, _ in named]
    grads = {}
    for k, v in terms.items():
        g = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
        grads[k] = [torch.zeros_like(p) if x is None else x.detach() for p, x in zip(params, g)]

    def flat(gs, only_text=False):
        return torch.cat([x.flatten() for x, t in zip(gs, is_text) if (t or not only_text)])
    norm = lambda v: float(v.norm())                                                         # noqa: E731
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=0))             # noqa: E731
    res = {"sup_norm": norm(flat(grads["sup"])), "kd_over_sup": None, "cos_kd_sup": None, "prior_over_sup_text": None, "cos_prior_sup_text": None}
    if "kd" in grads:
        res["kd_over_sup"], res["cos_kd_sup"] = norm(flat(grads["kd"])) / max(res["sup_norm"], 1e-12), cos(flat(grads["kd"]), flat(grads["sup"]))
    if "prior" in grads:
        st, pt = flat(grads["sup"], True), flat(grads["prior"], True)
        res["prior_over_sup_text"], res["cos_prior_sup_text"] = norm(pt) / max(norm(st), 1e-12), cos(pt, st)
    model.train(was_training)
    return res


def train_config(name, cfg, train, val, args, device, empty_tokens):
    import numpy as np
    import torch
    import models.SAM_model as M
    from torch.optim.lr_scheduler import LambdaLR
    seed = cfg.get("seed", args.seed)
    torch.manual_seed(seed)
    model = build_student(args, cfg).to(device).train()
    opt = M.make_optimizer(model, cfg["lr"], cfg["wd"], cfg["opt"])
    steps, warm = args.steps, min(args.warmup, max(1, args.steps // 10))
    sched = LambdaLR(opt, lambda s: (s / max(1, warm)) if s < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, steps - warm)))))
    use_amp = args.amp and device.startswith("cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    eval_at = sorted({s for s in args.eval_at if s < steps} | {steps})
    print(f"[{name}] {cfg['kind']} student {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, {cfg['opt']} lr {cfg['lr']:g} wd {cfg['wd']:g}, {steps} steps x batch {args.batch}"
          f"{', fp16 autocast' if use_amp else ', fp32'}{', embeddings redrawn with std %g' % cfg['embed_std'] if cfg.get('embed_std') else ''}; seed {seed}; evaluating at {eval_at}", flush=True)

    rng = np.random.RandomState(seed)                                       # the same samples in the same order for every configuration of one seed
    order = np.concatenate([rng.permutation(train.n) for _ in range(math.ceil(steps * args.batch / train.n))])
    q = queue.Queue(maxsize=6)

    need_prior = cfg.get("prior_weight", 0) > 0

    def producer():
        for s in range(steps):
            q.put(train.batch_cpu(order[s * args.batch:(s + 1) * args.batch], with_prior=need_prior))
        q.put(None)

    threading.Thread(target=producer, daemon=True).start()
    result = {"name": name, "cfg": cfg, "steps": steps, "batch": args.batch, "evals": [], "skipped": 0, "diverged": False, "amp": use_amp}
    losses, prior_losses, t0, step = [], [], time.time(), 0
    while True:
        arrays = q.get()
        if arrays is None:
            break
        dev = train.to_device(arrays, with_prior=need_prior)
        img, mask, tok, teacher = dev[:4]
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(img, tok, model.init_memory(img.shape[0], device), 0)[0]
        out = out.float()
        loss = model.compute_distill_loss(out, teacher, mask) if cfg["kind"] == "distill" else M.iou_loss(out, mask)
        if need_prior:                                                       # the teacher's Prior grid, read out of the student's text features (the distilled students of round 3)
            pl = model.prior_loss(dev[4])
            prior_losses.append(float(pl))
            loss = loss + cfg["prior_weight"] * pl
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
            result["bad_streak"] = 0
        else:
            result["bad_streak"] = result.get("bad_streak", 0) + 1
            if result["bad_streak"] >= 50:
                result["diverged"] = True
                print(f"[{name}] step {step}: 50 non-finite losses in a row; stopping this configuration", flush=True)
                break
        if step in eval_at:
            ev = evaluate(model, val, empty_tokens)
            ev.update(step=step, train_loss=sum(losses[-200:]) / max(1, len(losses[-200:])), seconds=round(time.time() - t0))
            if prior_losses:
                ev["train_prior_loss"] = sum(prior_losses[-200:]) / max(1, len(prior_losses[-200:]))
            if cfg["kind"] == "distill" or need_prior:
                ev["grad"] = grad_diagnostic(model, train, device, cfg)
            result["evals"].append(ev)
            print(f"[{name}] step {step}: train loss {ev['train_loss']:.3f} | val loss {ev['loss']:.3f} IoU@0 {ev['iou_at_0']:.3f} ranked IoU {ev['ranked_iou']:.3f} "
                  f"L1 to teacher {ev['l1_to_teacher']:.3f}" + (f", prior readout {ev['train_prior_loss']:.3f}" if 'train_prior_loss' in ev else "")
                  + (f", teacher/truth gradient {ev['grad']['kd_over_sup']:.2f} (cos {ev['grad']['cos_kd_sup']:+.2f})" if ev.get('grad', {}).get('kd_over_sup') is not None else "")
                  + f" ({ev['seconds']} s; non-finite {ev['nonfinite']}, skipped steps {result['skipped']})", flush=True)
    result["seconds"] = round(time.time() - t0)
    result["weights"] = weight_stats(model)
    if not result["diverged"]:
        result["wrong_text"] = evaluate(model, val, empty_tokens, wrong_text=True)
        result["no_text"] = evaluate(model, val, empty_tokens, no_text=True)
    if args.save_weights:
        model.store_weights(args.out_dir, f"probe_{name}")
    w = result["weights"]
    print(f"[{name}] done in {result['seconds']} s; norm gains {w['norm_gain_min']:.3f}..{w['norm_gain_max']:.3f}, mean |w| of matrices {w['mean_abs_matrices']:.4f}; ranked IoU with a wrong text "
          f"{result.get('wrong_text', {}).get('ranked_iou', float('nan')):.3f}, with no text {result.get('no_text', {}).get('ranked_iou', float('nan')):.3f}", flush=True)
    return result


def reference_rows(args, train, val, device, empty_tokens):
    """The teacher on the same cached inputs, a position prior, and an untrained student, evaluated by the same measure."""
    import numpy as np
    import torch
    import models.SAM_model as M
    rows = []

    def teacher_batches():
        for a in range(0, val.n, 100):
            img, mask, tok, t = val.to_device(val.batch_cpu(range(a, min(a + 100, val.n))))
            yield t, mask, t
    ev = score_batches(teacher_batches(), M.iou_loss)
    rows.append({"name": "ref-teacher-cached-224", "reference": True, "evals": [dict(ev, step=0)], "final_eval": ev, "cfg": {"kind": "teacher"}})
    print(f"[ref-teacher-cached-224] ranked IoU {ev['ranked_iou']:.3f} IoU@0 {ev['iou_at_0']:.3f} loss {ev['loss']:.3f}", flush=True)

    m = np.asarray(train.mask[:min(train.n, 8000)], dtype=np.float32).mean(axis=0)               # the average training mask
    p = torch.from_numpy(m).clamp(1e-4, 1 - 1e-4)
    pos = torch.log(p / (1 - p)).to(device)

    def prior_batches():
        for a in range(0, val.n, 100):
            img, mask, tok, t = val.to_device(val.batch_cpu(range(a, min(a + 100, val.n))))
            yield pos.expand(mask.shape[0], -1, -1).contiguous(), mask, t
    ev = score_batches(prior_batches(), M.iou_loss)
    rows.append({"name": "ref-position-prior", "reference": True, "evals": [dict(ev, step=0)], "final_eval": ev, "cfg": {"kind": "prior"}})
    print(f"[ref-position-prior] ranked IoU {ev['ranked_iou']:.3f} loss {ev['loss']:.3f}", flush=True)

    torch.manual_seed(args.seed)
    model = build_student(args).to(device)
    ev = evaluate(model, val, empty_tokens)
    ev["weights"] = weight_stats(model)
    rows.append({"name": "ref-untrained-student", "reference": True, "evals": [dict(ev, step=0)], "final_eval": ev, "weights": ev["weights"], "cfg": {"kind": "untrained"}})
    print(f"[ref-untrained-student] ranked IoU {ev['ranked_iou']:.3f} loss {ev['loss']:.3f}", flush=True)
    return rows


def cmd_run(args):
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    ok, why = teacher_status(args)
    if not ok:
        sys.exit(f"the teacher masks are not ready ({why}): run data/student_probe.py teacher-cache first (data/student_probe.sh does)")
    names = list(CONFIGS) if args.configs in ("all", None) else list(ROUND2) if args.configs == "round2" else list(ROUND3) if args.configs == "round3" else [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [n for n in names if n not in ALL_CONFIGS]
    if unknown:
        sys.exit(f"unknown configuration(s) {unknown}; known: {list(ALL_CONFIGS)}")
    mine = names[args.worker::args.workers]
    train, val = StudentData(args.cache_dir, "train", device), StudentData(args.cache_dir, "val", device)
    empty = empty_caption(device)
    print(f"worker {args.worker}/{args.workers} on {device}: {mine}; {train.n} training and {val.n} validation samples; teacher {json.load(open(teacher_meta_path(args.cache_dir)))['checkpoint']}", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.worker == 0 and not args.no_reference:
        for r in reference_rows(args, train, val, device, empty):
            json.dump(r, open(os.path.join(args.out_dir, f"{r['name']}.json"), "w"), indent=1)
    for name in mine:
        res = train_config(name, ALL_CONFIGS[name], train, val, args, device, empty)
        json.dump(res, open(os.path.join(args.out_dir, f"{name}.json"), "w"), indent=1)


# ----------------------------------------------------------------------------------------------------------------------- report
def influence_summary(rows, final):
    """Round 3: does the teacher now influence the student? Ranked IoU of each recipe against the no-teacher control of the same learning rate, when the plateau ended, and how strong the teacher's
    terms are against the truth term (the gradient diagnostic of the last evaluation)."""
    r3 = [r for r in rows if str(r.get("name", "")).startswith("r3-") and not r.get("diverged") and final(r).get("ranked_iou") == final(r).get("ranked_iou")]
    if not r3:
        return
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")      # noqa: E731
    fam = lambda r: r["name"].rsplit("-s4", 1)[0] if "-s4" in r["name"] else r["name"]          # noqa: E731  (seeds 42 / 43 of one recipe go together)

    def takeoff(r, thr=0.17):
        return next((e["step"] for e in r["evals"] if e.get("ranked_iou") is not None and e["ranked_iou"] >= thr), None)
    groups = collections.OrderedDict()
    for r in sorted(r3, key=lambda r: r["name"]):
        groups.setdefault(fam(r), []).append(r)
    ctrl = {}
    for name, rs in groups.items():
        lr = rs[0]["cfg"]["lr"]
        if name.startswith("r3-abl-pad"):
            ctrl[lr] = mean([final(r)["ranked_iou"] for r in rs])
    print("\n" + "-" * 170)
    print("TEACHER INFLUENCE (round 3; every run has the padding mask; 'control' = the no-teacher student at the same learning rate; the seed spread of one recipe was 0.03 in round 2 without the padding mask and 0.001 to 0.007 in round 3 with it, two seeds of two recipes)")
    print(f"{'recipe':30} {'seeds':>5} | {'ranked (mean)':>13} {'min..max':>13} | {'vs control':>10} | {'ranked > 0.17 at step':>21} | {'L1 to teacher':>13} {'wrong txt':>9} | {'teacher/truth grad':>18} {'cos':>6} | {'prior/truth grad (text)':>23} {'cos':>6} {'readout 1-cos':>13}")
    for name, rs in groups.items():
        rk = [final(r)["ranked_iou"] for r in rs]
        lr = rs[0]["cfg"]["lr"]
        d = (mean(rk) - ctrl[lr]) if lr in ctrl else float("nan")
        tk = [takeoff(r) for r in rs]
        g = [final(r).get("grad") or {} for r in rs]
        gm = lambda key: mean([x[key] for x in g if x.get(key) is not None])                           # noqa: E731
        pr = [final(r).get("train_prior_loss") for r in rs if final(r).get("train_prior_loss") is not None]
        print(f"{name:30} {len(rs):>5} | {mean(rk):13.3f} {min(rk):6.3f}..{max(rk):5.3f} | {d:+10.3f} | {', '.join(str(t) if t else 'never' for t in tk):>21} | "
              f"{mean([final(r)['l1_to_teacher'] for r in rs]):13.3f} {mean([(r.get('wrong_text') or {}).get('ranked_iou', float('nan')) for r in rs]):9.3f} | "
              f"{gm('kd_over_sup'):18.2f} {gm('cos_kd_sup'):+6.2f} | {gm('prior_over_sup_text'):23.2f} {gm('cos_prior_sup_text'):+6.2f} {mean(pr):13.3f}")
    print("How to read it: the teacher INFLUENCES the student when a recipe beats its control by more than the seed spread; 'teacher/truth grad' is the norm of the teacher's mask term's gradient over the truth term's "
          "(the original L1 term was about a quarter in a toy model) and 'cos' how parallel they are (+1 = the teacher only repeats the labels); 'prior/truth grad (text)' compares the Prior readout with the truth term on the "
          "text pathway; 'readout 1-cos' falls from 1 as the student's text features learn the teacher's Prior grid; 'wrong txt' near the ranked score means the student ignores the caption. A recipe that wins "
          "at lr 1e-4 and 5e-5 is a result; one seed against one seed is not.")
    print("-" * 170)


def cmd_report(args):
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.out_dir, "*.json")))]
    if not rows:
        sys.exit(f"no results in {args.out_dir}")
    f3 = lambda x: "  -  " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:5.3f}"      # noqa: E731

    def final(r):
        return r.get("final_eval") or (r["evals"][-1] if r.get("evals") else {})

    def score(r):
        v = final(r).get("ranked_iou")
        return -1.0 if v is None or v != v else v                 # a configuration whose output is non-finite sorts last

    rows.sort(key=lambda r: -score(r))
    print("=" * 190)
    print(f"{len(rows)} rows, sorted by ranked IoU on the validation split at the end of training (224 x 224; a position prior is the ref-position-prior row; ref-teacher is the teacher on the same inputs).")
    print(f"{'configuration':24} {'kind':>7} {'optimizer':>13} {'lr':>8} {'wd':>6} {'steps':>6} | {'val loss':>8} {'IoU@0':>6} {'ranked':>6} | {'small':>5} {'medium':>6} {'large':>5} | {'L1 teach':>8} "
          f"{'wrong txt':>9} {'no txt':>6} | {'gain min..max':>13} {'mean|w|':>7} {'emb|w|':>6} {'skip':>4} {'s':>5}")
    for r in rows:
        e, c, w = final(r), r.get("cfg", {}), r.get("weights") or {}
        sz = e.get("ranked_by_size", {})
        wt, nt = (r.get("wrong_text") or {}).get("ranked_iou"), (r.get("no_text") or {}).get("ranked_iou")
        tag = " DIVERGED" if r.get("diverged") else (f" NON-FINITE OUTPUT on {e.get('nonfinite')} of {e.get('n')} validation images" if e.get("nonfinite") else "")
        print(f"{r['name']:24} {c.get('kind', ''):>7} {c.get('opt', ''):>13} {('%.2g' % c['lr']) if 'lr' in c else '':>8} {('%g' % c['wd']) if 'wd' in c else '':>6} {r.get('steps', 0):>6} | "
              f"{f3(e.get('loss')):>8} {f3(e.get('iou_at_0')):>6} {f3(e.get('ranked_iou')):>6} | {f3(sz.get('small <10%')):>5} {f3(sz.get('medium 10-30%')):>6} {f3(sz.get('large >30%')):>5} | "
              f"{f3(e.get('l1_to_teacher')):>8} {f3(wt):>9} {f3(nt):>6} | {f3(w.get('norm_gain_min'))}..{f3(w.get('norm_gain_max'))} {f3(w.get('mean_abs_matrices')):>7} "
              f"{f3(w.get('mean_abs_token_embed')):>6} {r.get('skipped', 0):>4} {r.get('seconds', 0):>5}{tag}")
    print("\nranked IoU along the run (step: value):")
    for r in rows:
        if not r.get("reference") and r.get("evals"):
            print(f"  {r['name']:24} " + "  ".join(f"{e['step']}: {e['ranked_iou']:.3f}" for e in r["evals"]))
    print("\nHow to read it: 'L1 teach' = mean |student probability - teacher probability| per pixel (0 = identical). 'wrong txt' / 'no txt' = ranked IoU with the previous sample's caption / with an empty caption:\n"
          "the gap to 'ranked' is how much the student uses the text; near the position-prior row means it uses none. 'gain min..max' are the LayerNorm gains (1.0 at the start), 'mean|w|' the mean absolute\n"
          "weight of the matrices without the token embedding (about 0.05 at the start), 'emb|w|' that of the token embedding (about 0.8 at the start). Near zero = collapsed, as in job 4919984.")
    live_all = [r for r in rows if not r.get("reference") and not r.get("diverged") and score(r) >= 0]
    live = [r for r in live_all if not r.get("cfg", {}).get("embed_std")]               # what train.py can run today; the embedding variants are probe-only
    dist = [r for r in live if r.get("cfg", {}).get("kind") == "distill"]
    sup = [r for r in live if r.get("cfg", {}).get("kind") == "sup"]
    probe_only = [r for r in live_all if r.get("cfg", {}).get("embed_std")]
    if probe_only:
        print("\nPROBE-ONLY embedding init (token and position embeddings redrawn with a small std; train.py cannot do this today, the model file would have to change):")
        for b in probe_only:
            base = next((x for x in dist if x["cfg"].get("lr") == b["cfg"]["lr"] and x["cfg"].get("wd") == b["cfg"]["wd"] and x["cfg"].get("kind") == b["cfg"]["kind"] and not x["cfg"].get("seed")), None)
            print(f"  {b['name']}: ranked IoU {final(b).get('ranked_iou'):.3f}" + (f" against {final(base).get('ranked_iou'):.3f} with the default init at the same learning rate ({base['name']})" if base
                  else " (no default-init run at this learning rate in this round; round 1 had 3e-4 at 6,000 steps: 0.146)"))
    for label, group in (("distilled student", dist), ("ablation (truth only)", sup)):
        if group:
            b = group[0]
            c = b["cfg"]
            print(f"\nbest {label}: {b['name']} ({c.get('note', '')}), ranked IoU {final(b).get('ranked_iou'):.3f}  ->  STUDENT_OPT={c['opt']} STUDENT_LR={c['lr']:g} STUDENT_WEIGHT_DECAY={c['wd']:g}")
    for r in live:                                                           # round 2: a second seed of one configuration is the yardstick for every other difference
        if r["name"].endswith("-seed2"):
            base = next((x for x in live if x["name"] == r["name"][:-len("-seed2")]), None)
            if base:
                a, b = final(base)["ranked_iou"], final(r)["ranked_iou"]
                print(f"\nseed yardstick: {base['name']} {a:.3f} vs {r['name']} {b:.3f}: the same recipe differs by {abs(a - b):.3f} between two seeds; a difference between configurations smaller than that is not a difference.")
    influence_summary(rows, final)
    cur_d = next((r for r in dist if r["name"] == "d-adam-l2-current"), None)
    if dist and cur_d and dist[0] is not cur_d:
        print(f"the current recipe (d-adam-l2-current) scores {final(cur_d).get('ranked_iou'):.3f}; the best distilled configuration {final(dist[0]).get('ranked_iou'):.3f}.")
    print("=" * 190)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def teacher_args(q):
        q.add_argument("--checkpoint-dir", default=os.environ.get("CHECKPOINT_DIR", os.path.join(SCRATCH_ROOT, "weights_seg_v2")), help="the folder of the finished decoder run (its best checkpoint is the teacher)")
        q.add_argument("--teacher-checkpoint", default=None, help="a specific decoder checkpoint instead of the best one in --checkpoint-dir")
        q.add_argument("--teacher-variant", default=os.environ.get("SAM_VARIANT", "grid28"), choices=("grid", "grid28"))
        q.add_argument("--teacher-dim", type=int, default=0, help="width of the teacher decoder (a small value is for tests)")
        q.add_argument("--teacher-layers", type=int, default=0, help="layers of the teacher decoder (a small value is for tests)")

    c = sub.add_parser("teacher-cache", help="the teacher's masks (logits) for every cached sample, once")
    c.add_argument("--cache-dir", required=True)
    teacher_args(c)
    c.add_argument("--init-only", action="store_true", help="create the files and the meta record, then stop (run once, before the shards)")
    c.add_argument("--check", action="store_true", help="exit 0 if the cache is complete for the current checkpoint, 1 otherwise")
    c.add_argument("--shard", type=int, default=0)
    c.add_argument("--shards", type=int, default=1)
    c.add_argument("--batch", type=int, default=64)
    c.add_argument("--amp", action="store_true", help="fp16 autocast for the teacher (the training of the teacher was fp32, so the default is fp32)")
    c.add_argument("--device", default=None)
    c.set_defaults(fn=cmd_teacher_cache)

    r = sub.add_parser("run", help="train and evaluate configurations")
    r.add_argument("--cache-dir", required=True)
    r.add_argument("--out-dir", required=True)
    teacher_args(r)
    r.add_argument("--configs", default="all", help="comma separated names; all = round 1: " + ", ".join(CONFIGS) + "; round2 = " + ", ".join(ROUND2) + "; round3 = " + ", ".join(ROUND3))
    r.add_argument("--worker", type=int, default=0)
    r.add_argument("--workers", type=int, default=1, help="this process takes every workers-th configuration, starting at --worker")
    r.add_argument("--steps", type=int, default=6000)
    r.add_argument("--batch", type=int, default=32)
    r.add_argument("--warmup", type=int, default=300)
    r.add_argument("--clip", type=float, default=1.0)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--eval-at", type=lambda s: [int(x) for x in s.split(",")], default=[500, 1000, 2000, 4000])
    r.add_argument("--amp", action="store_true", help="fp16 autocast for the students (default fp32, as in the real phase)")
    r.add_argument("--small", action="store_true", help="a 1 + 1 + 1 layer student (tests only)")
    r.add_argument("--no-reference", action="store_true")
    r.add_argument("--save-weights", action="store_true", help="also keep each configuration's final weights in --out-dir")
    r.add_argument("--device", default=None)
    r.set_defaults(fn=cmd_run)

    g = sub.add_parser("report", help="the table")
    g.add_argument("--out-dir", required=True)
    g.set_defaults(fn=cmd_report)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
