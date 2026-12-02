"""What did the trained SAM decoder actually learn? Measured on the validation split, from the saved checkpoints, in about ten minutes on one GPU.

    python data/diagnose_decoder.py                                      # the latest and the best decoder checkpoint of CHECKPOINT_DIR, plus an untrained one
    python data/diagnose_decoder.py --decoder path/to/sam_decoder_epoch_1_complete_nan
    python data/diagnose_decoder.py --max-samples 200 --no-clip-baseline

Why this exists. The first full decoder run (job 4919984: 236,040 steps, 5.2 h, exit 0) shows a training loss that sits at about 1.18 from step 200 to the end (the median of the
per-100-step loss moves from 1.18 to 1.13), and a validation loss that was NaN at every save from step 42,000 on. The loss is (1 - soft IoU) + BCE, so a loss near 1.2 means an IoU
near zero. A flat loss does not say WHY. This script answers four questions with numbers:

  1. Did it learn anything beyond a trivial answer?   Loss, IoU at logit 0, and a threshold-free 'ranked IoU' (the top-k pixels by score, k = the true mask size) for the decoder against:
     predicting nothing, a constant probability, and a position prior (the average validation mask). If the decoder is at the position prior it learned where masks usually are, not what.
  2. Does it use the text?   The same image with the caption of the previous sample (a wrong text) and with no text (a zero prior).
  3. Does it use the image?  The same text with the previous sample's image.
  4. Why NaN?   The validation forward pass is eval mode under no_grad, which lets torch's nn.TransformerEncoderLayer take a fused 'fast path' that training never uses. The loss is computed
     both ways, the first non-finite samples are traced stage by stage, and the weights are scanned. 'model' non-finite but 'model_grad' finite = the fast path.

And a fifth, with no training at all: does the CLIP image encoder + Prior already LOCALISE? For each validation image the CLIP image grid (14 x 14 patches) is compared with the Prior's grid predicted from
the caption; the similarity map is a mask. The decoder as built never looks at the CLIP image encoder (its own image encoder is one randomly initialised transformer layer, and the Prior's grid is
added to its features in a different feature space), so if this map beats the decoder, the missing link is the architecture and not the data or the learning rate.

Read-only: nothing under the checkpoint directory is changed. Writes one small JSON next to the logs (diagnostics/).
"""
import argparse
import collections
import glob
import json
import math
import os
SCRATCH_ROOT = os.environ.get("SCRATCH") or os.path.join(os.environ.get("CLUSTER_HOME", ""), "scratch")   # the cluster home comes from .secrets.env (see README)
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# The layer counts must be the ones train.py trained with (its HYPERPARAMS read the same environment variables with the same defaults); importing train.py itself would drag in
# wandb and datasets, which a read-only diagnostic does not need.
LAYERS = {"clip_text": int(os.environ.get("CLIP_TEXT_LAYERS", 19)), "clip_image": int(os.environ.get("CLIP_IMAGE_LAYERS", 5)), "prior": int(os.environ.get("PRIOR_LAYERS", 12)),
          "prior_dropout": float(os.environ.get("PRIOR_DROPOUT", 0.1))}
AREA_BINS = (("tiny <2%", 0.0, 0.02), ("small 2-10%", 0.02, 0.10), ("medium 10-30%", 0.10, 0.30), ("large >30%", 0.30, 1.01))
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def find_decoders(directory):
    """(latest, best) decoder checkpoint paths in `directory`, found by file time, so that names containing 'nan' (which train.py's own name parser cannot read) are still found."""
    def newest(pattern):
        files = [f for f in glob.glob(os.path.join(directory, pattern)) if not os.path.basename(f).startswith(".")]
        return max(files, key=os.path.getmtime) if files else None
    return newest("sam_decoder_epoch_*"), newest("sam_decoder_best_epoch_*")


def hard_iou(logits, mask):
    """IoU of (logits > 0) with the mask; None when both are empty."""
    pred = logits > 0
    gt = mask > 0.5
    union = (pred | gt).sum().item()
    return (pred & gt).sum().item() / union if union else None


def ranked_iou(logits, mask):
    """Threshold-free IoU: keep the k highest-scoring pixels, k = size of the true mask. 1.0 = the score ranks every mask pixel above every other pixel."""
    gt = (mask > 0.5).flatten()
    k = int(gt.sum().item())
    if k == 0 or k == gt.numel():
        return None
    top = logits.flatten().topk(k).indices
    sel = gt.new_zeros(gt.shape)
    sel[top] = True
    union = (sel | gt).sum().item()
    return (sel & gt).sum().item() / union if union else None


def area_bin(fraction):
    for name, lo, hi in AREA_BINS:
        if lo <= fraction < hi:
            return name
    return AREA_BINS[-1][0]


class Tally:
    """Per-condition results over the samples."""

    def __init__(self):
        self.loss, self.hard, self.ranked, self.nonfinite = [], [], [], 0
        self.ranked_by_bin = collections.defaultdict(list)

    def add(self, loss, hard, ranked, frac):
        if loss is not None:                                      # None = this condition has no loss (the CLIP-similarity maps are scores, not logits)
            if math.isfinite(loss):
                self.loss.append(loss)
            else:
                self.nonfinite += 1
        if hard is not None:
            self.hard.append(hard)
        if ranked is not None:
            self.ranked.append(ranked)
            self.ranked_by_bin[area_bin(frac)].append(ranked)

    def row(self):
        mean = lambda xs: (sum(xs) / len(xs)) if xs else float("nan")      # noqa: E731
        return {"n": max(len(self.loss) + self.nonfinite, len(self.hard)), "nonfinite": self.nonfinite, "loss": mean(self.loss), "iou_at_0": mean(self.hard), "ranked_iou": mean(self.ranked),
                "ranked_iou_by_area": {name: mean(self.ranked_by_bin[name]) for name, _, _ in AREA_BINS if self.ranked_by_bin[name]}}


def best_checkpoint(directory, prefix):
    """The {prefix}_best_epoch_* file with the lowest loss in its name (the same choice as train.get_best_weights_checkpoint), else the newest {prefix}_epoch_* file, else None."""
    import re
    best, best_loss = None, float("inf")
    for f in glob.glob(os.path.join(directory, f"{prefix}_best_epoch_*")):
        m = re.search(r"_([0-9]+(?:\.[0-9]+)?)$", os.path.basename(f))
        if m and float(m.group(1)) < best_loss:
            best, best_loss = f, float(m.group(1))
    if best:
        return best
    files = glob.glob(os.path.join(directory, f"{prefix}_epoch_*"))
    return max(files, key=os.path.getmtime) if files else None


def load_models(args, torch, device):
    from models.clip_model import create_image_encoder, create_text_encoder
    from models.prior_model import create_prior
    print(f"layer counts (must equal the training run's): {LAYERS}", flush=True)
    text_encoder = create_text_encoder(num_layers=LAYERS["clip_text"]).to(device).eval()
    prior = create_prior(num_layers=LAYERS["prior"], dropout=LAYERS["prior_dropout"]).to(device).eval()
    text_ckpt = best_checkpoint(args.teacher_dir, "clip_text")
    prior_ckpt = best_checkpoint(args.teacher_dir, "prior")
    if not text_ckpt or not prior_ckpt:
        sys.exit(f"CLIP text / Prior checkpoints not found in {args.teacher_dir}")
    text_encoder.load_weights(text_ckpt)
    prior.load_weights(prior_ckpt)
    print(f"text encoder: {text_ckpt}\nprior:        {prior_ckpt}", flush=True)
    clip_image = None
    if not args.no_clip_baseline:
        image_ckpt = best_checkpoint(args.teacher_dir, "clip_image")
        if image_ckpt:
            clip_image = create_image_encoder(num_layers=LAYERS["clip_image"]).to(device).eval()
            clip_image.load_weights(image_ckpt)
            print(f"clip image:   {image_ckpt}", flush=True)
        else:
            print("no clip_image checkpoint found: the CLIP-similarity baseline is skipped", flush=True)
    return text_encoder, prior, clip_image


def weight_health(sam):
    """(any non-finite weight, the five parameters with the largest absolute value)."""
    import torch
    bad, top = False, []
    for name, p in sam.named_parameters():
        if not torch.isfinite(p).all():
            bad = True
        top.append((p.detach().abs().max().item(), name))
    top.sort(reverse=True)
    return bad, [(f"{v:.3g}", n) for v, n in top[:5]]


def stage_check(sam, frame, prior_emb):
    """Finiteness and size of the activations at each stage of VideoSAM.forward (eval, no_grad), for tracing a NaN."""
    import torch
    out = {}
    if not hasattr(sam, "image_encoder"):
        return {"note": "the stage trace is written for the legacy decoder (SAM_VARIANT=legacy)"}
    with torch.no_grad():
        sam.eval()
        B, C, H, W = frame.shape
        note = lambda name, x: out.__setitem__(name, ("ok" if torch.isfinite(x).all() else "NON-FINITE") + f" max|x|={x.detach().abs().max().item():.3g}")      # noqa: E731
        prior_spatial = sam.prior_proj(prior_emb).transpose(1, 2).reshape(B, sam.embed_dim, *sam.fixed_encoder_size)
        note("prior_spatial", prior_spatial)
        feat = sam.image_encoder(frame)
        note("image_encoder", feat)
        feat = sam.adaptive_pool(feat)
        note("adaptive_pool", feat)
        ctx = sam.pos_enc(feat + prior_spatial, 0)
        note("pos_enc", ctx)
        flat = ctx.flatten(2).transpose(1, 2)
        queries = sam.decoder.transformer(tgt=sam.object_queries.expand(B, -1, -1), memory=flat)
        note("decoder_transformer", queries)
        logits = torch.bmm(sam.decoder.controller(sam.decoder.output_norm(queries)), ctx.flatten(2)) / (sam.embed_dim ** 0.5)
        note("mask_logits", logits)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--decoder", default=None, help="decoder checkpoint(s), comma separated. Default: the latest and the best one in --checkpoint-dir")
    p.add_argument("--checkpoint-dir", default=os.environ.get("CHECKPOINT_DIR", os.path.join(SCRATCH_ROOT, "weights_seg")))
    p.add_argument("--teacher-dir", default=os.environ.get("TEACHER_DIR", os.path.join(REPO_ROOT, "weights")), help="CLIP text / CLIP image / Prior weights")
    p.add_argument("--seg-dir", default=os.environ.get("SEG_DIR", os.path.join(SCRATCH_ROOT, "segmentation")))
    p.add_argument("--max-samples", type=int, default=1200)
    p.add_argument("--device", default=None)
    p.add_argument("--no-clip-baseline", action="store_true")
    p.add_argument("--no-random", action="store_true", help="leave out the untrained decoder (the loss a decoder that learned nothing starts from)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    import torch
    import torch.nn.functional as F
    from data.segmentation import SegmentationDataset
    from models.SAM_model import create_SAM, iou_loss

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    paths = [x for x in (args.decoder.split(",") if args.decoder else find_decoders(args.checkpoint_dir)) if x]
    paths = list(dict.fromkeys(paths))
    if not paths and args.no_random:
        sys.exit(f"no decoder checkpoint found in {args.checkpoint_dir}")
    text_encoder, prior, clip_image = load_models(args, torch, device)

    decoders = []
    for path in paths:
        sam = create_SAM().to(device)
        sam.load_weights(path)
        sam.eval()
        decoders.append((os.path.basename(path), sam))
        print(f"decoder:      {path}", flush=True)
    if not args.no_random:
        torch.manual_seed(0)
        decoders.append(("untrained (random init)", create_SAM().to(device).eval()))

    ds = SegmentationDataset(split="val", data_dir=args.seg_dir, with_sam3_gt=False)
    n = min(args.max_samples, len(ds))
    print(f"validation split: {len(ds)} records, using {n}", flush=True)

    def sample(i):
        item = ds[i]
        img, mask, tokens = item[0], item[1], item[2]
        if img.shape[1] != 1:
            return None                                          # a video record: the diagnostic looks at single images
        img = img.float().div(255.0) if img.dtype == torch.uint8 else img.float()
        return img[:, 0].to(device), mask[:, 0].float().to(device), tokens.to(device)       # [1,C,H,W], [1,H,W], [1,seq]

    # pass 1: how big are the masks, and where are they (the position prior = the average validation mask)
    t0 = time.time()
    grid = 64
    pos_sum, fg_fracs, kept = torch.zeros(1, 1, grid, grid, device=device), [], []
    for i in range(n):
        s = sample(i)
        if s is None:
            continue
        kept.append(i)
        fg_fracs.append(s[1].mean().item())
        pos_sum += F.adaptive_avg_pool2d(s[1][None], (grid, grid))
    if not kept:
        sys.exit("no image records in the validation split")
    pos_prior = (pos_sum / len(kept)).clamp(1e-4, 1 - 1e-4)
    mean_fg = sum(fg_fracs) / len(fg_fracs)
    print(f"{len(kept)} single-image samples; mask covers {100 * mean_fg:.1f}% of the image on average (median {100 * sorted(fg_fracs)[len(fg_fracs) // 2]:.1f}%); pass 1 {time.time() - t0:.0f} s", flush=True)

    tallies = {name: collections.defaultdict(Tally) for name, _ in decoders}
    shared = collections.defaultdict(Tally)                       # baselines that do not depend on the decoder
    nan_cases = {name: [] for name, _ in decoders}
    prev = None
    mean_t = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)

    def record(tally, logits, mask, frac):
        loss = iou_loss(logits, mask).item() if logits is not None else None
        tally.add(loss, hard_iou(logits, mask), ranked_iou(logits, mask), frac)

    t1 = time.time()
    for count, i in enumerate(kept):
        frame, mask, tokens = sample(i)
        H, W = frame.shape[-2:]
        frac = mask.mean().item()
        with torch.no_grad():
            prior_emb = prior(text_encoder(tokens)).float()
        # baselines that need no decoder
        shared["blank (predict nothing)"].add(iou_loss(torch.full_like(mask, -20.0), mask).item(), 0.0 if mask.sum() > 0 else None, None, frac)
        p = min(max(mean_fg, 1e-4), 1 - 1e-4)
        const = torch.full_like(mask, math.log(p / (1 - p)))
        shared["constant probability (the average mask size)"].add(iou_loss(const, mask).item(), hard_iou(const, mask), None, frac)
        pos = F.interpolate(pos_prior, size=(H, W), mode="bilinear", align_corners=False)[0]
        pos_logits = torch.log(pos / (1 - pos))
        shared["position prior (the average validation mask)"].add(iou_loss(pos_logits, mask).item(), hard_iou(pos_logits, mask), ranked_iou(pos_logits, mask), frac)
        if clip_image is not None:
            with torch.no_grad():
                grid_img, _ = clip_image((frame - mean_t) / std_t)
                g = F.normalize(grid_img.float(), dim=-1)
                for label, pe in (("CLIP image grid vs the Prior's grid for the caption", prior_emb),
                                  ("... same, with the previous sample's caption (control)", prev[2] if prev else None)):
                    if pe is None:
                        continue
                    sim = (g * F.normalize(pe.float(), dim=-1)).sum(-1).view(1, 1, 14, 14)
                    sim_mean = (g * F.normalize(pe.float().mean(1, keepdim=True), dim=-1)).sum(-1).view(1, 1, 14, 14)
                    for suffix, m in ((" [patch to patch]", sim), (" [to the mean of the Prior grid]", sim_mean)):
                        up = F.interpolate(m, size=(H, W), mode="bilinear", align_corners=False)[0]
                        score = (up - up.mean()) / (up.std() + 1e-6)
                        shared[label + suffix].add(None, hard_iou(score, mask), ranked_iou(score, mask), frac)
        # the decoder(s)
        for name, sam in decoders:
            t = tallies[name]
            with torch.no_grad():
                logits = sam(frame, prior_emb, sam.init_memory(1, device), 0)[0]
            record(t["decoder, as train.py validates it (eval, no_grad)"], logits, mask, frac)
            if not torch.isfinite(logits).all() or not math.isfinite(iou_loss(logits, mask).item()):
                if len(nan_cases[name]) < 8:
                    nan_cases[name].append({"index": i, "size": [H, W], "mask_fraction": round(frac, 4), "stages": stage_check(sam, frame, prior_emb)})
            with torch.enable_grad():                                                    # grad enabled: torch cannot use the fused inference fast path
                logits_g = sam(frame, prior_emb, sam.init_memory(1, device), 0)[0].detach()
            record(t["decoder, eval with grad enabled (no fused fast path)"], logits_g, mask, frac)
            if prev is not None:
                with torch.no_grad():
                    lw = sam(frame, prev[2], sam.init_memory(1, device), 0)[0]
                    li = sam(F.interpolate(prev[0], size=(H, W), mode="bilinear", align_corners=False), prior_emb, sam.init_memory(1, device), 0)[0]
                record(t["decoder, the previous sample's caption (wrong text)"], lw, mask, frac)
                record(t["decoder, the previous sample's image (wrong image)"], li, mask, frac)
            with torch.no_grad():
                lz = sam(frame, torch.zeros_like(prior_emb), sam.init_memory(1, device), 0)[0]
            record(t["decoder, no text (zero Prior grid)"], lz, mask, frac)
        prev = (frame, mask, prior_emb)
        if (count + 1) % 200 == 0:
            print(f"  {count + 1}/{len(kept)} samples, {time.time() - t1:.0f} s", flush=True)

    result = {"samples": len(kept), "mean_mask_fraction": mean_fg, "shared": {k: v.row() for k, v in shared.items()}, "decoders": {}, "checkpoints": paths}
    print("\n" + "=" * 110)
    print(f"{len(kept)} validation samples. loss = (1 - soft IoU) + BCE, the training loss (the training logs show about 1.15 to 1.2).")
    print("IoU@0 = IoU of the mask where the score is above 0.  ranked IoU = threshold-free: the best k pixels by score, k = the true mask size (1.0 = perfect ranking, a blank/constant score gives about the mask fraction).")

    def show(title, rows):
        print(f"\n{title}")
        print(f"  {'condition':64} {'loss':>7} {'IoU@0':>7} {'ranked IoU':>11} {'non-finite':>11}")
        for label, r in rows:
            f = lambda x: "    -  " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:7.3f}"      # noqa: E731
            print(f"  {label:64} {f(r['loss'])} {f(r['iou_at_0'])} {f(r['ranked_iou']):>11} {r['nonfinite']:>11}")

    show("BASELINES (no learning involved)", list(result["shared"].items()))
    for name, _ in decoders:
        rows = {k: v.row() for k, v in tallies[name].items()}
        result["decoders"][name] = {"rows": rows, "nan_cases": nan_cases[name]}
        show(f"DECODER: {name}", list(rows.items()))
        main_row = rows.get("decoder, as train.py validates it (eval, no_grad)")
        if main_row and main_row["ranked_iou_by_area"]:
            print("  ranked IoU by mask size: " + ", ".join(f"{k} {v:.3f}" for k, v in main_row["ranked_iou_by_area"].items()))
        bad, top = weight_health(dict(decoders)[name])
        result["decoders"][name]["weights"] = {"non_finite": bad, "largest": top}
        print(f"  weights: {'NON-FINITE VALUES PRESENT' if bad else 'all finite'}; largest |w|: " + ", ".join(f"{v} {n}" for v, n in top))
        if nan_cases[name]:
            print(f"  first non-finite samples (stage by stage):")
            for c in nan_cases[name][:4]:
                print(f"    sample {c['index']} {c['size']} mask {100 * c['mask_fraction']:.1f}%: " + "; ".join(f"{k} {v}" for k, v in c["stages"].items() if "NON" in v or k in ("image_encoder", "mask_logits")))
    print("=" * 110)

    out = args.out or os.path.join(REPO_ROOT, "diagnostics", f"decoder_{time.strftime('%m%d_%H%M')}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1, default=str)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
