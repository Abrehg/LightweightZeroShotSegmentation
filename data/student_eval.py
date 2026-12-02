"""Is the teacher's influence on the distilled student real? Measured on the validation split, from the saved checkpoints of the student phase (CHANGES.md 7zzy).

    SAM_VARIANT=grid28 python data/student_eval.py --checkpoint-dir $SCRATCH/weights_seg_v2          # best checkpoints, all 1,200 validation frames (one GPU: about 10 minutes)
    SAM_VARIANT=grid28 python data/student_eval.py --checkpoint-dir ... --which final --max-samples 200 --device cpu

Models (found in --checkpoint-dir by their names): the fine-tuned teacher (student_phase_teacher), the DISTILLED student (student_phase_student: the truth + the teacher's mask term + the Prior readout),
the ABLATION (student_phase_student_ablation: the truth only) and, if present, the SAM3-distilled student (student_phase_student_sam3). SAM_VARIANT and the layer counts must be those of the training run.

What it measures, per validation frame (single images; video records are skipped), with 95% bootstrap intervals over frames:
  1. QUALITY against the truth: ranked IoU (the best k pixels by score, k = the true mask size: threshold-free), IoU at logit 0 and the training loss, for the teacher and every student, and
     the paired difference distilled - ablation (a frame-by-frame difference, so the frames' own difficulty cancels).
  2. FOLLOWING THE TEACHER, beyond the truth. Both students are trained towards the truth, which the teacher also approximates, so 'closer to the teacher' alone proves little. Four measures, each
     for the distilled student and the ablation, and their paired difference:
        - corr(logits): Pearson correlation of the student's logits with the teacher's logits;
        - |p_s - p_t|: mean absolute difference of the probabilities;
        - ranked IoU of the student against the TEACHER's top-k mask (k = the true mask size);
        - corr(residuals): correlation of (p_student - truth) with (p_teacher - truth): do the two share their ERRORS? Only information that came from the teacher, not from the labels, can make a student
          reproduce the teacher's mistakes more than the ablation does.
  3. USE OF THE TEXT: the same frame with the NEXT frame's caption (a wrong caption): ranked IoU right vs wrong, for every model. A model that ignores the text loses nothing.
  4. THE PRIOR READOUT (distilled student only): 1 - cosine between its text-feature prediction of the teacher's Prior grid and the teacher's grid for the right caption, for a wrong caption, and
     for the average grid over the split (what a text-blind predictor would score).
It cannot separate the three things the distilled student had that the ablation did not (the teacher's mask term, the Prior readout, and, in the first run, 4.13 M extra entries): that takes runs
that change one thing at a time. Read-only: nothing under the checkpoint directory is changed. Writes one JSON under diagnostics/.
"""
import argparse
import collections
import glob
import json
import math
import os
SCRATCH_ROOT = os.environ.get("SCRATCH") or os.path.join(os.environ.get("CLUSTER_HOME", ""), "scratch")   # the cluster home comes from .secrets.env (see README)
import random
import re
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
AREA_BINS = (("tiny <2%", 0.0, 0.02), ("small 2-10%", 0.02, 0.10), ("medium 10-30%", 0.10, 0.30), ("large >30%", 0.30, 1.01))


def find_checkpoint(directory, prefix, which):
    """best: the {prefix}_best_epoch_* file with the lowest loss in its name; final: the newest {prefix}_epoch_* file (the names never collide: 'student_phase_student_epoch_*' does not match
    'student_phase_student_ablation_epoch_*' or '..._optim_epoch_*')."""
    if which == "best":
        best, best_loss = None, float("inf")
        for f in glob.glob(os.path.join(directory, f"{prefix}_best_epoch_*")):
            m = re.search(r"_([0-9]+(?:\.[0-9]+)?)$", os.path.basename(f))
            if m and float(m.group(1)) < best_loss:
                best, best_loss = f, float(m.group(1))
        return best
    files = [f for f in glob.glob(os.path.join(directory, f"{prefix}_epoch_*")) if not os.path.basename(f).startswith(".")]
    return max(files, key=os.path.getmtime) if files else None


def ranked_iou(score, mask):
    """The best k pixels by score, k = size of the mask; None when the mask is empty or the whole image."""
    gt = (mask > 0.5).flatten()
    k = int(gt.sum().item())
    if k == 0 or k == gt.numel():
        return None
    top = score.flatten().topk(k).indices
    sel = gt.new_zeros(gt.shape)
    sel[top] = True
    union = (sel | gt).sum().item()
    return (sel & gt).sum().item() / union if union else None


def hard_iou(logits, mask):
    pred, gt = logits > 0, mask > 0.5
    union = (pred | gt).sum().item()
    return (pred & gt).sum().item() / union if union else None


def pearson(a, b):
    a, b = a.flatten().float(), b.flatten().float()
    a, b = a - a.mean(), b - b.mean()
    d = (a.norm() * b.norm()).item()
    return (a @ b).item() / d if d > 1e-12 else None


def bootstrap_ci(xs, n=2000, seed=0):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if len(xs) < 2:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def mean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def paired(a, b):
    """a - b frame by frame (frames where either is missing are left out)."""
    return [x - y for x, y in zip(a, b) if x is not None and y is not None and math.isfinite(x) and math.isfinite(y)]


def fmt(xs, digits=4):
    m = mean(xs)
    lo, hi = bootstrap_ci(xs)
    return f"{m:.{digits}f}  [{lo:.{digits}f}, {hi:.{digits}f}]"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint-dir", default=os.environ.get("CHECKPOINT_DIR", os.path.join(SCRATCH_ROOT, "weights_seg_v2")))
    p.add_argument("--teacher-dir", default=os.environ.get("TEACHER_DIR", os.path.join(REPO_ROOT, "weights")), help="CLIP text and Prior weights")
    p.add_argument("--seg-dir", default=os.environ.get("SEG_DIR", os.path.join(SCRATCH_ROOT, "segmentation")))
    p.add_argument("--which", choices=("best", "final"), default="best")
    p.add_argument("--max-samples", type=int, default=1200)
    p.add_argument("--device", default=None)
    p.add_argument("--no-pad-mask", action="store_true", help="the students were trained with STUDENT_PAD_MASK=0 (default: on, as in train.py)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diagnose_decoder import load_models
    from data.segmentation import SegmentationDataset
    from models.SAM_model import create_SAM, iou_loss
    from models.distill_model import create_Student

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pads = not args.no_pad_mask

    def need(prefix):
        path = find_checkpoint(args.checkpoint_dir, prefix, args.which)
        return path

    paths = {"teacher": need("student_phase_teacher"), "distilled": need("student_phase_student"), "ablation": need("student_phase_student_ablation"), "sam3": need("student_phase_student_sam3")}
    missing = [k for k in ("teacher", "distilled", "ablation") if not paths[k]]
    if missing:
        sys.exit(f"no {args.which} checkpoint for {missing} in {args.checkpoint_dir}")
    print("checkpoints:", flush=True)
    for k, v in paths.items():
        print(f"  {k:10s} {v}", flush=True)

    ns = argparse.Namespace(teacher_dir=args.teacher_dir, no_clip_baseline=True)
    text_encoder, prior, _ = load_models(ns, torch, device)

    def load(model, path):
        state = torch.load(path, map_location="cpu")
        model.load_state_dict(state)                                      # strict: a mismatch (wrong SAM_VARIANT, layer counts, pad mask) fails loudly
        return model.to(device).eval()
    teacher = load(create_SAM(), paths["teacher"])
    models = {"distilled": load(create_Student(use_pad_mask=pads, prior_head=True), paths["distilled"]),
              "ablation": load(create_Student(use_pad_mask=pads), paths["ablation"])}
    if paths["sam3"]:
        models["sam3"] = load(create_Student(use_pad_mask=pads), paths["sam3"])
    names = ["teacher"] + list(models)

    ds = SegmentationDataset(split="val", data_dir=args.seg_dir, with_sam3_gt=False)
    n = min(args.max_samples, len(ds))
    print(f"validation split: {len(ds)} records, using up to {n}", flush=True)

    def sample(i):
        item = ds[i]
        img, mask, tokens = item[0], item[1], item[2]
        if img.shape[1] != 1:
            return None
        img = img.float().div(255.0) if img.dtype == torch.uint8 else img.float()
        return img[:, 0].to(device), mask[:, 0].float().to(device), tokens.to(device)

    frames = []
    for i in range(n):
        s = sample(i)
        if s is not None:
            frames.append(s)
    print(f"{len(frames)} single-image frames", flush=True)

    def teacher_prior(tokens):
        return prior(text_encoder(tokens)).float()

    def logits_of(name, frame, tokens, pe):
        if name == "teacher":
            return teacher(frame, pe, teacher.init_memory(1, device), 0)[0]
        m = models[name]
        return m(frame, tokens, m.init_memory(1, device), 0)[0]

    # the distilled student's readout is evaluated in training mode (that is where it is computed) with dropout off
    dist = models["distilled"]

    def readout_loss(frame, tokens, target):
        dist.train()
        for mod in dist.modules():
            if isinstance(mod, nn.Dropout):
                mod.eval()
        dist(frame, tokens, dist.init_memory(1, device), 0)
        loss = dist.prior_loss(target).item()
        dist.eval()
        return loss

    R = {k: collections.defaultdict(list) for k in names}               # per-model, per-metric lists over frames
    area = []
    mean_grid_sum, count_grid = None, 0
    t0 = time.time()
    with torch.no_grad():
        # pass 1: the average Prior grid (a text-blind predictor of the readout's target)
        priors = [teacher_prior(tok) for _, _, tok in frames]
        mean_grid = torch.stack([p.mean(0, keepdim=True) if p.dim() == 3 else p for p in priors]).mean(0)
        print(f"pass 1 (Prior grids) {time.time() - t0:.0f} s", flush=True)
        read = {"right": [], "wrong": [], "average grid": []}
        for idx, (frame, mask, tokens) in enumerate(frames):
            j = (idx + 1) % len(frames)
            wrong_tokens, wrong_pe = frames[j][2], priors[j]
            pe = priors[idx]
            H, W = mask.shape[-2:]
            area.append(mask.mean().item())
            lg = {nm: logits_of(nm, frame, tokens, pe).float() for nm in names}
            lw = {nm: logits_of(nm, frame, wrong_tokens, wrong_pe).float() for nm in names}
            gt = (mask > 0.5).float()
            tprob = torch.sigmoid(lg["teacher"])
            k = int((mask > 0.5).sum().item())
            tmask = None
            if 0 < k < mask.numel():
                tmask = torch.zeros_like(mask.flatten()).bool()
                tmask[lg["teacher"].flatten().topk(k).indices] = True
                tmask = tmask.view_as(mask)
            for nm in names:
                r = R[nm]
                r["ranked"].append(ranked_iou(lg[nm], mask))
                r["ranked_wrong_text"].append(ranked_iou(lw[nm], mask))
                r["hard"].append(hard_iou(lg[nm], mask))
                r["loss"].append(iou_loss(lg[nm], mask).item())
                if nm != "teacher":
                    prob = torch.sigmoid(lg[nm])
                    r["corr_logits"].append(pearson(lg[nm], lg["teacher"]))
                    r["abs_prob_diff"].append((prob - tprob).abs().mean().item())
                    r["ranked_vs_teacher"].append(ranked_iou(lg[nm], tmask.float()) if tmask is not None else None)
                    r["corr_residuals"].append(pearson(prob - gt, tprob - gt))
            read["right"].append(readout_loss(frame, tokens, pe))
            read["wrong"].append(readout_loss(frame, tokens, wrong_pe))
            read["average grid"].append((1.0 - F.cosine_similarity(mean_grid.expand_as(pe).float(), pe.float(), dim=-1)).mean().item())
            if (idx + 1) % 100 == 0:
                print(f"  {idx + 1}/{len(frames)} frames, {time.time() - t0:.0f} s", flush=True)

    out = {"checkpoints": paths, "which": args.which, "frames": len(frames), "mean_mask_fraction": mean(area)}
    print("\n" + "=" * 118)
    print(f"{len(frames)} validation frames, {args.which} checkpoints. Intervals: 95% bootstrap over frames. Lower is better for loss and |p_s - p_t|; higher for the rest.\n")
    print("1. QUALITY against the truth")
    print(f"   {'model':12} {'ranked IoU':>26} {'IoU@0':>26} {'loss':>26}")
    for nm in names:
        print(f"   {nm:12} {fmt(R[nm]['ranked']):>26} {fmt(R[nm]['hard']):>26} {fmt(R[nm]['loss']):>26}")
    d = paired(R["distilled"]["ranked"], R["ablation"]["ranked"])
    dl = paired(R["ablation"]["loss"], R["distilled"]["loss"])
    print(f"   distilled - ablation, ranked IoU, frame by frame: {fmt(d)}   (loss, ablation - distilled: {fmt(dl)})")
    by_bin = {}
    for nm in ("distilled", "ablation"):
        for lo_name, lo, hi in AREA_BINS:
            by_bin.setdefault(lo_name, {})[nm] = [x for x, a in zip(R[nm]["ranked"], area) if x is not None and lo <= a < hi]
    print("   by mask size (ranked IoU):  " + "   ".join(f"{b}: distilled {mean(v['distilled']):.3f} / ablation {mean(v['ablation']):.3f} (n={len(v['distilled'])})" for b, v in by_bin.items()))

    print("\n2. FOLLOWING THE TEACHER (beyond the truth)")
    print(f"   {'measure':34} {'distilled':>26} {'ablation':>26} {'distilled - ablation (paired)':>34}")
    for key, label in (("corr_logits", "corr(logits) with the teacher"), ("abs_prob_diff", "|p_student - p_teacher| (lower better)"), ("ranked_vs_teacher", "ranked IoU vs the teacher's top-k mask"),
                       ("corr_residuals", "corr(residuals) (shared errors)")):
        a, b = R["distilled"][key], R["ablation"][key]
        print(f"   {label:34} {fmt(a):>26} {fmt(b):>26} {fmt(paired(a, b)):>34}")
    if "sam3" in models:
        print("   (the SAM3 student's teacher is SAM 3, not this teacher: its numbers here are a reference only)")

    print("\n3. USE OF THE TEXT (ranked IoU with the right caption, with the next frame's caption, and the loss of quality)")
    for nm in names:
        right, wrong = R[nm]["ranked"], R[nm]["ranked_wrong_text"]
        print(f"   {nm:12} right {mean(right):.4f}   wrong {mean(wrong):.4f}   drop {fmt(paired(right, wrong))}")
    print(f"   drop distilled - drop ablation (paired): {fmt([a - b for a, b in zip(paired(R['distilled']['ranked'], R['distilled']['ranked_wrong_text']), paired(R['ablation']['ranked'], R['ablation']['ranked_wrong_text']))])}")

    print("\n4. THE PRIOR READOUT of the distilled student (1 - cosine to the teacher's Prior grid; lower is better)")
    for k in ("right", "wrong", "average grid"):
        print(f"   {'with the ' + k + ' caption' if k != 'average grid' else 'the average grid (text-blind)':34} {fmt(read[k])}")
    print("   (right << wrong and << average = the readout carries caption-specific information from the teacher)")

    out["quality"] = {nm: {k: mean(v) for k, v in R[nm].items()} for nm in names}
    out["paired_distilled_minus_ablation"] = {k: {"mean": mean(paired(R["distilled"][k], R["ablation"][k])), "ci95": bootstrap_ci(paired(R["distilled"][k], R["ablation"][k]))}
                                              for k in ("ranked", "ranked_wrong_text", "hard", "corr_logits", "abs_prob_diff", "ranked_vs_teacher", "corr_residuals")}
    out["readout"] = {k: {"mean": mean(v), "ci95": bootstrap_ci(v)} for k, v in read.items()}
    path = args.out or os.path.join(REPO_ROOT, "diagnostics", f"student_eval_{time.strftime('%m%d_%H%M')}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
