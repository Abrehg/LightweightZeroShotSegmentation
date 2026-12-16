"""SAM 3 as a FROZEN, PROMPT-ONLY TEACHER for the third student arm (CHANGES.md 7zzr).

SAM 3 (facebookresearch/sam3) is shown the IMAGE and the CAPTION TEXT only. It never sees the dataset's mask. Its answer for each entry (its most confident instance for the text, and
the confidence) is computed once, stored, and never changed: the SAM3-distilled student distills from these fixed masks, as the codistillation student distills from the pipeline's
decoder. The dataset's mask is carried along ONLY to measure afterwards how often SAM 3 agrees with it (`iou_gt`); nothing is selected, filtered or corrected with it here.

It cannot run on the AiMOS cluster (ppc64le, Python 3.9, torch 2.0.1, CUDA 11.8; SAM 3 needs Python 3.12, PyTorch 2.7 and CUDA 12.6 or newer, and gated checkpoints), so the work is in three
steps with a transfer in the middle:

  1. export  (on the cluster, CPU, segEnv)   picks entries of the main pack and of the distillation-only parts and writes them, with the caption text, as a transfer pack
        python data/sam3_labels.py export --out <scratch>/sam3_input --main-count 20000 --rejected-count 20000          # a PILOT: 40,000 entries, about 2 GB
        python data/sam3_labels.py export --out <scratch>/sam3_input_full                                               # everything: 11.2 M entries, about 590 GB (see the notes)
  2. label   (on a GPU machine with Python 3.12 / torch 2.7 / CUDA 12.6 and approved access to the checkpoints; copy data/sam3_labels.py and data/segmentation_pack.py and the transfer pack)
        python data/sam3_labels.py check                                                  # 10 seconds: does the installed sam3 behave as this script expects?
        python data/sam3_labels.py label --input sam3_input --out sam3_labels             # one process per GPU: --worker i --workers N, CUDA_VISIBLE_DEVICES=i
  3. report  (anywhere)
        python data/sam3_labels.py report --out sam3_labels                               # coverage, score and agreement with the dataset's mask, speed, projected cost

Environment for step 2 (once):  conda create -n sam3 python=3.12 && conda activate sam3 && pip install torch==2.7.0 torchvision --index-url https://download.pytorch.org/whl/cu126
  && git clone https://github.com/facebookresearch/sam3 && pip install -e ./sam3 && pip install numpy pillow && hf auth login      (the Hugging Face account needs approved access to facebook/sam3)

What is stored per entry (one record per input record, same order, key = [part, local index] of the training chain: part 0 is the main pack, parts 1 to 30 the distillation-only shards):
  mask      the PNG of SAM 3's highest-scoring instance for the text, or null when it found none above --confidence (the SAM3 student then gets no teacher term for that entry)
  score     its confidence;  n  how many instances it returned above --confidence;  iou_gt  its IoU with the dataset's mask (a diagnostic; never used to choose)
The trainer decides later which entries to trust (a score threshold chosen from `report`), so --confidence is kept low here (0.05) and the threshold stays a training-time choice.
Determinism: no sampling, inference only (bfloat16 autocast on CUDA), one image at a time, the model and package versions are written to label_meta_*.json.

Limits (not measured): the captions are full sentences, SAM 3's prompts are short noun phrases, so the score distribution on these captions is unknown (the pilot shows it); the distillation-only
captions describe cut-outs ('a silhouette of ...', 'a black background with ...'); SAM 3's API was checked against its documentation, not by running it (`check` does that).
"""
import argparse
import base64
import collections
import contextlib
import glob
import io
import json
import math
import os
SCRATCH_ROOT = os.environ.get("SCRATCH") or os.path.join(os.environ.get("CLUSTER_HOME", ""), "scratch")   # the cluster home comes from .secrets.env (see README)
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segmentation_pack import ChainedRecords, PackedRecords, PackedWriter, pack_exists, pack_part_dirs      # noqa: E402  (a sibling file with no heavy imports, so it runs on a bare GPU box)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- small helpers
def _decode_image(b64):
    from PIL import Image
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def _decode_mask(b64):
    from PIL import Image
    return np.array(Image.open(io.BytesIO(base64.b64decode(b64))).convert("L")) > 127


def _encode_mask(mask_bool):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(mask_bool.astype(np.uint8) * 255).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(union) if union else 0.0


def prompt_text(rec):
    """The caption the models are trained with, as written, from the record's audit (the pack keeps only token ids in `captions`, which decode lossily). The audit keeps every caption the
    mask has had: a recaption is ADDED after the first one and is the one in `captions`, so the last recaption wins; without one it is the first caption."""
    checks = ((rec.get("caption_audit") or [None])[0] or {}).get("checks") or [{}]
    new = [c for c in checks if c.get("source") == "recaption"]
    text = (new[-1] if new else checks[0]).get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("a record without a caption text in caption_audit[0]['checks'][0]['text']")
    return text.strip()


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- step 1: export
def plan_entries(seg, rejected_dir, main_count, rejected_count):
    """The training chain (the main pack, then the parts of the rejected entries) and the indices of the entries chosen: all of them (count 0) or a uniform thinning of each group, the same entries
    every time. Returns (chain, sel as a list, number of main entries, number of rejected parts)."""
    if not pack_exists(seg, "train"):
        sys.exit(f"no main pack under {seg}/pack")
    rej_dirs = pack_part_dirs(rejected_dir or os.path.join(seg, "rejected_parts"))
    parts = [PackedRecords(seg, "train")] + [PackedRecords(d, "train") for d in rej_dirs]
    chain = ChainedRecords(parts)
    n_main, n_total = len(parts[0]), len(chain)

    def pick(lo, hi, count):
        n = hi - lo
        if count <= 0 or count >= n:
            return list(range(lo, hi))
        return sorted(set(int(x) for x in np.linspace(lo, hi - 1, count)))
    sel = pick(0, n_main, main_count) + (pick(n_main, n_total, rejected_count) if rej_dirs else [])
    return chain, sel, n_main, len(rej_dirs)


class ChainShard:
    """What `export` writes for one shard, produced on the fly from the training packs (no transfer copy of the images): an iterable of {key, source, text, image, mask} with len()."""

    def __init__(self, chain, idxs):
        self.chain, self.idxs = chain, list(idxs)
        parts = [chain.part_of(i) for i in self.idxs]
        self.keys = np.asarray([(p, i - int(chain._starts[p])) for p, i in zip(parts, self.idxs)], dtype=np.int32).reshape(-1, 2)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, j):
        rec, (part, local) = self.chain[self.idxs[j]], self.keys[j]
        return {"key": [int(part), int(local)], "source": "main" if part == 0 else "rejected", "text": prompt_text(rec), "image": rec["image"], "mask": rec["masks"][0]}

    def __iter__(self):
        for j in range(len(self.idxs)):
            yield self[j]


def cmd_export(args):
    seg = args.seg_dir
    chain, sel, n_main, n_rej_parts = plan_entries(seg, args.rejected_dir, args.main_count, args.rejected_count)
    plan = {"seg_dir": seg, "main_count": args.main_count, "rejected_count": args.rejected_count, "shard_size": args.shard_size, "selected": len(sel), "parts": 1 + n_rej_parts}
    os.makedirs(args.out, exist_ok=True)
    meta_path = os.path.join(args.out, "export_meta.json")
    if os.path.exists(meta_path):
        old = json.load(open(meta_path))
        if {k: old.get(k) for k in plan} != plan:
            sys.exit(f"{meta_path} was written with other settings ({ {k: old.get(k) for k in plan} }); use a new --out")
    json.dump(dict(plan, created=time.strftime("%Y-%m-%d %H:%M:%S")), open(meta_path, "w"), indent=1)
    n_shards = -(-len(sel) // args.shard_size)
    gb = len(sel) * 53e3 / 1e9
    print(f"{len(sel):,} entries selected ({sum(i < n_main for i in sel):,} from the main pack of {n_main:,}, {sum(i >= n_main for i in sel):,} from {n_rej_parts} distillation-only parts) -> {n_shards} shards "
          f"of {args.shard_size}, about {gb:.0f} GB; worker {args.worker}/{args.workers}", flush=True)
    t0, done = time.time(), 0
    for s in range(args.worker, n_shards, args.workers):
        d = os.path.join(args.out, f"shard_{s:04d}")
        if os.path.exists(os.path.join(d, "DONE")):
            continue
        writer, keys = PackedWriter(d, "train"), []
        for i in sel[s * args.shard_size:(s + 1) * args.shard_size]:
            rec = chain[i]
            part = chain.part_of(i)
            local = i - int(chain._starts[part])
            writer.add({"key": [part, local], "source": "main" if part == 0 else "rejected", "text": prompt_text(rec), "image": rec["image"], "mask": rec["masks"][0]})
            keys.append((part, local))
        writer.close()
        np.save(os.path.join(d, "keys.npy"), np.asarray(keys, dtype=np.int32))
        open(os.path.join(d, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        done += len(keys)
        print(f"  shard {s}: {len(keys)} entries ({done / (time.time() - t0):.0f} entries/s)", flush=True)
    print(f"export done: {args.out}", flush=True)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- step 2: label
def sam3_compat_guard():
    import sam3_compat
    return sam3_compat.bf16_import_guard()


class Sam3Backend:
    """The real SAM 3: image + text prompt in, instance masks and scores out (the official `sam3` package, imported lazily so that the rest of this file runs without it).
    `dtype`: fp32 | fp16 | bf16 | auto (bf16 on a GPU of compute capability 8 or more, else fp32: a V100 has no bf16, and fp16 has not been checked against fp32 for this model, see `check --compare-dtypes`).
    `compat`: apply data/sam3_compat.py first (needed on the cluster's PyTorch 2.1.2, changes nothing on a modern torch)."""

    def __init__(self, device, confidence, checkpoint=None, dtype="auto", compat=True, random_weights=False):
        import inspect
        import torch
        self.torch, self.device, self.compat = torch, device, compat
        self.compat_applied = []
        if compat:
            import sam3_compat
            self.compat_applied = sam3_compat.install()
        try:
            with (sam3_compat.bf16_import_guard() if compat else contextlib.nullcontext()):
                from sam3.model_builder import build_sam3_image_model
                from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as e:
            import traceback
            traceback.print_exc()                                            # the whole import chain: which module asked for the missing one
            raise SystemExit(f"SAM 3 could not be imported here: {e}\nSee the header of this file (on the cluster: data/sam3_env.sh builds the environment).") from e
        if compat:
            sam3_compat.drop_stubs()                                         # the import is done; nothing else may see a Triton / pycocotools / psutil that cannot run
            self.compat_applied = self.compat_applied + ["fused MLP replaced in: " + ", ".join(sam3_compat.patch_fused_mlp())]
        params = inspect.signature(build_sam3_image_model).parameters
        kw = {}
        if "device" in params:
            kw["device"] = device
        if checkpoint and "checkpoint_path" in params:
            kw["checkpoint_path"] = checkpoint
        if (checkpoint or random_weights) and "load_from_HF" in params:
            kw["load_from_HF"] = False                                       # a local file (or, for `check --random-weights`, no weights at all: a test of the code path only)
        model = build_sam3_image_model(**kw)
        try:
            self.processor = Sam3Processor(model, device=device, confidence_threshold=confidence)
        except TypeError:
            self.processor = Sam3Processor(model)
            if hasattr(self.processor, "set_confidence_threshold"):
                self.processor.set_confidence_threshold(confidence)
        cap = torch.cuda.get_device_capability()[0] if str(device).startswith("cuda") and torch.cuda.is_available() else 0
        self.dtype = ("bf16" if cap >= 8 else "fp32") if dtype == "auto" else dtype
        try:
            import importlib.metadata as md
            self.version = md.version("sam3")
        except Exception:                                                  # noqa: BLE001
            self.version = "unknown"

    def predict(self, pil_image, text):
        torch = self.torch
        amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.dtype)
        guard = sam3_compat_guard() if self.dtype == "bf16" and self.compat else contextlib.nullcontext()          # bf16 on a V100 is not native: torch 2.1.2 refuses to create the autocast object
        with torch.inference_mode(), guard, torch.autocast("cuda", dtype=amp or torch.float16, enabled=amp is not None and str(self.device).startswith("cuda")):
            state = self.processor.set_image(pil_image)
            out = self.processor.set_text_prompt(state=state, prompt=text)
        masks, scores = out.get("masks"), out.get("scores")
        if masks is None or len(masks) == 0:
            return np.zeros((0,) + pil_image.size[::-1], dtype=bool), np.zeros(0, dtype=np.float32)
        masks = masks.detach().float().cpu().numpy() if hasattr(masks, "detach") else np.asarray(masks)
        scores = scores.detach().float().cpu().numpy() if hasattr(scores, "detach") else np.asarray(scores)
        if masks.ndim == 4:
            masks = masks[:, 0]
        return masks > 0.5, scores.reshape(-1)

    def predict_top(self, pil_image, text):
        """SAM 3's TOP-RANKED candidate whatever its score (CHANGES.md 7zzzj): (mask HxW bool, score). The processor drops every candidate under its confidence threshold, so for this call the
        model's output is cut to its best query before the processor sees it (one mask is then enlarged to the image, not all of them) and the threshold is lifted. The presence score is one
        number per image and prompt, so the best query by its own logit is the best one overall."""
        self._hook_top()
        old = self.processor.confidence_threshold
        self.processor.confidence_threshold, self._top_only = -1.0, True
        try:
            masks, scores = self.predict(pil_image, text)
        finally:
            self.processor.confidence_threshold, self._top_only = old, False
        if len(scores) != 1:
            raise RuntimeError(f"expected SAM 3's one top candidate, got {len(scores)}")
        return masks[0], float(scores[0])

    def _hook_top(self):
        if getattr(self, "_hooked", False):
            return
        model = self.processor.model
        original = model.forward_grounding

        def forward_grounding(*args, **kwargs):
            out = original(*args, **kwargs)
            if not self._top_only:
                return out
            q = int(out["pred_logits"][0, :, 0].argmax())               # [1 image, queries, 1]
            out = dict(out)
            for key in ("pred_logits", "pred_masks", "pred_boxes"):
                out[key] = out[key][:, q:q + 1]
            return out

        model.forward_grounding = forward_grounding
        self._hooked, self._top_only = True, False


class MockBackend:
    """A stand-in for tests (NO SAM 3): deterministic blobs from a hash of the text; ignores everything else, like the real thing ignores the dataset's mask."""
    version = "mock"

    def predict(self, pil_image, text):
        w, h = pil_image.size
        seed = sum(ord(c) * (k + 1) for k, c in enumerate(text)) % (2 ** 31)
        rng = np.random.RandomState(seed)
        n = int(rng.randint(0, 4))
        masks = np.zeros((n, h, w), dtype=bool)
        for k in range(n):
            y0, x0 = rng.randint(0, h // 2), rng.randint(0, w // 2)
            masks[k, y0:y0 + h // 3, x0:x0 + w // 3] = True
        return masks, rng.rand(n).astype(np.float32)

    def predict_top(self, pil_image, text):
        """The stand-in's "top candidate": a small blob with a tiny score; every seventh text gives a blank one, so that the blank case is exercised."""
        w, h = pil_image.size
        seed = sum(ord(c) * (k + 1) for k, c in enumerate(text)) % (2 ** 31)
        mask = np.zeros((h, w), dtype=bool)
        if seed % 7:
            mask[h // 4:h // 2, w // 4:w // 2] = True
        return mask, 0.001


def forced_answer(backend, image, text, gt_mask):
    """For an entry with NO mask (nothing above the confidence floor): SAM 3's top candidate anyway, so that every image / caption pair has a SAM 3 mask. Marked `forced`; `blank` when that mask is
    empty (SAM 3's best guess is "nothing here"). n stays 0: no instance cleared the floor. The dataset's mask is used for the diagnostic iou_gt ONLY."""
    cand, score = backend.predict_top(image, text)
    if cand.shape != gt_mask.shape:
        from PIL import Image
        cand = np.array(Image.fromarray(cand.astype(np.uint8) * 255).resize(gt_mask.shape[::-1], Image.NEAREST)) > 127
    return {"mask": _encode_mask(cand), "score": round(float(score), 6), "n": 0, "iou_gt": round(_iou(cand, gt_mask), 4), "forced": True, "blank": not bool(cand.any())}


def teacher_answer(backend, image, text, gt_mask, select="top1"):
    """SAM 3's answer for one entry. The dataset's mask (gt_mask) is used for the diagnostic iou_gt ONLY."""
    masks, scores = backend.predict(image, text)
    n = int(len(scores))
    if n == 0:
        return {"mask": None, "score": None, "n": 0, "iou_gt": None}
    k = int(np.argmax(scores))                                              # the most confident instance; ties go to the first
    cand = masks[k]
    if cand.shape != gt_mask.shape:
        from PIL import Image
        cand = np.array(Image.fromarray(cand.astype(np.uint8) * 255).resize(gt_mask.shape[::-1], Image.NEAREST)) > 127
    return {"mask": _encode_mask(cand), "score": round(float(scores[k]), 4), "n": n, "iou_gt": round(_iou(cand, gt_mask), 4)}


def make_backend(args):
    if args.backend == "mock":
        return MockBackend()
    return Sam3Backend(args.device, args.confidence, args.checkpoint, dtype=args.dtype, compat=args.compat != "off", random_weights=getattr(args, "random_weights", False))


def cmd_check(args):
    """Minutes on a GPU box: loads SAM 3, asks it about three synthetic pictures and prints what comes back, so that a mismatch with the API (or with an older PyTorch) is found before a long
    run. --random-weights builds the model without its checkpoint (no Hugging Face access needed): the answers are then meaningless, but it proves the code path, memory and speed.
    --compare-dtypes runs the same pictures in fp32, fp16 and bf16 (bf16 is NOT native on a V100: it runs emulated, if at all, and is the numerics the model was released with) and prints how
    much the answers differ from fp32. A mode that fails is reported and the others go on."""
    from PIL import Image, ImageDraw
    be = make_backend(args)
    if hasattr(be, "compat_applied"):
        print(f"compat shims applied: {be.compat_applied or 'none'}; torch {be.torch.__version__}", flush=True)
    pics = []
    for text, box in (("a red square", (30, 40, 120, 130)), ("a white circle", (100, 20, 200, 120)), ("a dog", (10, 10, 60, 60))):
        img = Image.new("RGB", (256, 192), (30, 90, 30))
        ImageDraw.Draw(img).rectangle(box, fill=(220, 30, 30))
        pics.append((text, img))
    results = {}
    modes = ["fp32", "fp16", "bf16"] if args.compare_dtypes and hasattr(be, "dtype") else [None]
    gpu = hasattr(be, "torch") and str(args.device).startswith("cuda")
    for dt in modes:
        tag = dt or getattr(be, "dtype", "mock")
        if dt:
            be.dtype = dt
        try:
            res = []
            for text, img in pics:
                t0 = time.time()
                masks, scores = be.predict(img, text)
                if gpu:
                    be.torch.cuda.synchronize()
                print(f"  [{tag}] prompt {text!r}: {len(scores)} instance(s), scores {np.round(scores, 3).tolist()}, mask array {masks.shape} {masks.dtype}, {time.time() - t0:.2f} s", flush=True)
                res.append((masks, scores))
            t0, reps = time.time(), 5                                      # a timed repeat (the first call includes warm-up)
            for _ in range(reps):
                be.predict(pics[0][1], pics[0][0])
            if gpu:
                be.torch.cuda.synchronize()
                print(f"  [{tag}] {(time.time() - t0) / reps:.2f} s per image (256x192 input, 5 repeats); peak GPU memory {be.torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            else:
                print(f"  [{tag}] {(time.time() - t0) / reps:.2f} s per image (256x192 input, 5 repeats)", flush=True)
            results[dt] = res
        except Exception as e:                                             # noqa: BLE001  one mode failing must not hide the others
            import traceback
            traceback.print_exc()
            print(f"  [{tag}] FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
    if "fp32" in results:
        for other in ("fp16", "bf16"):
            if other in results:
                for (m32, s32), (mo, so), (text, _) in zip(results["fp32"], results[other], pics):
                    if len(s32) and len(so):
                        print(f"  {other} vs fp32 for {text!r}: best score {so.max():.3f} vs {s32.max():.3f}; IoU of the top masks {_iou(mo[int(np.argmax(so))], m32[int(np.argmax(s32))]):.3f}")
                    else:
                        print(f"  {other} vs fp32 for {text!r}: instances {len(so)} vs {len(s32)}")
    if args.compare_dtypes and not results:
        raise SystemExit("every mode failed (see the tracebacks above)")
    if not args.compare_dtypes and not results:
        raise SystemExit("the check failed (see the traceback above)")
    print(f"check done (backend {args.backend}, sam3 version {be.version}). The calls and shapes above are what `label` relies on; a first call is slower than the rest.")


def cmd_label(args):
    if not args.input and not args.seg_dir:
        sys.exit("label needs --input (a transfer pack made by `export`) or --seg-dir (read the entries straight from the training packs: no transfer copy)")
    be = make_backend(args)
    if args.input:
        shards = [(os.path.basename(d), (lambda d=d: (PackedRecords(d, "train"), np.load(os.path.join(d, "keys.npy"))))) for d in sorted(glob.glob(os.path.join(args.input, "shard_*")))]
        plan = {"input": args.input}
    else:
        chain, sel, n_main, n_rej_parts = plan_entries(args.seg_dir, args.rejected_dir, args.main_count, args.rejected_count)
        size = args.shard_size
        n_shards = -(-len(sel) // size)

        def open_chain_shard(k):
            sh = ChainShard(chain, sel[k * size:(k + 1) * size])
            return sh, sh.keys
        shards = [(f"shard_{k:04d}", (lambda k=k: open_chain_shard(k))) for k in range(n_shards)]
        plan = {"seg_dir": args.seg_dir, "main_count": args.main_count, "rejected_count": args.rejected_count, "shard_size": size, "selected": len(sel), "rejected_parts": n_rej_parts}
    if args.shards:                                                        # e.g. "0,4" or "0-3,7": only those shard numbers (a trial on one main and one distillation-only shard)
        want = set()
        for tok in args.shards.split(","):
            lo, _, hi = tok.partition("-")
            want.update(range(int(lo), int(hi or lo) + 1))
        shards = [x for x in shards if int(x[0].split("_")[1]) in want]
    if not shards:
        sys.exit(f"no shards in {args.input or args.seg_dir}" + (f" matching --shards {args.shards}" if args.shards else ""))
    if args.fill_from:                                                     # the same entries in the same shards as the labels being completed, or the copy would pair masks with other entries
        if os.path.abspath(args.fill_from) == os.path.abspath(args.out):
            sys.exit("--fill-from and --out must be different folders (the existing labels are left as they are)")
        src = os.path.join(args.fill_from, "label_plan.json")
        if not os.path.exists(src):
            sys.exit(f"--fill-from {args.fill_from}: no label_plan.json there")
        other = {k: json.load(open(src)).get(k) for k in plan}
        if other != plan:
            sys.exit(f"--fill-from {args.fill_from} was labelled with other settings ({other}) than this run ({plan})")
        plan = dict(plan, fill_from=args.fill_from)
    os.makedirs(args.out, exist_ok=True)
    plan_path = os.path.join(args.out, "label_plan.json")                  # every worker and every resubmit must use the same selection of entries
    if os.path.exists(plan_path):
        old = json.load(open(plan_path))
        if {k: old.get(k) for k in plan} != plan:
            sys.exit(f"{plan_path} was written with other settings ({ {k: old.get(k) for k in plan} }); use a new --out")
    else:
        json.dump(dict(plan, created=time.strftime("%Y-%m-%d %H:%M:%S")), open(plan_path, "w"), indent=1)
    meta = {"backend": args.backend, "sam3_version": getattr(be, "version", None), "confidence": args.confidence, "select": args.select, "device": str(args.device), "dtype": getattr(be, "dtype", None), "compat_shims": getattr(be, "compat_applied", None), "argv": sys.argv,
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import torch
        meta.update(torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception:                                                      # noqa: BLE001
        pass
    json.dump(meta, open(os.path.join(args.out, f"label_meta_worker{args.worker}.json"), "w"), indent=1)
    mine = shards[args.worker::args.workers]
    print(f"worker {args.worker}/{args.workers}: {len(mine)} of {len(shards)} shards; backend {args.backend}", flush=True)
    done_total, errors = 0, 0
    for name, opener in mine:
        od = os.path.join(args.out, name)
        if os.path.exists(os.path.join(od, "DONE")):
            continue
        have = None
        if args.fill_from:
            src = os.path.join(args.fill_from, name)
            if not os.path.exists(os.path.join(src, "DONE")):
                raise SystemExit(f"--fill-from: {src} is not a finished shard")
            have = PackedRecords(src, "train")
        reader, shard_keys = opener()
        if have is not None and (len(have) != len(reader) or not np.array_equal(np.load(os.path.join(args.fill_from, name, "keys.npy")), np.asarray(shard_keys))):
            raise SystemExit(f"--fill-from: {name} there does not hold the same entries as this run's {name}")
        writer = PackedWriter(od, "train")
        t0 = time.time()
        first_errors, new = 0, 0
        for j in range(len(reader)):
            if args.limit and j >= args.limit:                             # --limit is per shard
                break
            old = have[j] if have is not None else None
            if old is not None and old.get("mask") is not None:            # filling: this entry has its mask already, copied as it is (SAM 3 is not asked again)
                writer.add(old)
                continue
            if args.limit_new and new >= args.limit_new:                   # --limit-new: a trial on so many of the missing ones per shard
                break
            rec = reader[j]
            try:
                if have is not None:
                    ans = forced_answer(be, _decode_image(rec["image"]), rec["text"], _decode_mask(rec["mask"]))
                else:
                    ans = teacher_answer(be, _decode_image(rec["image"]), rec["text"], _decode_mask(rec["mask"]), args.select)
            except Exception as e:                                         # noqa: BLE001  one entry must not stop the run; a wrong API must
                errors += 1
                first_errors += 1 if done_total < 100 else 0
                ans = {"mask": None, "score": None, "n": 0, "iou_gt": None, "error": f"{type(e).__name__}: {str(e)[:120]}"}
                if errors <= 3:
                    print(f"  entry {rec['key']}: {ans['error']}", flush=True)
                if first_errors > 30:
                    raise SystemExit("more than 30 of the first 100 entries failed: the SAM 3 API does not match this script; run `check` and read its output")
            writer.add(dict(key=rec["key"], source=rec["source"], **ans))
            done_total += 1
            new += 1
            if new % 500 == 0:
                print(f"  {name}: {new} entries labelled ({j + 1} of the shard done), {new / (time.time() - t0):.1f} entries/s, errors so far {errors}", flush=True)
        n = writer.close()
        np.save(os.path.join(od, "keys.npy"), np.asarray(shard_keys)[:n])
        complete = n == len(reader)                                        # a shard cut short by --limit / --limit-new is marked PARTIAL, so a later full run redoes it instead of skipping it
        info = {"entries": n, "seconds": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        if have is not None:
            info["new"] = new
        open(os.path.join(od, "DONE" if complete else "PARTIAL"), "w").write(json.dumps(info))
        print(f"{name}: {n} entries in {time.time() - t0:.0f} s" + (f", {new} of them newly labelled" if have is not None else "") + ("" if complete else "  (PARTIAL: stopped by the limit)"), flush=True)
    print(f"worker {args.worker} done: {done_total} entries, {errors} errors", flush=True)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- step 3: report
def cmd_report(args):
    marker = lambda d: next((os.path.join(d, m) for m in ("DONE", "PARTIAL") if os.path.exists(os.path.join(d, m))), None)         # noqa: E731
    shards = sorted(d for d in glob.glob(os.path.join(args.out, "shard_*")) if marker(d))
    if not shards:
        sys.exit(f"no finished shards in {args.out}")
    rows, secs, n_entries, n_err = [], 0.0, 0, 0                          # rows keep only the small fields: the masks stay on disk (a full run is 11 M entries)
    n_new = None
    for d in shards:
        info = json.loads(open(marker(d)).read() or "{}")
        secs += info.get("seconds", 0.0)
        n_entries += info.get("entries", 0)
        if "new" in info:
            n_new = (n_new or 0) + info["new"]
        for r in PackedRecords(d, "train"):
            n_err += "error" in r
            rows.append((r["source"], r["mask"] is not None, r["score"], r["n"], r["iou_gt"], r.get("forced", False), r.get("blank", False)))
    f = lambda xs, q: float(np.percentile(xs, q)) if len(xs) else float("nan")                  # noqa: E731
    rate = (n_entries if n_new is None else n_new) / max(secs, 1e-9)
    print(f"{len(rows):,} entries in {len(shards)} shards; errors {n_err}; " + ("" if n_new is None else f"{n_new:,} newly labelled (the rest copied); ")
          + f"speed {rate:.2f} {'entries' if n_new is None else 'new entries'}/s per process (summed over the shards' own timings)")
    for src in ("main", "rejected"):
        rs = [r for r in rows if r[0] == src]
        if not rs:
            continue
        got = [r for r in rs if r[1]]
        sc = [r[2] for r in got]
        iou = [r[4] for r in got]
        print(f"\n== {src}: {len(rs):,} entries; with a SAM 3 mask {len(got):,} ({100 * len(got) / len(rs):.0f}%); instances returned: mean {np.mean([r[3] for r in rs]):.2f}")
        forced = [r for r in got if r[5]]
        if forced:
            solid = [r for r in forced if not r[6]]
            print(f"   forced (SAM 3's top candidate, nothing above the floor): {len(forced):,}; blank mask {100 * (1 - len(solid) / len(forced)):.0f}%; IoU with the dataset's mask >= 0.5: "
                  f"{100 * np.mean([r[4] >= 0.5 for r in forced]):.0f}% of them" + (f", {100 * np.mean([r[4] >= 0.5 for r in solid]):.0f}% of the non-blank; median IoU of the non-blank {f([r[4] for r in solid], 50):.2f}" if solid else ""))
        if got:
            print(f"   score: p10 {f(sc, 10):.2f}  median {f(sc, 50):.2f}  p90 {f(sc, 90):.2f};  IoU with the dataset's mask (diagnostic): median {f(iou, 50):.2f}, mean {np.mean(iou):.2f}")
            print(f"   {'score >=':>9} {'entries kept':>13} {'share of all':>13} {'median IoU w/ dataset mask':>27} {'share IoU >= 0.5':>17}")
            for t in (0.0, 0.05, 0.3, 0.5, 0.7, 0.9):
                k = [r for r in got if r[2] >= t]
                if k:
                    print(f"   {t:9.2f} {len(k):13,d} {100 * len(k) / len(rs):12.0f}% {f([r[4] for r in k], 50):27.2f} {100 * np.mean([r[4] >= 0.5 for r in k]):16.0f}%")
    per_s = 0 if n_new is not None else n_entries / max(secs, 1e-9)           # a fill copies most entries, so no full-run projection from it
    if per_s > 0:
        full = 11_210_922
        print(f"\nAt {per_s:.1f} entries/s per GPU, all {full:,} entries would take about {full / per_s / 3600:.0f} GPU-hours on this kind of GPU ({full / per_s / 3600 / 30:.0f} hours on 30 of them).")


def cmd_compare(args):
    """Two label outputs on the same entries (e.g. fp32 and fp16 of the same pilot): how often the same entries get a mask, how close the masks are, how the scores differ."""
    def load(root):
        out = {}
        for d in sorted(glob.glob(os.path.join(root, "shard_*"))):
            if not (os.path.exists(os.path.join(d, "DONE")) or os.path.exists(os.path.join(d, "PARTIAL"))):
                continue
            for r in PackedRecords(d, "train"):
                out[tuple(r["key"])] = r
        return out
    a, b = load(args.a), load(args.b)
    keys = sorted(set(a) & set(b))
    if not keys:
        sys.exit("no entry in both outputs")
    both = [k for k in keys if a[k]["mask"] is not None and b[k]["mask"] is not None]
    ious = [_iou(_decode_mask(a[k]["mask"]), _decode_mask(b[k]["mask"])) for k in both]
    ds = [abs(a[k]["score"] - b[k]["score"]) for k in both]
    only_a = sum(1 for k in keys if a[k]["mask"] is not None and b[k]["mask"] is None)
    only_b = sum(1 for k in keys if a[k]["mask"] is None and b[k]["mask"] is not None)
    f = lambda xs, q: float(np.percentile(xs, q)) if len(xs) else float("nan")                  # noqa: E731
    print(f"{len(keys)} entries in both outputs; a mask in both: {len(both)}; only in A: {only_a}; only in B: {only_b}")
    if both:
        print(f"mask IoU between A and B: mean {np.mean(ious):.3f}, median {f(ious, 50):.3f}, p5 {f(ious, 5):.3f}, share >= 0.9: {100 * np.mean([x >= 0.9 for x in ious]):.0f}%, share < 0.5: {100 * np.mean([x < 0.5 for x in ious]):.1f}%")
        print(f"|score A - score B|: mean {np.mean(ds):.4f}, p95 {f(ds, 95):.4f}, max {max(ds):.4f}")
    for t in (0.5,):
        ua = {k for k in keys if a[k]["score"] is not None and a[k]["score"] >= t}
        ub = {k for k in keys if b[k]["score"] is not None and b[k]["score"] >= t}
        print(f"entries with score >= {t}: A {len(ua)}, B {len(ub)}, in both {len(ua & ub)} (the set of entries that would train the SAM3 student)")


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="(cluster, CPU) pick entries and write the transfer pack")
    e.add_argument("--seg-dir", default=os.environ.get("SEG_DIR", os.path.join(SCRATCH_ROOT, "segmentation")))
    e.add_argument("--rejected-dir", default=None, help="default <seg-dir>/rejected_parts")
    e.add_argument("--out", required=True)
    e.add_argument("--main-count", type=int, default=0, help="about this many entries of the main pack, spread uniformly (0 = all 7,081,185)")
    e.add_argument("--rejected-count", type=int, default=0, help="the same for the distillation-only entries (0 = all 4,129,737)")
    e.add_argument("--shard-size", type=int, default=5000)
    e.add_argument("--worker", type=int, default=0)
    e.add_argument("--workers", type=int, default=1, help="this process writes every workers-th shard")
    e.set_defaults(fn=cmd_export)

    def backend_args(q):
        q.add_argument("--backend", choices=("sam3", "mock"), default="sam3", help="mock = a test stand-in, NOT SAM 3")
        q.add_argument("--device", default="cuda")
        q.add_argument("--confidence", type=float, default=0.05, help="lowest instance confidence SAM 3 returns (the training-time threshold is chosen later from `report`)")
        q.add_argument("--checkpoint", default=None, help="a local SAM 3 checkpoint file (sam3.pt); default: the package downloads it with your Hugging Face login")
        q.add_argument("--dtype", choices=("auto", "fp32", "fp16", "bf16"), default="auto", help="auto = bf16 on a GPU of compute capability 8+, else fp32 (a V100 has no bf16)")
        q.add_argument("--compat", choices=("auto", "off"), default="auto", help="apply data/sam3_compat.py (needed on an old PyTorch such as the cluster's 2.1.2; a no-op on a modern one)")
    c = sub.add_parser("check", help="(GPU box) does the installed sam3 behave as this script expects?")
    backend_args(c)
    c.add_argument("--random-weights", action="store_true", help="build the model without a checkpoint (no Hugging Face access needed): tests the code path, memory and speed, not the answers")
    c.add_argument("--compare-dtypes", action="store_true", help="also run fp32 and fp16 and print how much they differ")
    c.set_defaults(fn=cmd_check)
    lb = sub.add_parser("label", help="(GPU box) run SAM 3 on the transfer pack, prompt only")
    backend_args(lb)
    lb.add_argument("--input", default=None, help="a transfer pack made by `export`")
    lb.add_argument("--seg-dir", default=None, help="instead of --input: read the entries straight from the training packs (this folder's pack/ and rejected_parts/): no transfer copy")
    lb.add_argument("--rejected-dir", default=None, help="with --seg-dir: default <seg-dir>/rejected_parts")
    lb.add_argument("--main-count", type=int, default=0, help="with --seg-dir: about this many entries of the main pack, spread uniformly (0 = all)")
    lb.add_argument("--rejected-count", type=int, default=0, help="with --seg-dir: the same for the rejected parts (0 = all)")
    lb.add_argument("--shard-size", type=int, default=5000, help="with --seg-dir: entries per output shard")
    lb.add_argument("--out", required=True)
    lb.add_argument("--select", choices=("top1",), default="top1")
    lb.add_argument("--worker", type=int, default=0)
    lb.add_argument("--workers", type=int, default=1, help="this process takes every workers-th shard (one process per GPU)")
    lb.add_argument("--limit", type=int, default=0, help="at most this many entries from each shard (a trial; such a shard is marked PARTIAL and a later full run redoes it)")
    lb.add_argument("--fill-from", default=None, help="finished labels to COMPLETE: entries with a mask are copied, for the others SAM 3's top candidate is kept whatever its score (written to --out)")
    lb.add_argument("--limit-new", type=int, default=0, help="with --fill-from: at most this many newly labelled entries per shard (a trial; the shard is PARTIAL)")
    lb.add_argument("--shards", default=None, help="only these shard numbers, e.g. 0,4 or 0-3 (default: all)")
    lb.set_defaults(fn=cmd_label)
    cp = sub.add_parser("compare", help="two label outputs on the same entries (fp32 vs fp16): mask and score differences")
    cp.add_argument("--a", required=True)
    cp.add_argument("--b", required=True)
    cp.set_defaults(fn=cmd_compare)
    r = sub.add_parser("report", help="coverage, score, agreement with the dataset's mask, speed")
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_report)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
