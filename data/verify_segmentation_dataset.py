"""Validate a built segmentation dataset (train.json.gz / val.json.gz) against the
exact contract data/segmentation.py's SegmentationDataset reads, then round-trip a
random sample through the real loader. Run on the cluster (or wherever the dataset
lives) before tearing down the VM/disk that holds it.

Exit code 0 = no FAIL lines. WARN lines are informational (e.g. a caption fraction
below the bar still loads, it just silently degrades to the generic "object" prompt).

  python data/verify_segmentation_dataset.py --data-dir /path/to/segmentation
"""
import argparse
import hashlib
import os
import random
import sys
from collections import Counter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.segmentation import (  # noqa: E402
    SEG_LOCAL_DEFAULT_DIR,
    SAM_adaptive_collate,
    SegmentationDataset,
    decode_seg_image,
    decode_seg_mask,
    is_caption_raw,
    is_caption_tokenized,
)
from data.custom400m import read_json_gz  # noqa: E402

NUM_PERSONAS = 4
MASKS_PER_RECORD_CHECK = 4  # decode cap per image record; full decode of every mask is slow
CLIP_SEQ_LEN = 77
CLIP_VOCAB_SIZE = 49408  # openai/clip-vit-base-patch32; same bound verify_laion_packed.py uses

fails, warns = [], []


def fail(msg):
    fails.append(msg)
    print(f"  FAIL  {msg}")


def warn(msg):
    warns.append(msg)
    print(f"  WARN  {msg}")


def ok(msg):
    print(f"  PASS  {msg}")


def check_tokenized(entry, where):
    """entry is known to be tokenized (list of persona lists). Returns True if valid."""
    if len(entry) != NUM_PERSONAS:
        fail(f"{where}: tokenized caption has {len(entry)} personas, loader indexes 0..{NUM_PERSONAS - 1}")
        return False
    for p, toks in enumerate(entry):
        if not isinstance(toks, list) or len(toks) != CLIP_SEQ_LEN:
            fail(f"{where}: persona {p} token length {len(toks) if isinstance(toks, list) else type(toks)} != {CLIP_SEQ_LEN}")
            return False
        if min(toks) < 0 or max(toks) >= CLIP_VOCAB_SIZE:
            fail(f"{where}: persona {p} token id out of range [0, {CLIP_VOCAB_SIZE})")
            return False
    return True


def scan_schema(records, split):
    """Cheap pass over every record: structure and caption status, no image decoding."""
    types = Counter()
    caption_status = Counter()  # per caption-entry (image masks / video objects)
    bad_records = 0
    for idx, rec in enumerate(records):
        rtype = rec.get("type")
        types[rtype] += 1
        where = f"{split}[{idx}] type={rtype}"

        if rtype == "image":
            missing = [k for k in ("image", "masks", "captions") if k not in rec]
            if missing:
                bad_records += 1
                if bad_records <= 5:
                    fail(f"{where}: missing keys {missing}")
                continue
            masks, captions = rec["masks"], rec["captions"]
            if not masks:
                bad_records += 1
                if bad_records <= 5:
                    fail(f"{where}: no masks")
                continue
            if len(captions) != len(masks):
                bad_records += 1
                if bad_records <= 5:
                    fail(f"{where}: captions ({len(captions)}) not parallel to masks ({len(masks)}); loader indexes captions[i]")
                continue
            for c in captions:
                if c is None:
                    caption_status["none"] += 1
                elif is_caption_raw(c):
                    caption_status["raw_untokenized"] += 1
                elif is_caption_tokenized(c):
                    caption_status["tokenized" if check_tokenized(c, where) else "bad_tokens"] += 1
                else:
                    caption_status["unknown_shape"] += 1

        elif rtype == "video":
            missing = [k for k in ("frames", "objects") if k not in rec]
            if missing or not rec["frames"] or not rec["objects"]:
                bad_records += 1
                if bad_records <= 5:
                    fail(f"{where}: missing keys {missing} or empty frames/objects")
                continue
            object_ids = {o.get("object_id") for o in rec["objects"]}
            for o in rec["objects"]:
                c = o.get("captions")
                if c is None:
                    caption_status["none"] += 1
                elif is_caption_raw(c):
                    caption_status["raw_untokenized"] += 1
                elif is_caption_tokenized(c):
                    caption_status["tokenized" if check_tokenized(c, where) else "bad_tokens"] += 1
                else:
                    caption_status["unknown_shape"] += 1
            for f in rec["frames"]:
                if "image" not in f or "masks" not in f:
                    bad_records += 1
                    if bad_records <= 5:
                        fail(f"{where}: frame missing image/masks")
                    break
                stray = {m.get("object_id") for m in f["masks"]} - object_ids
                if stray:
                    bad_records += 1
                    if bad_records <= 5:
                        fail(f"{where}: frame masks reference object ids not in objects: {sorted(stray)[:3]}")
                    break
        else:
            bad_records += 1
            if bad_records <= 5:
                fail(f"{where}: unknown or missing type")

    if bad_records > 5:
        fail(f"{split}: {bad_records} structurally bad records total (only first 5 shown)")
    print(f"  {split}: {len(records)} records  types={dict(types)}  bad={bad_records}")
    print(f"  {split}: caption entries={dict(caption_status)}")
    return types, caption_status, bad_records


def caption_coverage_check(records, split, caption_status):
    """Loader falls back to a generic 'object' caption when an entry isn't tokenized,
    silently. Report how much of the split actually has usable tokenized captions."""
    total_entries = sum(caption_status.values())
    if total_entries == 0:
        fail(f"{split}: no caption entries at all")
        return
    tok = caption_status.get("tokenized", 0)
    frac = tok / total_entries
    if caption_status.get("raw_untokenized", 0):
        warn(f"{split}: {caption_status['raw_untokenized']} raw (untokenized) caption entries -- the "
             f"tokenization pass did not finish for these; loader treats them as missing")
    if caption_status.get("bad_tokens", 0) or caption_status.get("unknown_shape", 0):
        fail(f"{split}: caption entries with bad token shape/range: "
             f"{caption_status.get('bad_tokens', 0)} bad, {caption_status.get('unknown_shape', 0)} unknown")
    if frac >= 0.95:
        ok(f"{split}: {frac:.1%} of caption entries are tokenized and valid")
    else:
        warn(f"{split}: only {frac:.1%} of caption entries are tokenized; the rest fall back to "
             f"the generic 'object' caption at train time")


def decode_check(records, split, sample_n, rng):
    """Actually decode a random sample of image/masks so corrupt base64 or
    mismatched image/mask sizes surface here, not mid-training."""
    if not records:
        return
    picks = rng.sample(range(len(records)), min(sample_n, len(records)))
    bad = 0
    empty_masks = 0
    for idx in picks:
        rec = records[idx]
        try:
            if rec["type"] == "image":
                img = decode_seg_image(rec["image"])
                for m in rec["masks"][:MASKS_PER_RECORD_CHECK]:
                    mask = decode_seg_mask(m)
                    if mask.shape[-2:] != img.shape[-2:]:
                        raise ValueError(f"mask {tuple(mask.shape)} != image {tuple(img.shape[-2:])}")
                    if mask.sum() == 0:
                        empty_masks += 1
            else:
                for f in rec["frames"][:2]:
                    img = decode_seg_image(f["image"])
                    for m in f["masks"][:1]:
                        mask = decode_seg_mask(m["mask"])
                        if mask.shape[-2:] != img.shape[-2:]:
                            raise ValueError(f"frame mask {tuple(mask.shape)} != image {tuple(img.shape[-2:])}")
        except Exception as e:  # noqa: BLE001 -- report every decode failure, don't stop
            bad += 1
            if bad <= 3:
                fail(f"{split}[{idx}] decode error: {type(e).__name__}: {e}")
    if bad:
        fail(f"{split}: {bad}/{len(picks)} sampled records failed to decode")
    else:
        ok(f"{split}: {len(picks)} sampled records decode with matching image/mask sizes")
    if empty_masks:
        warn(f"{split}: {empty_masks} sampled image masks are entirely empty")


def overlap_check(train_recs, val_recs):
    def key(rec):
        b = rec.get("image") if rec.get("type") == "image" else rec["frames"][0]["image"]
        return hashlib.sha1(b.encode("ascii")).hexdigest()
    train_keys = {key(r) for r in train_recs}
    overlap = sum(1 for r in val_recs if key(r) in train_keys)
    if overlap:
        fail(f"train/val overlap: {overlap} val records share an image with train")
    else:
        ok("train/val: no shared images")


def loader_roundtrip(records, split, data_dir, sample_n, rng):
    ds = SegmentationDataset(split=split, data_dir=data_dir, preloaded_records=records)
    picks = rng.sample(range(len(records)), min(sample_n, len(records)))
    items = [ds[idx] for idx in picks]
    images, masks, texts = SAM_adaptive_collate(items)
    for i, (img, mask, tok) in enumerate(zip(images, masks, texts)):
        # loader shapes: image [1, T, C, H, W], mask [1, T, H, W] (T=1 for image records)
        if img.dim() != 5 or mask.dim() != 4:
            fail(f"{split} loader item {i}: image shape {tuple(img.shape)}, mask shape {tuple(mask.shape)}")
            return
        if tok.shape[-1] != CLIP_SEQ_LEN:
            fail(f"{split} loader item {i}: token length {tok.shape[-1]} != {CLIP_SEQ_LEN}")
            return
    ok(f"{split}: {len(items)} random items pass through SegmentationDataset + SAM_adaptive_collate")


def verify_split(data_dir, split, sample_n, rng):
    path = os.path.join(data_dir, f"{split}.json.gz")
    print(f"\n[{split}] {path}")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        fail(f"{split}: {path} missing or empty")
        return None
    records = read_json_gz(path)
    if not isinstance(records, list) or not records:
        fail(f"{split}: not a non-empty JSON array")
        return None
    _, caption_status, _ = scan_schema(records, split)
    caption_coverage_check(records, split, caption_status)
    decode_check(records, split, sample_n, rng)
    loader_roundtrip(records, split, data_dir, min(64, sample_n), rng)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=SEG_LOCAL_DEFAULT_DIR)
    p.add_argument("--decode-sample", type=int, default=300, help="records per split to fully decode")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = random.Random(args.seed)
    print(f"Verifying segmentation dataset at {args.data_dir}")
    train = verify_split(args.data_dir, "train", args.decode_sample, rng)
    val = verify_split(args.data_dir, "val", args.decode_sample, rng)

    if train and val:
        print("\n[cross-split]")
        overlap_check(train, val)

    print("\n" + "=" * 60)
    print(f"RESULT: {len(fails)} FAIL, {len(warns)} WARN")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
