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
import json
import multiprocessing
import os
import random
import shutil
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
from data.segmentation_pack import PackedRecords, PackedWriter, pack_exists, pack_paths, write_manifest  # noqa: E402

persona_counts = Counter()   # captions per tokenized entry; must be >= 1 and the same everywhere
MASKS_PER_RECORD_CHECK = 4  # decode cap per image record; full decode of every mask is slow
CLIP_SEQ_LEN = 77
CLIP_VOCAB_SIZE = 49408  # openai/clip-vit-base-patch32; same bound the retired LAION verifier used

fails, warns = [], []
MAX_VAL_REMOVAL = 0.2                        # --fix-overlap refuses to drop more than this share of the validation split
OVERLAP = {"shared": 0, "keys": set()}    # filled by the parallel scan: train records that share an image with the validation split, and which validation images
QUIET = False                  # set inside the worker processes of the parallel scan, which hand their findings back instead of printing them
PARALLEL_MIN_RECORDS = 50_000  # below this a packed split is scanned in one process, as before


def fail(msg):
    fails.append(msg)
    if not QUIET:
        print(f"  FAIL  {msg}")


def warn(msg):
    warns.append(msg)
    if not QUIET:
        print(f"  WARN  {msg}")


def ok(msg):
    print(f"  PASS  {msg}")


def check_tokenized(entry, where):
    """entry is known to be tokenized (list of persona lists). Returns True if valid."""
    persona_counts[len(entry)] += 1
    if len(entry) < 1:
        fail(f"{where}: tokenized caption entry is empty")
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
    if not QUIET:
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


def _record_key(rec):
    b = rec.get("image") if rec.get("type") == "image" else rec["frames"][0]["image"]
    return hashlib.sha1(b.encode("ascii")).hexdigest()


class _Slice:
    """records[lo:hi] of a PackedRecords, iterated lazily (a list slice would load the whole range)."""

    def __init__(self, records, lo, hi):
        self.records, self.lo, self.hi = records, lo, hi

    def __len__(self):
        return self.hi - self.lo

    def __iter__(self):
        for i in range(self.lo, self.hi):
            yield self.records[i]


def _scan_chunk(task):
    """Worker: structure scan of one index range of a packed split, plus (when given the validation images' hashes) a count of records that
    share an image with the validation split. Returns everything the parent needs; prints nothing."""
    global QUIET
    QUIET = True
    data_dir, split, lo, hi, val_keys = task
    fails.clear(), warns.clear(), persona_counts.clear()
    part = _Slice(PackedRecords(data_dir, split), lo, hi)
    types, status, bad = scan_schema(part, f"{split}[{lo}:{hi}]")
    shared, matched = 0, set()
    if val_keys:
        for rec in part:
            k = _record_key(rec)
            if k in val_keys:
                shared += 1
                matched.add(k)
    return {"types": dict(types), "status": dict(status), "bad": bad, "fails": list(fails), "personas": dict(persona_counts), "shared": shared,
            "matched": sorted(matched)}


def scan_packed_parallel(data_dir, split, jobs, val_keys=None):
    """The full structure scan (every record) of a big packed split, in `jobs` processes. Returns (types, caption_status, bad, shared_with_val)."""
    n = len(PackedRecords(data_dir, split))
    chunk = max(2000, -(-n // (jobs * 16)))
    tasks = [(data_dir, split, lo, min(n, lo + chunk), val_keys) for lo in range(0, n, chunk)]
    types, status, bad, shared = Counter(), Counter(), 0, 0
    print(f"  scanning {n:,} {split} records in {len(tasks)} chunks on {jobs} processes", flush=True)
    done = 0
    with multiprocessing.Pool(jobs) as pool:
        for r in pool.imap_unordered(_scan_chunk, tasks):
            types.update(r["types"]), status.update(r["status"])
            bad += r["bad"]
            shared += r["shared"]
            OVERLAP["keys"].update(r["matched"])
            persona_counts.update(r["personas"])
            for msg in r["fails"]:
                if len(fails) < 20:
                    fail(msg)
            done += 1
            if done % max(1, len(tasks) // 10) == 0:
                print(f"    {done}/{len(tasks)} chunks", flush=True)
    print(f"  {split}: {n:,} records  types={dict(types)}  bad={bad}")
    print(f"  {split}: caption entries={dict(status)}")
    if bad:
        fail(f"{split}: {bad} structurally bad records in total")
    return types, status, bad, shared


def fix_val_overlap(data_dir, keys):
    """Removes from the validation split every record whose image is also in training (the leak is removed from the small split, the 400 GB training
    pack is untouched). The original validation pack is kept as pack/val_before_overlap_fix.{bin,idx}. Returns how many records were removed."""
    recs = list(PackedRecords(data_dir, "val"))
    keep = [r for r in recs if _record_key(r) not in keys]
    removed = len(recs) - len(keep)
    if not removed:
        return 0
    if removed > MAX_VAL_REMOVAL * len(recs):
        fail(f"{removed} of {len(recs)} validation records have a twin in training (more than {MAX_VAL_REMOVAL:.0%}): this is not a few stray duplicates, so the validation "
             f"split is left as it is. The train/val split itself needs a look.")
        return 0
    b, i = pack_paths(data_dir, "val")
    for src, name in ((b, "val_before_overlap_fix.bin"), (i, "val_before_overlap_fix.idx")):
        dst = os.path.join(os.path.dirname(b), name)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
    w = PackedWriter(data_dir, "val")
    for r in keep:
        w.add(r)
    w.close()
    manifest = {}
    mp = os.path.join(os.path.dirname(b), "manifest.json")
    if os.path.exists(mp):
        with open(mp) as f:
            manifest = json.load(f)
    rin = manifest.get("splits", {}).get("val", {}).get("records_in", len(recs))
    write_manifest(data_dir, {"val": {"count": len(keep), "records_in": rin}}, extra={"val_removed_for_overlap_with_train": removed})
    return removed


def overlap_check(train_recs, val_recs):
    train_keys = {_record_key(r) for r in train_recs}
    overlap = sum(1 for r in val_recs if _record_key(r) in train_keys)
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


def verify_split(data_dir, split, sample_n, rng, jobs=1, val_keys=None):
    """Returns (records, shared_with_val). shared_with_val is None unless the parallel scan ran and was given val_keys."""
    path = os.path.join(data_dir, f"{split}.json.gz")
    if pack_exists(data_dir, split):
        # The packed dataset is what training reads (SegmentationDataset prefers it), and it is read from disk record by
        # record, so a full scan does not need the whole split in memory.
        print(f"\n[{split}] {os.path.join(data_dir, 'pack')} (packed)")
        records = PackedRecords(data_dir, split)
        if len(records) == 0:
            fail(f"{split}: packed split is empty")
            return None, None
        if jobs > 1 and len(records) >= PARALLEL_MIN_RECORDS:
            # Millions of records: read each one in parallel, and test every one against the validation images as it goes (exact, tiny memory).
            _, caption_status, _, shared = scan_packed_parallel(data_dir, split, jobs, val_keys)
            caption_coverage_check(records, split, caption_status)
            decode_check(records, split, sample_n, rng)
            loader_roundtrip(records, split, data_dir, min(64, sample_n), rng)
            return records, (shared if val_keys else None)
    else:
        print(f"\n[{split}] {path}")
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            fail(f"{split}: {path} missing or empty")
            return None, None
        records = read_json_gz(path)
        if not isinstance(records, list) or not records:
            fail(f"{split}: not a non-empty JSON array")
            return None, None
    _, caption_status, _ = scan_schema(records, split)
    caption_coverage_check(records, split, caption_status)
    decode_check(records, split, sample_n, rng)
    loader_roundtrip(records, split, data_dir, min(64, sample_n), rng)
    return records, None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=SEG_LOCAL_DEFAULT_DIR)
    p.add_argument("--decode-sample", type=int, default=300, help="records per split to fully decode")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fix-overlap", action="store_true",
                   help="if training records share an image with the validation split, drop those images from the validation split (instead of failing)")
    p.add_argument("--parallel-min", type=int, default=PARALLEL_MIN_RECORDS, help="smallest packed split (records) that gets the parallel full scan")
    p.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
                   help="processes for the full scan of a big packed split (default: the job's CPUs, else 1)")
    args = p.parse_args()
    globals()["PARALLEL_MIN_RECORDS"] = args.parallel_min

    rng = random.Random(args.seed)
    print(f"Verifying segmentation dataset at {args.data_dir} ({args.jobs} process(es) for the full scan)")
    val_keys = None
    if args.jobs > 1 and pack_exists(args.data_dir, "val") and pack_exists(args.data_dir, "train"):
        val_keys = {_record_key(r) for r in PackedRecords(args.data_dir, "val")}
    train, shared = verify_split(args.data_dir, "train", args.decode_sample, rng, args.jobs, val_keys)
    removed_for_overlap = 0
    if shared and args.fix_overlap and OVERLAP["keys"]:
        removed_for_overlap = fix_val_overlap(args.data_dir, OVERLAP["keys"])
        warn(f"{shared} training record(s) share {len(OVERLAP['keys'])} image(s) with the validation split: removed {removed_for_overlap} validation record(s) "
             f"(original kept as pack/val_before_overlap_fix.*); the training pack is unchanged")
    val, _ = verify_split(args.data_dir, "val", args.decode_sample, rng, args.jobs)

    if train and val:
        print("\n[cross-split]")
        if shared is not None:
            if shared and removed_for_overlap:
                ok(f"train/val: after removing {removed_for_overlap} validation record(s) no image is in both (all {len(train):,} train records were checked)")
            elif shared:
                fail(f"train/val overlap: {shared} train records share an image with val (run with --fix-overlap to drop them from val)")
            else:
                ok(f"train/val: no shared images (all {len(train):,} train records checked against {len(val_keys):,} val images)")
        else:
            overlap_check(train, val)

    if persona_counts:
        print(f"\n[captions per tokenized entry] {dict(persona_counts)}")
        if len(persona_counts) > 1:
            fail(f"entries carry different caption counts {sorted(persona_counts)}; the loader draws from "
                 f"len(captions) per entry, so this would work, but it usually means a partial merge")
    print("\n" + "=" * 60)
    print(f"RESULT: {len(fails)} FAIL, {len(warns)} WARN")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
