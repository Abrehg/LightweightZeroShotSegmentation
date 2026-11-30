"""Merge verified, tokenized shards into the dataset the training loader reads, dropping everything that is not usable.

Input   one or more shard directories, each holding val.json.gz and train.json.gz after: generate -> judge -> tokenize
        (default: <seg-dir>/verified/sa1b/shard_*)
Output  <out-dir>/pack/{val,train}.bin + .idx      disk-backed records; SegmentationDataset picks them up automatically
        <out-dir>/{val,train}.json.gz              only with --json (a plain JSON array; loads whole into memory, so use for small checks)

Two things can be done on the fly, so the judged shards are read once and left untouched (no separate re-threshold or tokenize pass over 640 GB):
  --coherent-min X --background-max Y   re-decide every caption from the judge probabilities stored in caption_audit (looser thresholds than the judging
                                        run restore captions it had rejected; their text is kept in the audit)
  --tokenize                            turn raw-text captions into CLIP token ids as they are written
  --recaptioned ROOT                    read the overlay data/recaption_rejected.py wrote (ROOT/shard_NN/{val,train}.json.gz, next to each input shard, record for record)
                                        and give a rejected mask the caption from the whole picture. Only a mask that is STILL rejected at the thresholds in use is
                                        filled (a looser threshold that restores the first caption wins); the first check stays in caption_audit and the new one is added.
  --rejected-originals                  build the DISTILLATION-ONLY pack (CHANGES.md 7zzn) instead: a record for every mask whose caption was REJECTED, with the first captioner's
                                        original (rejected) text as its caption, tokenized, and "distill_only": true on the record; masks that were kept are left out (they are in
                                        the main pack). Needs --tokenize and --splits train; not combinable with --coherent-min / --recaptioned. Captions whose text is not a
                                        usable prompt (reasons repetition, non_ascii, too_short; about 1%) are left out.
The big run uses one process per shard (data/finalize_parallel.sh; data/rejected_pack.sh for the distillation-only pack) and data/merge_packs.py joins the per-shard packs.

Per record, kept as-is only where it is usable:
  image   masks whose caption is tokenized stay; masks with a rejected (null) caption are removed along with their entries in
          captions / sam3_masks / caption_audit; an image left with no usable mask is dropped
  video   objects whose caption is tokenized stay (and their per-frame masks); other objects are removed; a video left with
          no object is dropped
A caption that is still raw text means the tokenize step was skipped: the loader ignores raw text and would quietly train on the
generic "object" prompt, so this stops with an error unless --drop-raw is given (then those masks are removed like rejected ones).

    python data/finalize_segmentation.py                                  # all SA-1B shards -> <seg-dir>/pack
    python data/finalize_segmentation.py --inputs A/shard_* B/shard_*      # SA-1B and SA-V together
    python data/finalize_segmentation.py --json                            # also write train.json.gz / val.json.gz
"""
import argparse
import collections
import glob
import gzip
import json
import os
import sys
import time

PROGRESS_EVERY = 100_000          # records read between progress lines (a full-pool run is 11 million records and hours long)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.caption_segmentation import DEFAULT_SEG_DIR, is_raw, iter_json_array  # noqa: E402
from data.recaption_rejected import apply_overlay  # noqa: E402
from data.segmentation_pack import PackedRecords, PackedWriter, write_manifest  # noqa: E402


def is_tokenized(entry):
    return isinstance(entry, list) and len(entry) > 0 and isinstance(entry[0], list)


class RawCaptionError(Exception):
    pass


# Reasons that mean the text itself is not a usable prompt (a repeated word, characters outside ASCII, fewer than two words): such a caption is left out of the distillation-only pack.
# 'cutout' / 'background' (wording about silhouettes and backgrounds) and the judge's 'incoherent' / 'background' are kept: the decoder segments those masks from those captions (CHANGES.md 7zzl).
DEGENERATE_REASONS = frozenset({"repetition", "non_ascii", "too_short"})


def rejected_originals_record(rec, stats):
    """In place: the distillation-only version of a verified record. A mask whose caption was kept is removed (it is in the main pack); a mask whose caption was rejected gets the
    ORIGINAL text, kept in caption_audit[slot]['checks'][0]['text'], as a raw caption (the --tokenize step that follows turns it into CLIP ids); the record is marked
    distill_only. A rejected mask without a text, or with a degenerate one, is removed like a kept one. Video records are removed (the pool is SA-1B)."""
    if rec.get("type") != "image":
        stats["video_records_left_out"] += 1
        for o in rec.get("objects", []):
            o["captions"] = None
        return
    audits = rec.get("caption_audit") or []
    for i, cap in enumerate(rec["captions"]):
        stats["masks_in"] += 1
        if cap is not None:
            rec["captions"][i] = None
            stats["kept_masks_left_to_the_main_pack"] += 1
            continue
        checks = ((audits[i] if i < len(audits) else None) or {}).get("checks") or []
        if not checks:
            stats["masks_never_captioned"] += 1              # an SA-1B image has about 7 masks and only one was captioned: the rest have no audit (job 4937093 counted them as 'rejected_without_text')
            continue
        text = checks[0].get("text")
        if not isinstance(text, str) or not text.strip():
            stats["rejected_without_text"] += 1              # a rejected caption whose text was not kept (none in the real run)
            continue
        bad = DEGENERATE_REASONS & {r for c in checks for r in c.get("reasons", [])}
        if bad:
            stats["left_out_" + "+".join(sorted(bad))] += 1
            continue
        rec["captions"][i] = [text.strip()]
        stats["rejected_originals_used"] += 1
    rec["distill_only"] = True


def prune_record(rec, stats, drop_raw):
    """Returns the pruned record, or None if nothing usable is left. Updates stats in place."""
    if rec["type"] == "image":
        caps = rec["captions"]
        stats["masks_in"] += len(caps)
        for c in caps:
            if is_raw(c):
                if not drop_raw:
                    raise RawCaptionError("raw-text caption found; run the tokenize step first")
                stats["raw_dropped"] += 1
        keep = [i for i, c in enumerate(caps) if is_tokenized(c)]
        stats["masks_kept"] += len(keep)
        if not keep:
            return None
        if len(keep) < len(caps):
            rec["masks"] = [rec["masks"][i] for i in keep]
            rec["captions"] = [caps[i] for i in keep]
            for key in ("sam3_masks", "caption_audit"):
                if key in rec and rec[key] is not None:
                    rec[key] = [rec[key][i] for i in keep]
        return rec
    stats["objects_in"] += len(rec["objects"])
    for o in rec["objects"]:
        if is_raw(o["captions"]):
            if not drop_raw:
                raise RawCaptionError("raw-text caption found; run the tokenize step first")
            stats["raw_dropped"] += 1
    kept = [o for o in rec["objects"] if is_tokenized(o["captions"])]
    stats["objects_kept"] += len(kept)
    if not kept:
        return None
    if len(kept) < len(rec["objects"]):
        ids = {o["object_id"] for o in kept}
        rec["objects"] = kept
        for frame in rec["frames"]:
            frame["masks"] = [m for m in frame["masks"] if m["object_id"] in ids]
    return rec


def finalize(inputs, out_dir, write_json, drop_raw, splits=("val", "train"), transform=None, overlay_root=None, overlay_stats=None, extra_manifest=None):
    """transform(rec, overlay), if given, runs on each record before it is pruned (re-threshold, recaption overlay, tokenize). With overlay_root, `overlay` is the
    record of <overlay_root>/<shard folder name>/<split>.json.gz that belongs to this record (same order, checked); otherwise None."""
    summary = {}
    for split in splits:
        stats = {"records_in": 0, "records_out": 0, "masks_in": 0, "masks_kept": 0, "objects_in": 0, "objects_kept": 0,
                 "raw_dropped": 0, "inputs": {}}
        writer = PackedWriter(out_dir, split)
        t_split = time.time()
        json_tmp = json_f = None
        if write_json:
            json_tmp = os.path.join(out_dir, f"{split}.json.gz.part{os.getpid()}")
            json_f = gzip.open(json_tmp, "wt", encoding="utf-8")
            json_f.write("[")
        try:
            for d in inputs:
                path = os.path.join(d, f"{split}.json.gz")
                if not os.path.exists(path):
                    raise FileNotFoundError(f"{path} not found (is that shard finished? generate, judge and tokenize must all be done)")
                before = stats["records_out"]
                ov_iter = None
                if overlay_root:
                    ov_path = os.path.join(overlay_root, os.path.basename(d.rstrip("/")), f"{split}.json.gz")
                    if not os.path.exists(ov_path):
                        raise FileNotFoundError(f"{ov_path} not found (is that shard recaptioned? run data/recaption_rejected.py on it, or leave out --recaptioned)")
                    ov_iter = iter_json_array(ov_path)
                for rec in iter_json_array(path):
                    stats["records_in"] += 1
                    if stats["records_in"] % PROGRESS_EVERY == 0:
                        el = time.time() - t_split
                        print(f"[{split}] {stats['records_in']:,} records read, {stats['records_out']:,} kept ({stats['records_in'] / max(el, 1e-6):.0f} records/s, "
                              f"{el / 60:.0f} min so far; at {os.path.basename(d)})", flush=True)
                    ov = None
                    if ov_iter is not None:
                        ov = next(ov_iter, None)
                        if ov is None:
                            raise RuntimeError(f"{ov_path} has fewer records than {path}: the overlay is incomplete, or from another copy of the shard")
                    if transform is not None:
                        transform(rec, ov)
                    out = prune_record(rec, stats, drop_raw)
                    if out is None:
                        continue
                    writer.add(out)
                    if json_f is not None:
                        json_f.write(("," if stats["records_out"] else "") + json.dumps(out))
                    stats["records_out"] += 1
                if ov_iter is not None and next(ov_iter, None) is not None:
                    raise RuntimeError(f"{ov_path} has more records than {path}: the overlay is from another copy of the shard")
                stats["inputs"][d] = stats["records_out"] - before
            n = writer.close()
            if json_f is not None:
                json_f.write("]")
                json_f.close()
                os.replace(json_tmp, os.path.join(out_dir, f"{split}.json.gz"))
        except BaseException:
            writer._f.close()
            for tmp in (writer._tmp_bin, json_tmp):
                if tmp and os.path.exists(tmp):
                    os.remove(tmp)
            if json_f is not None:
                json_f.close()
            raise
        check = PackedRecords(out_dir, split)
        if len(check) != n or (n and check[n - 1]["type"] not in ("image", "video")):
            raise RuntimeError(f"read-back of pack/{split} does not match what was written")
        summary[split] = stats
        print(f"[{split}] {stats['records_in']} records in -> {stats['records_out']} out "
              f"(masks {stats['masks_kept']}/{stats['masks_in']}, objects {stats['objects_kept']}/{stats['objects_in']})", flush=True)
    write_manifest(out_dir, {s: {"count": summary[s]["records_out"], "records_in": summary[s]["records_in"]} for s in summary},
                   extra={"inputs": sorted({d for s in summary for d in summary[s]["inputs"]}), "drop_raw": bool(drop_raw),
                          "built_by": "data/finalize_segmentation.py",
                          **({"recaptioned_from": overlay_root, "recaptions": dict(overlay_stats or {})} if overlay_root else {}),
                          **(extra_manifest() if extra_manifest else {})})
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seg-dir", default=DEFAULT_SEG_DIR)
    p.add_argument("--inputs", nargs="+", default=None, help="shard directories (default: <seg-dir>/verified/sa1b/shard_*)")
    p.add_argument("--out-dir", default=None, help="default: --seg-dir")
    p.add_argument("--json", action="store_true", help="also write plain train.json.gz / val.json.gz")
    p.add_argument("--drop-raw", action="store_true", help="remove raw-text captions instead of stopping")
    p.add_argument("--tokenize", action="store_true", help="tokenize raw-text captions (CLIP, 77 ids) while writing, instead of requiring a separate tokenize pass")
    p.add_argument("--coherent-min", type=float, default=None, help="re-decide captions from the stored judge probabilities (needs --background-max too)")
    p.add_argument("--background-max", type=float, default=None)
    p.add_argument("--recaptioned", default=None, metavar="ROOT", help="overlay folder from data/recaption_rejected.py (ROOT/shard_NN next to each input shard)")
    p.add_argument("--splits", default="val,train", help="which splits to write (default both; the distillation-only pack is train only)")
    p.add_argument("--rejected-originals", action="store_true", help="build the distillation-only pack: the rejected masks with their ORIGINAL captions (needs --tokenize and --splits train)")
    args = p.parse_args()
    if args.rejected_originals:
        if not args.tokenize or args.splits != "train" or args.coherent_min is not None or args.recaptioned:
            sys.exit("--rejected-originals needs --tokenize and --splits train, and cannot be combined with --coherent-min / --recaptioned.")
    if (args.coherent_min is None) != (args.background_max is None):
        sys.exit("--coherent-min and --background-max go together.")

    inputs = sorted(args.inputs) if args.inputs else sorted(glob.glob(os.path.join(args.seg_dir, "verified", "sa1b", "shard_*")))
    if not inputs:
        sys.exit("No shard directories found. Pass --inputs, or run the judge step first.")
    out_dir = args.out_dir or args.seg_dir
    print(f"{len(inputs)} input directories -> {out_dir}/pack", flush=True)
    steps = []
    if args.coherent_min is not None:
        from data.judge_captions import rethreshold_record
        thresholds = {"coherent_min": args.coherent_min, "background_max": args.background_max}
        rstats = {"tokenized_skipped": 0}
        steps.append(lambda rec, ov: rethreshold_record(rec, thresholds, rstats))
        print(f"re-deciding captions at coherent >= {args.coherent_min}, background <= {args.background_max}", flush=True)
    ostats = collections.Counter(offered=0, applied=0, unusable=0, already_kept=0)
    if args.recaptioned:
        steps.append(lambda rec, ov: apply_overlay(rec, ov, ostats))             # after the re-threshold (only still-rejected slots are filled), before tokenizing
        print(f"recaptions from {args.recaptioned}", flush=True)
    rstats = collections.Counter()
    if args.rejected_originals:
        steps.append(lambda rec, ov: rejected_originals_record(rec, rstats))          # before the tokenize step: it turns the raw originals into ids
        print("distillation-only pack: rejected masks with their original captions", flush=True)
    if args.tokenize:
        from data.caption_segmentation import tokenize_record
        from models.clip_model import CLIPTokenize
        tokenize_fn = lambda text: CLIPTokenize(text).squeeze(0).tolist()      # noqa: E731
        steps.append(lambda rec, ov: tokenize_record(rec, tokenize_fn))
    transform = (lambda rec, ov: [f(rec, ov) for f in steps]) if steps else None
    t0 = time.time()
    try:
        finalize(inputs, out_dir, args.json, args.drop_raw, splits=tuple(x for x in args.splits.split(",") if x), transform=transform, overlay_root=args.recaptioned, overlay_stats=ostats,
                 extra_manifest=(lambda: {"distill_only": True, "rejected_originals": dict(rstats)}) if args.rejected_originals else None)
    except RawCaptionError as e:
        sys.exit(f"{e}. Tokenize every shard (python data/caption_segmentation.py --mode tokenize --dst-dir <shard dir>) "
                 f"and re-run, or pass --drop-raw to remove those masks.")
    if args.recaptioned:
        print(f"recaptions: {dict(ostats)} (offered = new captions in the overlay; applied = put into a still-rejected mask; unusable = failed the rules; "
              f"already_kept = the first caption was restored by the thresholds)", flush=True)
    if args.rejected_originals:
        print(f"rejected originals: {dict(rstats)}", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
