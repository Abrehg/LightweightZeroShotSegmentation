"""Full-read integrity and record-count check of the extracted SA-1B / SA-V files. Run on the cluster; standard library only.

data/prep_segmentation.py proves the files match the zips (sizes, CRCs). It does not read inside them. This does, for every file:
  - decompresses the whole gzip stream, so a truncated or corrupted file raises instead of passing (what `--deep` would also catch),
  - checks the JSON array starts with "[" and ends with "]" (the writer finished),
  - counts the records and splits them into image / video, and compares the totals with the numbers in the first data handoff note
    (the SA-V files hold mostly image records, so the comparison is on image + video together).
The full pass parses no JSON, so it is fast: it counts the `"type": "image"|"video"` markers (base64 contains no quotes, and no other
object in a record has a "type" key), one process per file.

It also parses the first --sample records of each kind (image, video) in every file (default 100; the SA-V files hold both) and checks the structure the pipeline relies on: required keys,
masks parallel to captions, every caption still null, mask and image the same size and non-empty (decoded for the first few records,
needs Pillow), video object ids consistent across frames, rep_frame_idx in range. It prints frames and kilobytes per video by SA-V
worker, so a worker whose records are simply smaller can be told apart from one whose file was cut short.

    python data/check_raw_segmentation.py                    # both datasets, 8 processes
    python data/check_raw_segmentation.py --only sav --jobs 5
"""
import argparse
import glob
import gzip
import json
import multiprocessing
import os
SCRATCH_ROOT = os.environ.get("SCRATCH") or os.path.join(os.environ.get("CLUSTER_HOME", ""), "scratch")   # the cluster home comes from .secrets.env (see README)
import re
import sys
import time
import zlib

DEFAULT_SEG_DIR = os.environ.get("SEG_DIR", os.path.join(SCRATCH_ROOT, "segmentation"))
MARKER = re.compile(rb'"type"\s*:\s*"(image|video)"')
OVERLAP = 64                       # longer than any marker, so a marker split across two chunks is still seen once
CHUNK = 16 * 2**20

# From AIMOS_HANDOFF_V2.md: the full pool, 11,255,988 train + 2,000 val records in 30 shards. (The first delivery was a 500,000-record sample;
# check it with --sa1b-train 500000, or a different delivery with its own numbers.) Every shard holds floor or ceil of the total / shards.
SA1B_TRAIN, SA1B_VAL, SA1B_SHARDS = 11_255_988, 2_000, 30
SAV_PER_WORKER = {"sav_worker": 343_006, "sav_worker1": 332_743, "sav_worker2": 332_949, "sav_worker3": 321_231, "sav_worker4": 317_803}


def scan_file(path):
    """Reads the whole gzip stream. Returns {'image': n, 'video': n, 'starts_with': '[', 'ends_with': ']', 'bytes': uncompressed size}
    or {'error': text} if the stream is damaged."""
    counts = {"image": 0, "video": 0}
    first_idx, last_idx, idx = {}, {}, 0           # record position of the first/last image and video, to show how the kinds are laid out
    tail = b""
    first = None
    last = b""
    total = 0
    try:
        with gzip.open(path, "rb") as f:
            while True:
                chunk = f.read(CHUNK)
                if not chunk:
                    break
                if first is None:
                    first = chunk.lstrip()[:1]
                buf = tail + chunk
                for m in MARKER.finditer(buf):
                    if m.end() > len(tail):          # not already counted when it ended inside the previous chunk
                        kind = m.group(1).decode()
                        counts[kind] += 1
                        first_idx.setdefault(kind, idx)
                        last_idx[kind] = idx
                        idx += 1
                tail = buf[-OVERLAP:]
                last = (last + chunk.rstrip())[-8:] if chunk.rstrip() else last
                total += len(chunk)
    except (EOFError, OSError, ValueError, zlib.error) as e:      # EOFError: truncated; OSError/BadGzipFile: bad CRC or header; zlib.error: corrupt deflate data
        return {"error": f"{type(e).__name__}: {e}"}
    return dict(counts, starts_with=(first or b"").decode("ascii", "replace"), ends_with=last[-1:].decode("ascii", "replace"), bytes=total,
                first_index=first_idx, last_index=last_idx)


def _decode(b64):
    import base64
    import io
    from PIL import Image
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def sample_check(path, n, expect=None, decode_first=10):
    """Structure check of the records in a file. Without `expect`: the first n records. With `expect` ({'image': count, 'video': count}
    from the full pass): the first n records of each kind that the file really holds, scanning on as far as needed, because a file can
    keep its images and videos in separate blocks (so the first n records can be all images). Returns {'records' scanned, 'checked',
    'problems', 'decoded', 'stats'}."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data.caption_segmentation import iter_json_array
    problems = []
    series = {"image": {"masks": [], "kib": []}, "video": {"frames": [], "objects": [], "kib": []}}
    seen = {"image": 0, "video": 0}
    need = None if expect is None else {k: (n if expect.get(k, 0) else 0) for k in seen}
    try:
        import PIL  # noqa: F401
        can_decode = True
    except ImportError:
        can_decode = False
    pos = -1

    def bad(msg):
        if len(problems) < 8:
            problems.append(f"record {pos}: {msg}")

    def check_image(rec, do_decode):
        missing = [k for k in ("image", "masks", "captions") if k not in rec]
        if missing:
            return bad(f"missing keys {missing}")
        series["image"]["masks"].append(len(rec["masks"]))
        series["image"]["kib"].append((len(rec["image"]) + sum(len(m) for m in rec["masks"])) / 1024)
        if not rec["masks"]:
            bad("no masks")
        if len(rec["captions"]) != len(rec["masks"]):
            bad("captions not parallel to masks")
        if any(c is not None for c in rec["captions"]):
            bad("a caption is already set (this should be uncaptioned)")
        if do_decode:
            img = _decode(rec["image"])
            for m in rec["masks"][:3]:
                mk = _decode(m).convert("L")
                if mk.size != img.size:
                    bad(f"mask {mk.size} != image {img.size}")
                if mk.getbbox() is None:
                    bad("a mask is empty")

    def check_video(rec, do_decode):
        missing = [k for k in ("frames", "objects") if k not in rec]
        if missing:
            return bad(f"missing keys {missing}")
        series["video"]["frames"].append(len(rec["frames"]))
        series["video"]["objects"].append(len(rec["objects"]))
        series["video"]["kib"].append(sum(len(f["image"]) + sum(len(m["mask"]) for m in f["masks"]) for f in rec["frames"]) / 1024)
        ids = [o.get("object_id") for o in rec["objects"]]
        if not rec["frames"] or not rec["objects"]:
            bad("no frames or no objects")
        if len(set(ids)) != len(ids):
            bad("duplicate object ids")
        for o in rec["objects"]:
            if o.get("captions") is not None:
                bad("a caption is already set (this should be uncaptioned)")
            if not 0 <= o.get("rep_frame_idx", -1) < len(rec["frames"]):
                bad(f"rep_frame_idx {o.get('rep_frame_idx')} outside 0..{len(rec['frames']) - 1}")
        for fr in rec["frames"]:
            if "image" not in fr or "masks" not in fr:
                return bad("a frame lacks image or masks")
            if {m.get("object_id") for m in fr["masks"]} - set(ids):
                return bad("a frame mask names an object that is not in objects")
        if do_decode and rec["frames"] and "image" in rec["frames"][0]:
            fr = rec["frames"][0]
            img = _decode(fr["image"])
            for m in fr["masks"][:2]:
                if _decode(m["mask"]).size != img.size:
                    bad("frame mask size != frame image size")

    try:
        for pos, rec in enumerate(iter_json_array(path)):
            kind = rec.get("type")
            if kind not in seen:
                bad(f"unknown type {kind!r}")
            elif need is None or seen[kind] < need[kind]:
                (check_image if kind == "image" else check_video)(rec, can_decode and seen[kind] < decode_first)
                seen[kind] += 1
            if (need is None and pos + 1 >= n) or (need is not None and all(seen[k] >= need[k] for k in seen)):
                break
    except Exception as e:  # noqa: BLE001 -- report, do not crash the whole run
        problems.append(f"after {pos + 1} records: {type(e).__name__}: {e}")

    def mean(x):
        return round(sum(x) / len(x), 2) if x else None
    return {"records": pos + 1, "checked": seen, "problems": problems, "decoded": can_decode,
            "stats": {"masks_per_image": mean(series["image"]["masks"]), "kib_per_image_record": mean(series["image"]["kib"]),
                      "frames_per_video": mean(series["video"]["frames"]), "objects_per_video": mean(series["video"]["objects"]),
                      "kib_per_video_record": mean(series["video"]["kib"])}}


def _scan(job):
    path, n = job
    t = time.time()
    r = scan_file(path)
    if n and "error" not in r:
        r["sample"] = sample_check(path, n, expect={"image": r["image"], "video": r["video"]})
    r["seconds"] = round(time.time() - t, 1)
    return path, r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seg-dir", default=DEFAULT_SEG_DIR)
    p.add_argument("--only", choices=["sa1b", "sav", "all"], default="all")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--sample", type=int, default=100, help="records per file to parse and structure-check (0 = skip)")
    p.add_argument("--sa1b-train", type=int, default=SA1B_TRAIN, help="expected SA-1B training records in all shards together (default %(default)s)")
    p.add_argument("--sa1b-val", type=int, default=SA1B_VAL, help="expected SA-1B validation records in all shards together (default %(default)s)")
    p.add_argument("--sa1b-shards", type=int, default=SA1B_SHARDS, help="expected number of SA-1B shards (default %(default)s)")
    args = p.parse_args()

    files = []
    if args.only in ("sa1b", "all"):
        files += sorted(glob.glob(os.path.join(args.seg_dir, "raw", "sa1b", "gpu_shards", "shard_*", "*.json.gz")))
    if args.only in ("sav", "all"):
        files += sorted(glob.glob(os.path.join(args.seg_dir, "raw", "sav", "sav_worker*", "*.json.gz")))
    if not files:
        sys.exit(f"No files found under {args.seg_dir}/raw")
    # biggest first, so the long files start at once and the pool stays busy
    files.sort(key=lambda f: -os.path.getsize(f))
    print(f"{len(files)} files, {sum(os.path.getsize(f) for f in files) / 1e9:.1f} GB compressed, {args.jobs} processes", flush=True)

    results = {}
    t0 = time.time()
    with multiprocessing.Pool(args.jobs) as pool:
        for path, r in pool.imap_unordered(_scan, [(f, args.sample) for f in files]):
            results[path] = r
            rel = os.path.relpath(path, os.path.join(args.seg_dir, "raw"))
            print(f"  [{time.time() - t0:6.0f}s] {rel}: " + (f"ERROR {r['error']}" if "error" in r else f"{r['image']} image, {r['video']} video, {r['seconds']}s" + (f", sample problems {len(r['sample']['problems'])}" if r.get("sample", {}).get("problems") else "")), flush=True)

    problems = []
    for path, r in results.items():
        rel = os.path.relpath(path, os.path.join(args.seg_dir, "raw"))
        if "error" in r:
            problems.append(f"{rel}: damaged ({r['error']})")
        elif r["starts_with"] != "[" or r["ends_with"] != "]":
            problems.append(f"{rel}: not a complete JSON array (starts '{r['starts_with']}', ends '{r['ends_with']}')")

    def total(sub, name, kind):
        return sum(r.get(kind, 0) for p_, r in results.items() if sub in p_ and os.path.basename(p_) == name)

    if args.only in ("sa1b", "all"):
        tr, va = total("sa1b", "train.json.gz", "image"), total("sa1b", "val.json.gz", "image")
        print(f"\nSA-1B: train {tr:,} (expected {args.sa1b_train:,}), val {va:,} (expected {args.sa1b_val:,}), {args.sa1b_shards} shards")
        if total("sa1b", "train.json.gz", "video") or total("sa1b", "val.json.gz", "video"):
            problems.append("SA-1B files contain video records")
        if tr != args.sa1b_train or va != args.sa1b_val:
            problems.append(f"SA-1B totals {tr}/{va} differ from {args.sa1b_train}/{args.sa1b_val}")
        for name in ("train.json.gz", "val.json.gz"):
            found = {os.path.basename(os.path.dirname(p_)) for p_ in results if "/sa1b/" in p_ and os.path.basename(p_) == name}
            want = {f"shard_{k:02d}" for k in range(args.sa1b_shards)}
            if found != want:
                problems.append(f"SA-1B {name}: missing shards {sorted(want - found)[:5]}, unexpected {sorted(found - want)[:5]}")
        for path, r in results.items():
            if "/sa1b/" in path and "error" not in r:
                n_exp = args.sa1b_train if path.endswith("train.json.gz") else args.sa1b_val
                lo, hi = n_exp // args.sa1b_shards, -(-n_exp // args.sa1b_shards)
                if not lo <= r["image"] <= hi:
                    problems.append(f"{os.path.relpath(path, args.seg_dir)}: {r['image']} records, expected {lo} or {hi}")
    if args.only in ("sav", "all"):
        print("\nSA-V (train + val per worker; the files hold image records and video records):")
        grand = img_total = vid_total = 0
        for w, expect in SAV_PER_WORKER.items():
            fs = [r for p_, r in results.items() if f"/{w}/" in p_ and "error" not in r]
            im, vd = sum(r["image"] for r in fs), sum(r["video"] for r in fs)
            got = im + vd
            grand, img_total, vid_total = grand + got, img_total + im, vid_total + vd
            flag = "ok" if got == expect else "MISMATCH"
            print(f"  {w:12s} {got:>9,} = {im:>9,} image + {vd:>6,} video ({100 * vd / max(got, 1):4.2f}% video)   handoff {expect:>9,}  {flag}")
            if got != expect:
                problems.append(f"{w}: {got} records, handoff says {expect}")
        print(f"  total {grand:,} = {img_total:,} image + {vid_total:,} video (handoff {sum(SAV_PER_WORKER.values()):,})")
        if img_total > vid_total:
            print(f"  NOTE: the first data handoff note calls these 1,647,732 videos; {100 * img_total / max(grand, 1):.1f}% are records of type 'image'.")
        for path, r in sorted(results.items()):
            if "/sav/" in path and path.endswith("train.json.gz") and "error" not in r and r["video"]:
                fi, li = r["first_index"].get("video"), r["last_index"].get("video")
                print(f"    {os.path.basename(os.path.dirname(path)):12s} videos sit at record positions {fi:,} to {li:,} of {r['image'] + r['video']:,}")

    if args.sample:
        for path, r in sorted(results.items()):
            sm = r.get("sample")
            if sm:
                rel = os.path.relpath(path, os.path.join(args.seg_dir, "raw"))
                problems += [f"{rel}: {pr}" for pr in sm["problems"]]
        if not any(r.get("sample", {}).get("decoded") for r in results.values()):
            print("\nNOTE: Pillow is not installed here, so masks and images were not decoded (structure was still checked).")
        print(f"\nStructure of the first {args.sample} records of each kind per file" + ("" if any(r.get('sample', {}).get('decoded') for r in results.values()) else " (NOT decoded)") + ":")
        for path, r in sorted(results.items()):
            sm = r.get("sample")
            if sm and path.endswith("train.json.gz") and ("sav_worker" in path or path.endswith("shard_00/train.json.gz") or path.endswith("shard_29/train.json.gz")):
                st = sm["stats"]
                print(f"  {os.path.relpath(path, os.path.join(args.seg_dir, 'raw')):38s} checked {sm['checked']['image']} image, {sm['checked']['video']} video; "
                      + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in st.items() if v is not None))

    report_name = "RAW_CHECK.json" if args.only == "all" else f"RAW_CHECK_{args.only}.json"       # a partial run never overwrites the full report
    with open(os.path.join(args.seg_dir, report_name), "w") as f:
        json.dump({"checked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "problems": problems,
                   "files": {os.path.relpath(k, os.path.join(args.seg_dir, "raw")): v for k, v in sorted(results.items())}}, f, indent=1)
    print("\n" + "=" * 60)
    if problems:
        print(f"{len(problems)} PROBLEM(S):")
        for pr in problems:
            print("  -", pr)
        sys.exit(1)
    print("RESULT: every file reads to the end, every array is closed, and every record count matches the handoff")


if __name__ == "__main__":
    main()
