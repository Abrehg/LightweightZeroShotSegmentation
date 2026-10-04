# build_seg_subset.py
#
# Streams a (possibly very large) segmentation pool.jsonl.gz -- the output of
# populate_segmentation_dataset.py's download/process stage -- in one sequential
# pass, keeps a uniform random sample of --train-size + --val-size records
# (reservoir sampling, seeded), and writes train.json.gz / val.json.gz as gzip
# JSON arrays in the exact on-disk spec data/segmentation.py's SegmentationDataset
# reads. Memory is bounded by the sample size, not the pool size, so this works on
# the full multi-hundred-GB pool where populate_segmentation_dataset.py's
# rebuild_split (which loads the whole pool into RAM) cannot.
#
# Run this where the pool file lives (the cluster), not over a network mount.
#
#   python data/build_seg_subset.py \
#       --pool /gpfs/u/scratch/ZSIS/ZSISsrtk/FINAL_pool.jsonl.gz \
#       --out-dir /gpfs/u/home/ZSIS/ZSISsrtk/scratch/segmentation \
#       --train-size 20000 --val-size 2000
#
# Multiple --pool files are read in order as one stream (e.g. per-shard pools).
#
# Damaged data: populate_segmentation_dataset.py appends each record as its own
# gzip member, so a corrupt member (a process killed mid-append, or a bad copy or
# merge) only costs the records inside that member. By default this skips each
# damaged member, resumes at the next gzip header, and reports how many members
# and which byte offsets were skipped. Pass --strict to abort on the first one.

import argparse
import gzip
import json
import os
import random
import sys
import zlib

GZIP_MAGIC = b"\x1f\x8b\x08"
CHUNK = 1 << 22  # 4 MiB reads
IMAGE_PREFIX = '{"type": "image"'
VIDEO_PREFIX = '{"type": "video"'


def write_json_gz(path, records):
    """Write records as a gzip JSON array, atomically (write to tmp, then rename)."""
    tmp_path = path + f".tmp{os.getpid()}"
    with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
        json.dump(records, f)
    os.replace(tmp_path, path)


def iter_member_lines(path, stats, strict):
    """Yields text lines from a multi-member gzip file. A member that fails to
    decompress (bad deflate block, CRC mismatch, or a truncated tail) is skipped
    and counted in stats; decoding resumes at the next gzip header. Each member's
    lines are emitted only once the whole member decompresses cleanly, so a bad
    member never contributes a partial record."""
    with open(path, "rb") as f:
        buf = f.read(CHUNK)
        while True:
            if not buf:
                buf = f.read(CHUNK)
                if not buf:
                    return
            start = buf.find(GZIP_MAGIC)
            if start < 0:
                tail = buf[-2:]
                more = f.read(CHUNK)
                if not more:
                    return
                buf = tail + more
                continue
            buf = buf[start:]

            dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
            consumed = [buf]
            out = []
            try:
                out.append(dec.decompress(buf))
                while not dec.eof:
                    more = f.read(CHUNK)
                    if not more:
                        raise EOFError("member ends before the gzip trailer")
                    consumed.append(more)
                    out.append(dec.decompress(more))
                text = b"".join(out).decode("utf-8")
            except (zlib.error, EOFError, UnicodeDecodeError) as e:
                offset = f.tell() - sum(len(c) for c in consumed)
                stats["bad_members"] += 1
                if len(stats["bad_offsets"]) < 10:
                    stats["bad_offsets"].append(offset)
                if strict:
                    sys.exit(f"Corrupt gzip member at byte offset {offset} in {path} "
                             f"({type(e).__name__}: {e}). --strict is set; aborting.")
                # Resume the header search one byte past this member's start, using
                # every byte read so far so a good member hidden inside the bad
                # region's read chunks isn't lost.
                buf = b"".join(consumed)[1:]
                continue
            buf = dec.unused_data
            for line in text.split("\n"):
                if line.strip():
                    yield line.strip()


def reservoir_sample(pool_paths, k, seed, strict):
    """Algorithm R over the lines of all pool files. Keeps raw lines so records
    that aren't selected are never JSON-parsed. Returns (sample, stats)."""
    rng = random.Random(seed)
    sample = []
    stats = {"scanned": 0, "image": 0, "video": 0, "other": 0,
             "bad_members": 0, "bad_offsets": [], "bad_json_in_sample": 0}

    for path in pool_paths:
        print(f"Reading {path} ({os.path.getsize(path) / 1e9:.1f} GB compressed)...", flush=True)
        for line in iter_member_lines(path, stats, strict):
            if line.startswith(IMAGE_PREFIX):
                stats["image"] += 1
            elif line.startswith(VIDEO_PREFIX):
                stats["video"] += 1
            else:
                stats["other"] += 1
            i = stats["scanned"]
            stats["scanned"] += 1
            if i < k:
                sample.append(line)
            else:
                j = rng.randint(0, i)
                if j < k:
                    sample[j] = line
            if stats["scanned"] % 500000 == 0:
                print(f"  scanned {stats['scanned']:,} records "
                      f"({stats['bad_members']} damaged members skipped so far)...", flush=True)
    return sample, stats


def parse_sample(lines, stats):
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            stats["bad_json_in_sample"] += 1
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", nargs="+", required=True, help="pool.jsonl.gz file(s), read in order")
    p.add_argument("--out-dir", required=True, help="directory to write train.json.gz / val.json.gz")
    p.add_argument("--train-size", type=int, default=20000)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--strict", action="store_true",
                   help="abort on the first damaged gzip member instead of skipping it")
    args = p.parse_args()

    if args.train_size < 1 or args.val_size < 1:
        p.error("--train-size and --val-size must be >= 1")
    k = args.train_size + args.val_size

    sample_lines, stats = reservoir_sample(args.pool, k, args.seed, args.strict)
    total = stats["scanned"]
    print(f"\nScanned {total:,} records: {stats['image']:,} image, {stats['video']:,} video, "
          f"{stats['other']:,} unrecognized prefix.")
    if stats["bad_members"]:
        print(f"WARNING: skipped {stats['bad_members']} damaged gzip member(s) at byte offsets "
              f"{stats['bad_offsets']} (first 10 shown). Each held one record, so about that "
              f"many records are missing from the pool.")
    if total == 0:
        sys.exit("No records found in the pool.")
    if len(sample_lines) < k:
        print(f"Pool has fewer records ({len(sample_lines):,}) than requested ({k:,}); using all of them.")

    records = parse_sample(sample_lines, stats)
    del sample_lines
    rng = random.Random(args.seed + 1)
    rng.shuffle(records)

    val_count = min(args.val_size, max(0, len(records) - 1))
    val_records = records[:val_count]
    train_records = records[val_count:]

    os.makedirs(args.out_dir, exist_ok=True)
    write_json_gz(os.path.join(args.out_dir, "train.json.gz"), train_records)
    write_json_gz(os.path.join(args.out_dir, "val.json.gz"), val_records)

    def type_counts(recs):
        c = {}
        for r in recs:
            c[r.get("type", "other")] = c.get(r.get("type", "other"), 0) + 1
        return c

    print(f"\nWrote {len(train_records):,} train / {len(val_records):,} val to {args.out_dir}")
    print(f"  train types: {type_counts(train_records)}")
    print(f"  val types:   {type_counts(val_records)}")
    if stats["bad_json_in_sample"]:
        print(f"  WARNING: {stats['bad_json_in_sample']} sampled lines failed to parse and were dropped.")

    mask_slots = sum(len(r.get("masks", [])) for r in train_records if r.get("type") == "image")
    print(f"\nNext: caption pass before training. Train image records hold {mask_slots:,} masks; "
          f"each mask gets 4 InstructBLIP captions (one per persona), so this is the main compute cost.")


if __name__ == "__main__":
    main()
