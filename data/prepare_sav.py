"""Merge the five SA-V worker pools into one sampled, sharded dataset ready for captioning.

Input   <seg-dir>/raw/sav/sav_worker{,1..4}/{train,val}.json.gz     as delivered: 1.65 M records (97% type 'image', 3% type 'video'), uncaptioned, not merged (162 GB)
Output  <seg-dir>/raw/sav_sharded/shard_NN/{train,val}.json.gz      a seeded random sample, dealt out evenly into --shards pieces

Streams one record at a time (the files are tens of GB each), so memory stays flat. Selection is Bernoulli: every record is kept
independently with probability --fraction, using a seeded generator, so the same inputs and seed always give the same sample and no
second pass is needed. The sample size is therefore approximate (about fraction x total; the exact count is printed). Selected records
are dealt round-robin into the shards, so shard sizes differ by at most one.

    python data/prepare_sav.py --sample 100000          # about 100k training records (about 3% of them videos), all val records
    python data/prepare_sav.py --fraction 0.05 --val-fraction 0.5

Then caption each shard like SA-1B:
    python data/caption_segmentation.py --mode generate --dataset sav --src-dir raw/sav_sharded/shard_NN --dst-dir captioned/sav/shard_NN
"""
import argparse
import glob
import gzip
import json
import os
import random
import sys
import zlib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.caption_segmentation import DEFAULT_SEG_DIR, iter_json_array  # noqa: E402

# 1,647,732 records in total (train + val; 1,597,374 image and 50,358 video, confirmed by data/check_raw_segmentation.py); val is about 10k of them. Only used to turn --sample into a fraction.
TOTAL_TRAIN_HINT = 1_637_000


class ArrayWriter:
    """Writes records as a gzip JSON array, atomically."""

    def __init__(self, path):
        self.path = path
        self.tmp = path + f".part{os.getpid()}"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = gzip.open(self.tmp, "wt", encoding="utf-8", compresslevel=3)
        self.f.write("[")
        self.n = 0

    def add(self, rec):
        self.f.write(("," if self.n else "") + json.dumps(rec))
        self.n += 1

    def close(self):
        self.f.write("]")
        self.f.close()
        os.replace(self.tmp, self.path)

    def abort(self):
        try:
            self.f.close()
        finally:
            if os.path.exists(self.tmp):
                os.remove(self.tmp)


def sample_split(files, writers, fraction, rng, tolerate_truncated):
    """Streams every file, keeps each record with probability `fraction`, deals kept records round-robin over writers."""
    seen = kept = 0
    for path in files:
        n_file = 0
        try:
            for rec in iter_json_array(path):
                seen += 1
                n_file += 1
                if fraction >= 1.0 or rng.random() < fraction:
                    writers[kept % len(writers)].add(rec)
                    kept += 1
        except (ValueError, EOFError, OSError, zlib.error) as e:
            if not tolerate_truncated:
                raise
            print(f"  WARNING: {path} stopped after {n_file} records ({type(e).__name__}: {e}); keeping what was read", flush=True)
        print(f"  {path}: {n_file} records read", flush=True)
    return seen, kept


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seg-dir", default=DEFAULT_SEG_DIR)
    p.add_argument("--in-dir", default=None, help="default: <seg-dir>/raw/sav")
    p.add_argument("--out-dir", default=None, help="default: <seg-dir>/raw/sav_sharded")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--sample", type=int, help="approximate number of training records to keep (image and video records alike, so only about 3% will be videos)")
    g.add_argument("--fraction", type=float, help="probability of keeping each training record (0 to 1)")
    p.add_argument("--val-fraction", type=float, default=1.0, help="probability of keeping each validation record (default: keep all)")
    p.add_argument("--shards", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tolerate-truncated", action="store_true", help="keep what was read from a damaged file instead of stopping")
    args = p.parse_args()

    in_dir = args.in_dir or os.path.join(args.seg_dir, "raw", "sav")
    out_dir = args.out_dir or os.path.join(args.seg_dir, "raw", "sav_sharded")
    fraction = args.fraction if args.fraction is not None else min(1.0, args.sample / TOTAL_TRAIN_HINT)
    if not 0 < fraction <= 1 or not 0 < args.val_fraction <= 1:
        sys.exit("fractions must be in (0, 1]")
    workers = sorted(glob.glob(os.path.join(in_dir, "sav_worker*")))
    if not workers:
        sys.exit(f"No sav_worker* directories under {in_dir}; run data/prep_segmentation.sh first")
    print(f"{len(workers)} workers, train fraction {fraction:.5f}, val fraction {args.val_fraction}, {args.shards} shards, seed {args.seed}", flush=True)

    result = {}
    for split, frac in (("val", args.val_fraction), ("train", fraction)):
        files = [os.path.join(w, f"{split}.json.gz") for w in workers]
        missing = [f for f in files if not os.path.exists(f)]
        if missing:
            sys.exit(f"missing: {missing}")
        writers = [ArrayWriter(os.path.join(out_dir, f"shard_{k:02d}", f"{split}.json.gz")) for k in range(args.shards)]
        rng = random.Random(f"{args.seed}:{split}")
        try:
            print(f"[{split}]", flush=True)
            seen, kept = sample_split(files, writers, frac, rng, args.tolerate_truncated)
            for w in writers:
                w.close()
        except BaseException:
            for w in writers:
                w.abort()
            raise
        sizes = [w.n for w in writers]
        result[split] = {"seen": seen, "kept": kept, "per_shard_min": min(sizes), "per_shard_max": max(sizes)}
        print(f"[{split}] kept {kept} of {seen} ({kept / max(seen, 1):.4f}); per shard {min(sizes)} to {max(sizes)}", flush=True)
    with open(os.path.join(out_dir, "SAMPLE.json"), "w") as f:
        json.dump({"seed": args.seed, "train_fraction": fraction, "val_fraction": args.val_fraction, "shards": args.shards,
                   "workers": [os.path.basename(w) for w in workers], **result}, f, indent=2)


if __name__ == "__main__":
    main()
