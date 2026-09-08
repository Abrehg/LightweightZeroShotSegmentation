#!/usr/bin/env python3
"""Assemble training-ready LAION train/val files from the sharded fleet output.

The Azure multi-region fleet produced 40 shard directories under LAION_LOCAL_DIR:

    laion_data_shard00/  train.jsonl.gz  train.part2.jsonl.gz ... train.partN.jsonl.gz
    laion_data_shard01/  ...
    ...
    laion_data_shard39/  ...

(~40.47M kept image/caption pairs total). data/custom400m.py:LAIONDataset instead
expects a single <dir>/train.jsonl.gz and <dir>/val.jsonl.gz, and its reader loads
the requested number of records into RAM -- so the full corpus can't be consumed as
is. This script materialises the two files the loader wants, at a bounded size,
streaming record-by-record (never holding the dataset in memory):

  * val.jsonl.gz   -- the first --val-records records of a held-out shard
                      (--val-shard, default 39), reserved ENTIRELY for validation
                      and excluded from train, so the two share zero records.

  * train.jsonl.gz -- --num-records records round-robin-interleaved across all the
                      OTHER shards, so the subset is an even draw across shards
                      rather than skewed toward shard00 (which the fleet left
                      oversized and distributionally odd).

Both outputs get a sibling ".done" marker so train.py's non-main DDP ranks stop
polling _laion_published(). Any stray ".consumed" sidecar next to an output is
removed -- left there it makes LAIONDataset think the split is short and try to
download the rest (handoff Section 5.5).

Pure stdlib (no torch/PIL). Run it in sbatch anyway: it decompresses tens of GiB.

Usage:
    python data/assemble_laion_subset.py \
        --data-dir /gpfs/u/scratch/ZSIS/ZSISsrtk/laion \
        --num-records 3000000 --val-records 15000 --val-shard 39
"""

import argparse
import glob
import gzip
import json
import os
import re
import sys
import time


def _part_key(path):
    """Sort key putting a shard's files in write order: bare train.jsonl.gz first
    (treated as part 1), then train.part2, part3, ... part11 numerically (plain
    lexical sort would place part10/part11 before part2)."""
    m = re.search(r"train\.part(\d+)\.jsonl\.gz$", os.path.basename(path))
    return int(m.group(1)) if m else 1


def shard_part_files(shard_dir):
    files = [f for f in glob.glob(os.path.join(shard_dir, "train*.jsonl.gz"))
             if f.endswith(".jsonl.gz")]  # skip .consumed / .done sidecars
    return sorted(files, key=_part_key)


def iter_shard_lines(shard_dir):
    """Yield each record of a shard as a raw, newline-stripped JSON string, in part
    order. Re-emits the source line verbatim (parses only to validate and to stop
    at a truncated trailing record, same tolerance as custom400m.read_jsonl_gz)."""
    for fp in shard_part_files(shard_dir):
        try:
            with gzip.open(fp, "rt", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        json.loads(line)
                    except json.JSONDecodeError:
                        break
                    yield line
        except (EOFError, OSError, gzip.BadGzipFile) as e:
            print(f"  ! {fp}: {type(e).__name__}: {e} -- stopping this shard here",
                  flush=True)
            return


def write_split(out_path, line_iter, limit, label):
    t0 = time.time()
    n = 0
    next_report = 250_000
    with gzip.open(out_path, "wt", encoding="utf-8") as out:
        for line in line_iter:
            out.write(line + "\n")
            n += 1
            if n >= next_report:
                print(f"  {label}: {n:,} records ({(time.time()-t0)/60:.1f}m)", flush=True)
                next_report += 250_000
            if n >= limit:
                break
    print(f"  {label}: {n:,} records -> {out_path} ({(time.time()-t0)/60:.1f}m)", flush=True)
    return n


def round_robin(iters, limit):
    """Yield up to `limit` lines, one at a time from each iterator in turn,
    skipping exhausted ones, until all are exhausted or the limit is hit."""
    live = list(iters)
    emitted = 0
    while live and emitted < limit:
        still_live = []
        for it in live:
            try:
                yield next(it)
            except StopIteration:
                continue
            still_live.append(it)
            emitted += 1
            if emitted >= limit:
                return
        live = still_live


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--data-dir",
        default=os.environ.get("LAION_LOCAL_DIR", "/gpfs/u/scratch/ZSIS/ZSISsrtk/laion"),
        help="Directory containing laion_data_shard*/ ; outputs are written here too.")
    ap.add_argument(
        "--num-records", type=int, default=3_000_000,
        help="Records to write to train.jsonl.gz (default 3,000,000). Keep this >= "
             "the largest LAION_TOTAL_SAMPLES you plan to train with -- the loader "
             "reads only the first LAION_TOTAL_SAMPLES of the file.")
    ap.add_argument("--val-records", type=int, default=15_000,
                    help="Records to write to val.jsonl.gz (default 15,000).")
    ap.add_argument("--val-shard", type=int, default=39,
                    help="Shard index reserved entirely for val and excluded from "
                         "train (default 39).")
    ap.add_argument("--force", action="store_true",
                    help="Overwrite existing train.jsonl.gz / val.jsonl.gz.")
    args = ap.parse_args()

    data_dir = args.data_dir
    shards = sorted(d for d in glob.glob(os.path.join(data_dir, "laion_data_shard*"))
                    if re.search(r"laion_data_shard\d+$", d))
    if not shards:
        sys.exit(f"No laion_data_shard* directories under {data_dir}")

    val_name = f"laion_data_shard{args.val_shard:02d}"
    val_dir = os.path.join(data_dir, val_name)
    if not os.path.isdir(val_dir):
        sys.exit(f"--val-shard {args.val_shard} -> {val_dir} does not exist")
    train_dirs = [d for d in shards if os.path.basename(d) != val_name]

    train_out = os.path.join(data_dir, "train.jsonl.gz")
    val_out = os.path.join(data_dir, "val.jsonl.gz")
    for p in (train_out, val_out):
        if os.path.exists(p) and not args.force:
            sys.exit(f"{p} already exists (pass --force to overwrite)")

    print(f"data-dir      : {data_dir}")
    print(f"train shards  : {len(train_dirs)} (all except {val_name})")
    print(f"val shard     : {val_name}")
    print(f"targets       : train={args.num_records:,}  val={args.val_records:,}")
    print(flush=True)

    print(f"[val] reading first {args.val_records:,} of {val_name}", flush=True)
    n_val = write_split(val_out, iter_shard_lines(val_dir), args.val_records, "val")

    print(f"[train] round-robin over {len(train_dirs)} shards", flush=True)
    n_train = write_split(
        train_out,
        round_robin([iter_shard_lines(d) for d in train_dirs], args.num_records),
        args.num_records, "train")

    for p in (train_out, val_out):
        open(p + ".done", "w").close()
        stray = p + ".consumed"
        if os.path.exists(stray):
            os.remove(stray)
            print(f"removed stray {stray}", flush=True)
        print(f"touched {p}.done", flush=True)

    if n_train < args.num_records:
        print(f"\nNOTE: train shards yielded only {n_train:,} < requested "
              f"{args.num_records:,} records.", flush=True)
    print(f"\nDone. train={n_train:,}  val={n_val:,}", flush=True)
    print("Set LAION_TOTAL_SAMPLES <= "
          f"{n_train:,} (and LAION_VAL_SIZE <= {n_val:,}) for the training run.",
          flush=True)


if __name__ == "__main__":
    main()
