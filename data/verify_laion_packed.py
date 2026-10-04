#!/usr/bin/env python3
"""Standalone correctness check for the packed LAION dataset -- deliberately
outside train.py, with no DDP, no wandb, no checkpoint I/O, single process, CPU
only. Run this and get a clean pass before spending a 48h multi-GPU allocation on
full-scale training.

What it checks, using nothing but the same public Dataset API train.py uses
(LAIONDataset.__getitem__ / __len__ -- never touches the packed-format internals
directly, so a bug in the reader is exercised exactly like training would hit it):

  * train split loads in packed mode (pack/manifest.json present) and reports the
    expected record count; val loads eagerly and reports its count.
  * Every shard boundary decodes cleanly -- index 0, index N-1, and the first/last
    logical index of every shard. This is where an off-by-one in the round-robin
    permutation or the base-array/searchsorted shard lookup would show up first.
  * --num-samples indices chosen uniformly at random across the *entire* range
    (not just a prefix -- a truncated train.py smoke test with LAION_TOTAL_SAMPLES
    set never reaches most of the corpus) decode without exception, each yielding
    an image tensor of the right shape/dtype and a non-degenerate pixel
    distribution (catches a corrupt/blank read), and exactly 77 in-vocab tokens.
  * A handful of val records get the same checks.
  * Per-shard hit coverage and throughput (records/sec) are reported.

Exit code 0 = pass, 1 = fail (prints exactly what broke and at which index).

Usage:
    python data/verify_laion_packed.py --data-dir /gpfs/u/scratch/ZSIS/ZSISsrtk/laion
    python data/verify_laion_packed.py --num-samples 50000  # more thorough, slower
"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CLIP_VOCAB_SIZE = 49408  # openai/clip-vit-base-patch32; token ids must be < this


def _check_item(img, tokens, tag, failures):
    ok = True
    if tuple(img.shape) != (3, 256, 256):
        failures.append(f"{tag}: image shape {tuple(img.shape)} != (3, 256, 256)")
        ok = False
    if not img.is_floating_point():
        failures.append(f"{tag}: image dtype {img.dtype} is not float (expected "
                        f"normalized float from _CLIP_NORMALIZE)")
        ok = False
    else:
        std = float(img.std())
        if std < 1e-4:
            failures.append(f"{tag}: image std {std:.6g} ~ 0 -- looks blank/corrupt")
            ok = False
    if tuple(tokens.shape) != (77,):
        failures.append(f"{tag}: tokens shape {tuple(tokens.shape)} != (77,)")
        ok = False
    else:
        tmin, tmax = int(tokens.min()), int(tokens.max())
        if tmin < 0 or tmax >= CLIP_VOCAB_SIZE:
            failures.append(f"{tag}: token id range [{tmin},{tmax}] outside "
                            f"[0,{CLIP_VOCAB_SIZE})")
            ok = False
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=os.environ.get(
        "LAION_LOCAL_DIR", "/gpfs/u/scratch/ZSIS/ZSISsrtk/laion"))
    ap.add_argument("--num-samples", type=int, default=20000,
                    help="Random train indices to decode, spread across the whole "
                         "corpus (default 20000).")
    ap.add_argument("--val-samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from data.custom400m import LAIONDataset  # deferred: heavy (torch/torchvision/PIL)

    failures = []
    t0 = time.time()

    print(f"Loading train split (packed) from {args.data_dir} ...", flush=True)
    train_ds = LAIONDataset(split="train", data_dir=args.data_dir, total_samples=0)
    n_train = len(train_ds)
    if not getattr(train_ds, "_packed", False):
        failures.append("train split did not load in packed mode -- pack/manifest.json "
                        "missing or not found; run data/build_laion_packed.py first")
    print(f"  train: {n_train:,} records"
          f"{' (packed)' if getattr(train_ds, '_packed', False) else ' (EAGER -- unexpected)'}",
          flush=True)

    print(f"Loading val split from {args.data_dir} ...", flush=True)
    val_ds = LAIONDataset(split="val", data_dir=args.data_dir, val_size=0)  # 0 = load all present
    n_val = len(val_ds)
    print(f"  val: {n_val:,} records", flush=True)
    if n_val == 0:
        failures.append("val split has 0 records")

    if n_train == 0:
        print("\nFAIL: train split is empty -- nothing further to check.", file=sys.stderr)
        sys.exit(1)

    # ---- shard-boundary indices: where a round-robin/off-by-one bug would surface.
    # base[s]/base[s+1]-1 are PHYSICAL offsets (first/last record of shard s); what
    # __getitem__ takes is a LOGICAL index, so with a permutation in play we have to
    # invert it to find which logical index actually lands on each physical
    # boundary -- indexing with the physical offset directly would just check
    # arbitrary, not boundary, records.
    boundary_idx = {0, n_train - 1}
    base = None
    if hasattr(train_ds, "_pack_base"):
        import numpy as np
        base = [int(x) for x in train_ds._pack_base]
        perm = train_ds._pack_perm
        if perm is not None:
            inv_perm = np.empty(len(perm), dtype=np.int64)
            inv_perm[np.asarray(perm)] = np.arange(len(perm))
            for lo, hi in zip(base[:-1], base[1:]):
                for phys in (lo, hi - 1):
                    if 0 <= phys < len(perm):
                        logical = int(inv_perm[phys])
                        if logical < n_train:
                            boundary_idx.add(logical)
        else:
            for lo, hi in zip(base[:-1], base[1:]):
                boundary_idx.add(lo)
                boundary_idx.add(hi - 1)
    boundary_idx = sorted(i for i in boundary_idx if 0 <= i < n_train)
    print(f"\nChecking {len(boundary_idx)} shard-boundary indices...", flush=True)
    for i in boundary_idx:
        try:
            img, tokens = train_ds[i]
        except Exception as e:
            failures.append(f"train[{i}] (boundary): {type(e).__name__}: {e}")
            continue
        _check_item(img, tokens, f"train[{i}] (boundary)", failures)

    # ---- random coverage across the whole corpus
    rng = random.Random(args.seed)
    sample_idx = [rng.randrange(n_train) for _ in range(args.num_samples)]
    print(f"Checking {len(sample_idx)} random indices across all {n_train:,} "
          f"records...", flush=True)
    shards_hit = set()
    t_decode0 = time.time()
    for n, i in enumerate(sample_idx, 1):
        try:
            img, tokens = train_ds[i]
        except Exception as e:
            failures.append(f"train[{i}] (random): {type(e).__name__}: {e}")
            continue
        _check_item(img, tokens, f"train[{i}] (random)", failures)
        if base is not None:
            import bisect
            shards_hit.add(bisect.bisect_right(base,
                            int(train_ds._pack_perm[i]) if train_ds._pack_perm is not None else i) - 1)
        if n % 2000 == 0:
            elapsed = time.time() - t_decode0
            print(f"  {n}/{len(sample_idx)} ({n/elapsed:.0f} rec/s, "
                  f"{len(failures)} failures so far)", flush=True)
    decode_elapsed = time.time() - t_decode0
    rate = len(sample_idx) / decode_elapsed if decode_elapsed > 0 else 0.0

    print(f"\nChecking {args.val_samples} val indices...", flush=True)
    for i in range(min(args.val_samples, n_val)):
        try:
            img, tokens = val_ds[i]
        except Exception as e:
            failures.append(f"val[{i}]: {type(e).__name__}: {e}")
            continue
        _check_item(img, tokens, f"val[{i}]", failures)

    n_shards = len(train_ds._pack_shards) if hasattr(train_ds, "_pack_shards") else None
    print("\n=== Summary ===")
    print(f"train records       : {n_train:,}")
    print(f"val records          : {n_val:,}")
    if n_shards is not None:
        print(f"shards               : {n_shards} total, {len(shards_hit)} hit by "
              f"random sample")
    print(f"boundary indices ok  : {len(boundary_idx) - sum(1 for f in failures if 'boundary' in f)}/{len(boundary_idx)}")
    print(f"random indices ok    : {len(sample_idx) - sum(1 for f in failures if 'random' in f)}/{len(sample_idx)}")
    print(f"decode throughput    : {rate:.0f} records/sec (single process, CPU)")
    print(f"total wall time      : {(time.time()-t0)/60:.1f}m")

    if failures:
        print(f"\nFAIL: {len(failures)} problem(s):")
        for f in failures[:50]:
            print(f"  - {f}")
        if len(failures) > 50:
            print(f"  ... and {len(failures)-50} more")
        sys.exit(1)

    print("\nPASS: dataset decodes correctly. Safe to launch full-scale training.")
    sys.exit(0)


if __name__ == "__main__":
    main()
