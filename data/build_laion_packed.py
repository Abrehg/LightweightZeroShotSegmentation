#!/usr/bin/env python3
"""Pack the full sharded LAION corpus into an mmap-friendly binary the training
loader can random-access without decompressing anything at read time.

Why this exists
---------------
data/assemble_laion_subset.py produced a single gzip train.jsonl.gz that
LAIONDataset read *entirely into RAM* -- fine for a few million records, hopeless
for the whole ~40M-pair corpus (~19 KB/record uncompressed => ~770 GB, and one
copy per DDP rank). This builder instead writes, per shard, a flat binary of
records plus a uint64 offset index; LAIONDataset._init_packed() then mmaps those
and decodes exactly one record per __getitem__. Memory per rank drops to the
page-cache working set (shared node-wide) plus a ~320 MB offset/perm index.

On-disk layout (under <DATA_DIR>/pack/)
--------------------------------------
    pack/shard00.bin        packed records for shard 00 (val shard excluded)
    pack/shard00.idx        (count+1) little-endian uint64 byte offsets into .bin
    pack/shard00.meta.json  {"count": N, "bin_bytes": B, "bad": K}
    ...
    pack/shard38.*
    pack/manifest.json       written by --finalize: shard list, per-shard base
                             offsets, total, record format
    pack/train.perm          <u8[total]  perm[logical] = physical index, a
                             round-robin interleave across shards so a truncated
                             LAION_TOTAL_SAMPLES stays an even draw (full runs
                             ignore it -- the sampler shuffles anyway)
    pack/train.done          marker polled by train.py's non-main DDP ranks

Record format ("u32len+jpeg+77xu16"):
    <uint32 LE jpeg_len><jpeg_len bytes raw JPEG><77 x uint16 LE token id>
Raw JPEG (base64 decoded back to bytes) -- drops the +33% base64 inflation, so
the packed corpus is ~560-580 GB, roughly break-even with the gzip shards.

val split
---------
--finalize also (re)writes <DATA_DIR>/val.jsonl.gz from the first --val-records
of the held-out shard (--val-shard, default 39), which is *excluded* from the
packed train shards -- train and val share zero records. val stays plain gzip
JSON-lines and is read eagerly (40k records is <1 GB).

Usage (two phases)
------------------
Phase 1 -- pack shards, parallel, heavy (decompress ~560 GB once). SLURM array:
    sbatch data/build_laion_packed.sh                 # array 0-38

Phase 2 -- finalize, fast, no image work:
    sbatch --dependency=afterok:<phase1_jobid> --export=ALL,FINALIZE=1 \
           data/build_laion_packed.sh

Or run one shard directly:
    python data/build_laion_packed.py --data-dir <DIR> --shard 7
    python data/build_laion_packed.py --data-dir <DIR> --finalize --val-records 40000

Needs numpy (present in the training env). Otherwise stdlib.
"""

import argparse
import base64
import glob
import gzip
import json
import os
import struct
import sys
import time
from array import array

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assemble_laion_subset import iter_shard_lines, shard_part_files  # noqa: E402

TOKENS = 77
RECORD_FORMAT = "u32len+jpeg+%dxu16" % TOKENS
_LEN = struct.Struct("<I")
_TOK = struct.Struct("<%dH" % TOKENS)
PACK_SUBDIR = "pack"


def _shard_dirs(data_dir):
    dirs = sorted(d for d in glob.glob(os.path.join(data_dir, "laion_data_shard*"))
                  if os.path.basename(d)[len("laion_data_shard"):].isdigit())
    return {int(os.path.basename(d)[len("laion_data_shard"):]): d for d in dirs}


def _pack_paths(pack_dir, shard_idx):
    stem = os.path.join(pack_dir, "shard%02d" % shard_idx)
    return stem + ".bin", stem + ".idx", stem + ".meta.json"


def pack_record(line):
    """JSON line -> packed bytes, or None if the record is unusable."""
    r = json.loads(line)
    toks = r["tokens"]
    if len(toks) != TOKENS:
        return None
    jpeg = base64.b64decode(r["image"])
    if not jpeg:
        return None
    return _LEN.pack(len(jpeg)) + jpeg + _TOK.pack(*(int(t) for t in toks))


def pack_shard(shard_dir, pack_dir, shard_idx, force=False):
    bin_path, idx_path, meta_path = _pack_paths(pack_dir, shard_idx)
    if os.path.exists(meta_path) and not force:
        with open(meta_path) as f:
            meta = json.load(f)
        print(f"[shard{shard_idx:02d}] already packed ({meta['count']:,} records) -- skip",
              flush=True)
        return meta

    parts = shard_part_files(shard_dir)
    print(f"[shard{shard_idx:02d}] {len(parts)} part files -> {bin_path}", flush=True)
    t0 = time.time()
    offsets = array("Q", [0])
    pos = 0
    bad = 0
    next_report = 200_000
    tmp_bin = bin_path + ".tmp"
    with open(tmp_bin, "wb", buffering=1 << 20) as bf:
        for line in iter_shard_lines(shard_dir):
            rec = pack_record(line)
            if rec is None:
                bad += 1
                continue
            bf.write(rec)
            pos += len(rec)
            offsets.append(pos)
            if len(offsets) - 1 >= next_report:
                print(f"[shard{shard_idx:02d}]   {len(offsets)-1:,} records "
                      f"({(time.time()-t0)/60:.1f}m, {pos/1e9:.1f} GB)", flush=True)
                next_report += 200_000
    os.replace(tmp_bin, bin_path)

    idx = np.frombuffer(offsets, dtype=np.uint64).astype("<u8", copy=False)
    tmp_idx = idx_path + ".tmp"
    idx.tofile(tmp_idx)
    os.replace(tmp_idx, idx_path)

    meta = {"count": len(offsets) - 1, "bin_bytes": pos, "bad": bad,
            "record_format": RECORD_FORMAT, "tokens_per_record": TOKENS}
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    print(f"[shard{shard_idx:02d}] done: {meta['count']:,} records, {pos/1e9:.1f} GB, "
          f"{bad} bad, {(time.time()-t0)/60:.1f}m", flush=True)
    return meta


def finalize(data_dir, val_shard, val_records, force=False):
    pack_dir = os.path.join(data_dir, PACK_SUBDIR)
    shard_dirs = _shard_dirs(data_dir)
    train_ids = sorted(i for i in shard_dirs if i != val_shard)
    if not train_ids:
        sys.exit("no train shard directories found")

    shards, counts = [], []
    for i in train_ids:
        _, _, meta_path = _pack_paths(pack_dir, i)
        if not os.path.exists(meta_path):
            sys.exit(f"shard {i:02d} not packed yet ({meta_path} missing) -- "
                     f"run phase 1 for it first")
        with open(meta_path) as f:
            meta = json.load(f)
        # paths are relative to pack/ (where manifest.json lives)
        shards.append({"name": "shard%02d" % i, "bin": "shard%02d.bin" % i,
                       "idx": "shard%02d.idx" % i, "count": meta["count"]})
        counts.append(meta["count"])

    counts = np.asarray(counts, dtype=np.int64)
    base = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    total = int(base[-1])
    print(f"[finalize] {len(shards)} shards, {total:,} train records", flush=True)

    # Round-robin interleave: order physical indices by (local_k, shard) so the
    # logical stream is shard0[0], shard1[0], ..., shard0[1], shard1[1], ...
    phys = np.arange(total, dtype=np.int64)
    s_of = np.searchsorted(base, phys, side="right") - 1
    k_of = phys - base[s_of]
    perm = phys[np.lexsort((s_of, k_of))].astype("<u8")
    perm_path = os.path.join(pack_dir, "train.perm")
    tmp = f"{perm_path}.tmp.{os.getpid()}"          # per-pid so a stray parallel
    perm.tofile(tmp)                                 # finalize can't corrupt it
    os.replace(tmp, perm_path)
    print(f"[finalize] wrote {perm_path} ({perm.nbytes/1e6:.0f} MB)", flush=True)

    manifest = {
        "version": 1,
        "record_format": RECORD_FORMAT,
        "tokens_per_record": TOKENS,
        "shards": shards,
        "base": [int(x) for x in base],
        "total": total,
        "perm": "train.perm",
        "held_out_val_shard": val_shard,
    }
    man_path = os.path.join(pack_dir, "manifest.json")
    tmp = f"{man_path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(tmp, man_path)
    print(f"[finalize] wrote {man_path}", flush=True)

    # val split (plain gzip JSON-lines, read eagerly by LAIONDataset)
    val_out = os.path.join(data_dir, "val.jsonl.gz")
    if os.path.exists(val_out) and not force:
        print(f"[finalize] {val_out} exists -- pass --force to rebuild; keeping it",
              flush=True)
    else:
        vdir = shard_dirs.get(val_shard)
        if vdir is None:
            sys.exit(f"--val-shard {val_shard} directory not found")
        n = 0
        tmp = f"{val_out}.tmp.{os.getpid()}"
        with gzip.open(tmp, "wt", encoding="utf-8") as out:
            for line in iter_shard_lines(vdir):
                out.write(line + "\n")
                n += 1
                if n >= val_records:
                    break
        os.replace(tmp, val_out)
        for stray in (val_out + ".consumed",):
            if os.path.exists(stray):
                os.remove(stray)
        print(f"[finalize] wrote {val_out}: {n:,} records", flush=True)
        open(val_out + ".done", "w").close()

    open(os.path.join(pack_dir, "train.done"), "w").close()
    if not os.path.exists(val_out + ".done"):
        open(val_out + ".done", "w").close()
    print(f"[finalize] done. train={total:,}  "
          f"val<={val_records:,}\nSet LAION_TOTAL_SAMPLES=0 (all) or a cap <= {total:,}.",
          flush=True)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir",
                    default=os.environ.get("LAION_LOCAL_DIR",
                                           "/gpfs/u/scratch/ZSIS/ZSISsrtk/laion"))
    ap.add_argument("--shard", type=int, default=None,
                    help="Phase 1: pack this one shard index (0-39).")
    ap.add_argument("--shards", default=None,
                    help="Phase 1: pack this range/list, e.g. '0-38' or '0,1,2'.")
    ap.add_argument("--finalize", action="store_true",
                    help="Phase 2: write manifest/perm/val + .done markers.")
    ap.add_argument("--val-shard", type=int, default=39)
    ap.add_argument("--val-records", type=int, default=40000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    pack_dir = os.path.join(args.data_dir, PACK_SUBDIR)
    os.makedirs(pack_dir, exist_ok=True)

    if args.finalize:
        finalize(args.data_dir, args.val_shard, args.val_records, args.force)
        return

    shard_dirs = _shard_dirs(args.data_dir)
    if not shard_dirs:
        sys.exit(f"no laion_data_shard* under {args.data_dir}")

    if args.shard is not None:
        ids = [args.shard]
    elif args.shards:
        ids = []
        for tok in args.shards.split(","):
            if "-" in tok:
                a, b = tok.split("-")
                ids += list(range(int(a), int(b) + 1))
            else:
                ids.append(int(tok))
    else:
        sys.exit("phase 1 needs --shard or --shards (or pass --finalize)")

    for i in ids:
        if i == args.val_shard:
            print(f"[shard{i:02d}] is the held-out val shard -- skipping", flush=True)
            continue
        if i not in shard_dirs:
            sys.exit(f"shard {i} has no directory under {args.data_dir}")
        pack_shard(shard_dirs[i], pack_dir, i, force=args.force)


if __name__ == "__main__":
    main()
