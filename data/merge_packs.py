"""Join per-shard packs (data/finalize_segmentation.py run once per shard) into the single pack the loader reads.

    python data/merge_packs.py --parts <seg>/pack_parts/shard_00 <seg>/pack_parts/shard_01 ... --out-dir <seg>

Each part is a folder holding pack/{val,train}.bin and .idx. The blobs of the parts are copied one after another into <out-dir>/pack/<split>.bin and the
offset tables are joined with each part's offsets shifted by the bytes before it, so record i of the result is exactly record i of the part it came from:
nothing is re-read, re-parsed or re-compressed. The work is a sequential copy of the data (about 400 GB for the full pool). Written under temporary names
and renamed, so the loader never sees a half-merged pack; refuses to overwrite an existing pack unless --overwrite.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.segmentation_pack import pack_paths, write_manifest  # noqa: E402

COPY_BLOCK = 64 << 20


def merge_split(parts, out_dir, split):
    bin_path, idx_path = pack_paths(out_dir, split)
    os.makedirs(os.path.dirname(bin_path), exist_ok=True)
    tmp_bin, tmp_idx = bin_path + f".part{os.getpid()}", idx_path + f".part{os.getpid()}"
    offsets, base, records = [np.zeros(1, dtype="<u8")], 0, 0
    t0 = time.time()
    try:
        with open(tmp_bin, "wb") as out:
            for d in parts:
                b, i = pack_paths(d, split)
                off = np.fromfile(i, dtype="<u8")
                size = os.path.getsize(b)
                if len(off) < 1 or int(off[-1]) != size or int(off[0]) != 0:
                    raise RuntimeError(f"{d}: {split}.idx does not describe {split}.bin ({size} bytes, last offset {int(off[-1]) if len(off) else 'none'}); is that part finished?")
                with open(b, "rb") as f:
                    shutil.copyfileobj(f, out, COPY_BLOCK)
                offsets.append(off[1:] + np.uint64(base))
                base += size
                records += len(off) - 1
                print(f"  [{split}] + {os.path.basename(d.rstrip('/'))}: {len(off) - 1:,} records, {size / 1e9:.1f} GB  (total {records:,} records, {base / 1e9:.1f} GB, {time.time() - t0:.0f} s)", flush=True)
            out.flush()
            os.fsync(out.fileno())
        np.concatenate(offsets).astype("<u8").tofile(tmp_idx)
        if os.path.getsize(tmp_bin) != base:
            raise RuntimeError("merged file has the wrong size")
        os.replace(tmp_bin, bin_path)
        os.replace(tmp_idx, idx_path)
    except BaseException:
        for t in (tmp_bin, tmp_idx):
            if os.path.exists(t):
                os.remove(t)
        raise
    return records, base


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parts", nargs="+", required=True, help="part folders, in the order the records should appear")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--splits", default="val,train")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    splits = [s for s in args.splits.split(",") if s]
    for s_ in splits:
        b, i = pack_paths(args.out_dir, s_)
        if (os.path.exists(b) or os.path.exists(i)) and not args.overwrite:
            sys.exit(f"{b} already exists; pass --overwrite to replace it (or choose another --out-dir).")
    info, ins = {}, set()
    for s_ in splits:
        n, size = merge_split(args.parts, args.out_dir, s_)
        info[s_] = {"count": n, "bytes": size}
    # records_in is the sum over the parts' own manifests
    rin = {s_: 0 for s_ in splits}
    recap_from, recap = set(), {}
    for d in args.parts:
        mp = os.path.join(d, "pack", "manifest.json")
        if os.path.exists(mp):
            m = json.load(open(mp))
            if m.get("recaptioned_from"):                       # parts built with --recaptioned: say so in the merged manifest, with the summed counts
                recap_from.add(m["recaptioned_from"])
                for k, v in (m.get("recaptions") or {}).items():
                    recap[k] = recap.get(k, 0) + int(v)
            for s_ in splits:
                rin[s_] += int(m.get("splits", {}).get(s_, {}).get("records_in", 0))
            ins.update(m.get("inputs", []))
    write_manifest(args.out_dir, {s_: {"count": info[s_]["count"], "records_in": rin[s_]} for s_ in splits},
                   extra={"inputs": sorted(ins), "merged_from_parts": len(args.parts), "built_by": "data/finalize_segmentation.py + data/merge_packs.py",
                          **({"recaptioned_from": sorted(recap_from), "recaptions": recap} if recap_from else {})})
    print("merged: " + ", ".join(f"{s_} {info[s_]['count']:,} records ({info[s_]['bytes'] / 1e9:.1f} GB)" for s_ in splits), flush=True)


if __name__ == "__main__":
    main()
