"""Unpack the delivered segmentation zips (SA1B_transfer.zip, SAV_transfer.zip) into the layout the
later stages expect, verify the result, and write a manifest.

Resulting layout under --seg-dir (default: the loader's SEG_LOCAL_DEFAULT_DIR):

    raw/sa1b/gpu_shards/shard_NN/{train,val}.json.gz   delivered SA-1B shards, uncaptioned, left untouched
    raw/sav/sav_worker{,1..4}/{train,val}.json.gz      delivered SA-V pools, uncaptioned and not yet merged
    reference/                                         the captioning script the zip shipped with, for reading only
    captioned/                                         empty; captioned shard outputs go here
    MANIFEST.json                                      what was unpacked, with sizes
    (train.json.gz, val.json.gz)                       NOT written here: the merged result the loader reads, produced later

Safe to re-run: a file that already exists with the right size is skipped, a partial one is rewritten.
Each file is written to <name>.part and renamed on success. zipfile checks every member's CRC-32 as it
is read, so a corrupted transfer raises here instead of surfacing later during training.

    python data/prep_segmentation.py                      # both zips
    python data/prep_segmentation.py --only sa1b          # one of them
    python data/prep_segmentation.py --deep               # also gzip-test every extracted file (slow)
"""
import argparse
import contextlib
import fcntl
import gzip
import json
import os
SCRATCH_ROOT = os.environ.get("SCRATCH") or os.path.join(os.environ.get("CLUSTER_HOME", ""), "scratch")   # the cluster home comes from .secrets.env (see README)
import shutil
import sys
import time
import zipfile

DEFAULT_SEG_DIR = os.path.join(SCRATCH_ROOT, "segmentation")
CHUNK = 8 << 20

# Shipped inside SA1B_transfer.zip. Extracted for reading only, under a name that cannot be mistaken
# for the live script: the handoff's captioning code may be out of date.
REFERENCE_FILES = {
    "populate_segmentation_dataset.py": "populate_segmentation_dataset.packaged.py",
    "requirements-segmentation.txt": "requirements-segmentation.packaged.txt",
}
SA1B_SHARDS = 30
SAV_WORKERS = ["sav_worker", "sav_worker1", "sav_worker2", "sav_worker3", "sav_worker4"]


def plan(zip_path, kind):
    """[(zip member name, destination relative to seg-dir)] for one zip."""
    z = zipfile.ZipFile(zip_path)
    out = []
    for info in z.infolist():
        if info.is_dir():
            continue
        name = info.filename
        if os.path.isabs(name) or ".." in name.split("/"):
            sys.exit(f"Refusing unsafe path in {zip_path}: {name!r}")
        if kind == "sa1b" and name in REFERENCE_FILES:
            dest = os.path.join("reference", REFERENCE_FILES[name])
        elif kind == "sa1b":
            dest = os.path.join("raw", "sa1b", name)
        else:
            dest = os.path.join("raw", "sav", name)
        out.append((name, dest, info.file_size))
    return out


def extract(zip_path, kind, seg_dir):
    items = plan(zip_path, kind)
    total = sum(sz for _, _, sz in items)
    print(f"\n[{kind}] {zip_path}: {len(items)} files, {total / 1e9:.1f} GB", flush=True)
    z = zipfile.ZipFile(zip_path)
    done = 0
    t0 = time.time()
    for name, rel, size in items:
        dest = os.path.join(seg_dir, rel)
        if os.path.exists(dest) and os.path.getsize(dest) == size:
            done += size
            print(f"  skip   {rel} (already complete)", flush=True)
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        part = dest + ".part"
        t1 = time.time()
        try:
            with z.open(name) as src, open(part, "wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)   # raises BadZipFile on a CRC mismatch
        except zipfile.BadZipFile as e:
            if os.path.exists(part):
                os.remove(part)
            sys.exit(f"CRC check failed on {name} in {zip_path} ({e}). The zip was damaged in transfer; "
                     f"re-copy it and run this again. Files already extracted are kept and will be skipped.")
        written = os.path.getsize(part)
        if written != size:
            os.remove(part)
            sys.exit(f"Size mismatch extracting {name}: wrote {written} of {size} bytes")
        os.replace(part, dest)
        done += size
        mbps = size / 1e6 / max(time.time() - t1, 1e-6)
        print(f"  wrote  {rel}  {size / 1e6:,.0f} MB  ({mbps:,.0f} MB/s)  "
              f"[{done / total:.0%} of {kind}]", flush=True)
    print(f"[{kind}] done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return items


def validate(seg_dir, deep, kinds):
    """Returns (manifest, {kind: [problems]}) for the dataset kinds in `kinds` only."""
    by_kind = {k: [] for k in kinds}
    manifest = {"sa1b_shards": [], "sav_workers": []}

    def check(rel, kind, expect_gz=True):
        problems = by_kind[kind]
        path = os.path.join(seg_dir, rel)
        if not os.path.exists(path):
            problems.append(f"missing: {rel}")
            return None
        size = os.path.getsize(path)
        if size == 0:
            problems.append(f"empty: {rel}")
        if expect_gz:
            with open(path, "rb") as f:
                if f.read(2) != b"\x1f\x8b":
                    problems.append(f"not gzip: {rel}")
        if deep and expect_gz:
            try:
                with gzip.open(path, "rb") as g:
                    while g.read(CHUNK):
                        pass
            except (EOFError, OSError) as e:
                problems.append(f"gzip test failed: {rel} ({type(e).__name__}: {e})")
        return size

    if "sa1b" in kinds:
        sa1b_train = []
        for k in range(SA1B_SHARDS):
            d = os.path.join("raw", "sa1b", "gpu_shards", f"shard_{k:02d}")
            tr = check(os.path.join(d, "train.json.gz"), "sa1b")
            va = check(os.path.join(d, "val.json.gz"), "sa1b")
            if tr is not None:
                sa1b_train.append(tr)
            manifest["sa1b_shards"].append({"shard": k, "train_bytes": tr, "val_bytes": va})
        if sa1b_train:
            med = sorted(sa1b_train)[len(sa1b_train) // 2]
            for k, sz in enumerate(sa1b_train):
                if not 0.9 * med <= sz <= 1.1 * med:
                    by_kind["sa1b"].append(f"shard_{k:02d} train size {sz:,} is >10% from the median {med:,}")
        for rel in REFERENCE_FILES.values():
            check(os.path.join("reference", rel), "sa1b", expect_gz=False)

    if "sav" in kinds:
        for w in SAV_WORKERS:
            d = os.path.join("raw", "sav", w)
            tr = check(os.path.join(d, "train.json.gz"), "sav")
            va = check(os.path.join(d, "val.json.gz"), "sav")
            manifest["sav_workers"].append({"worker": w, "train_bytes": tr, "val_bytes": va})
    return manifest, by_kind


@contextlib.contextmanager
def exclusive_run(seg_dir):
    """Only one extraction at a time per seg-dir. Two jobs unpacking the same zip write the same <name>.part files: one truncates what the other
    is writing, and the loser fails when the winner has already renamed the file (this happened when the pipeline was submitted twice). A second
    run now waits here, then finds every file complete, skips it, and validates. The lock is released when the process ends, however it ends."""
    os.makedirs(seg_dir, exist_ok=True)
    path = os.path.join(seg_dir, ".prep.lock")
    with open(path, "a+") as f:
        try:
            fcntl.lockf(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.seek(0)
            print(f"Another prep_segmentation run holds {path} ({f.read().strip() or 'unknown job'}); waiting for it to finish...", flush=True)
            fcntl.lockf(f, fcntl.LOCK_EX)
            print("The other run finished; continuing (files it completed will be skipped).", flush=True)
        f.seek(0)
        f.truncate()
        f.write(f"slurm job {os.environ.get('SLURM_JOB_ID', '-')} pid {os.getpid()} since {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.flush()
        yield


def _read_manifest(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write_manifest(path, manifest):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seg-dir", default=DEFAULT_SEG_DIR)
    p.add_argument("--sa1b-zip", default=None, help="default: <seg-dir>/../SA1B_transfer.zip")
    p.add_argument("--sav-zip", default=None, help="default: <seg-dir>/../SAV_transfer.zip")
    p.add_argument("--only", choices=["sa1b", "sav", "all"], default="all")
    p.add_argument("--deep", action="store_true", help="also gunzip-test every extracted file (reads all data again)")
    args = p.parse_args()

    parent = os.path.dirname(os.path.abspath(args.seg_dir.rstrip("/")))
    jobs = []
    if args.only in ("sa1b", "all"):
        jobs.append(("sa1b", args.sa1b_zip or os.path.join(parent, "SA1B_transfer.zip")))
    if args.only in ("sav", "all"):
        jobs.append(("sav", args.sav_zip or os.path.join(parent, "SAV_transfer.zip")))
    for _, zp in jobs:
        if not os.path.exists(zp):
            sys.exit(f"Zip not found: {zp}")

    for sub in ("raw", "reference", "captioned"):
        os.makedirs(os.path.join(args.seg_dir, sub), exist_ok=True)

    need = sum(sz for kind, zp in jobs for _, _, sz in plan(zp, kind))
    free = shutil.disk_usage(args.seg_dir).free
    print(f"Needs about {need / 1e9:.0f} GB; filesystem reports {free / 1e9:.0f} GB free "
          f"(a GPFS quota may be tighter than this).", flush=True)
    if free < need * 1.02:
        print("WARNING: reported free space is below what extraction needs.", flush=True)

    with exclusive_run(args.seg_dir):
        _unpack_and_validate(args, jobs)


def _unpack_and_validate(args, jobs):
    manifest_path = os.path.join(args.seg_dir, "MANIFEST.json")
    # An earlier run may have left "verified": true for a dataset that is about to be replaced. The caption step trusts that flag, so
    # clear it first; it is set again only after the new files pass validate() below. A half-extracted dataset can then never look ready.
    stale = _read_manifest(manifest_path)
    if any(stale.get("verified", {}).get(kind) for kind, _ in jobs):
        stale.setdefault("verified", {})
        for kind, _ in jobs:
            stale["verified"][kind] = False
        _write_manifest(manifest_path, stale)
        print("Cleared the old 'verified' flag in MANIFEST.json for: " + ", ".join(kind for kind, _ in jobs), flush=True)

    for kind, zp in jobs:
        extract(zp, kind, args.seg_dir)

    kinds = [kind for kind, _ in jobs]
    manifest, by_kind = validate(args.seg_dir, args.deep, kinds)
    previous = _read_manifest(manifest_path)
    for key in ("sa1b_shards", "sav_workers"):
        if not manifest[key] and previous.get(key):
            manifest[key] = previous[key]          # keep the other dataset's record from an earlier run
    manifest["verified"] = dict(previous.get("verified", {}))
    manifest["sources"] = dict(previous.get("sources", {}))
    for kind, zp in jobs:
        manifest["verified"][kind] = not by_kind[kind]
        manifest["sources"][kind] = {"zip": zp, "bytes": os.path.getsize(zp)}
    manifest["extracted_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest["deep_gzip_test"] = bool(args.deep)
    _write_manifest(manifest_path, manifest)

    problems = [f"[{k}] {pr}" for k, prs in by_kind.items() for pr in prs]
    print("\n" + "=" * 60)
    if problems:
        print(f"RESULT: {len(problems)} problem(s)")
        for pr in problems:
            print(f"  - {pr}")
        sys.exit(1)
    print("RESULT: layout complete, sizes and CRCs verified"
          + (" (plus gzip test)" if args.deep else " (use --deep to gzip-test every file)"))


if __name__ == "__main__":
    main()
