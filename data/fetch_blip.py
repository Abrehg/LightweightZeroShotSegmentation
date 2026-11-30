"""One-time local copy of the captioning model, verified file by file.

Downloads Salesforce/instructblip-flan-t5-xl at a pinned revision into assets/instructblip-flan-t5-xl (override with
BLIP_LOCAL_DIR or --dest), keeping only the safetensors weights and the small config/tokenizer files (the repo also ships
the same weights as PyTorch .bin files, which would double the 16 GB). Then it checks every file against the sizes and
checksums the Hub records, optionally runs one real caption on CPU, and only then writes LOCAL_MODEL.json. The captioner
refuses to start without that marker.

    python data/fetch_blip.py                  # download, verify, smoke test
    python data/fetch_blip.py --no-smoke-test  # skip the CPU caption (saves a few minutes and 10 GB of RAM)
    python data/fetch_blip.py --verify-only    # re-check an existing copy without downloading

Run on a node with network access (it needs the proxy settings that train.sh uses; data/fetch_blip.sh sets them).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.blip_local import DEFAULT_LOCAL_DIR, MARKER, MODEL_ID, PINNED_REVISION  # noqa: E402

IGNORE = ["*.bin", "pytorch_model.bin.index.json", "README.md", ".gitattributes"]
CHUNK = 8 << 20


def _ignored(name):
    base = os.path.basename(name)
    return base.endswith(".bin") or base == "pytorch_model.bin.index.json" or base in ("README.md", ".gitattributes")


def list_expected(repo, revision, keep=None):
    """[{name, size, sha256 (LFS files) , blob_id (git sha1, small files)}] from the Hub, for the files we keep.
    keep(name) -> bool chooses which files to keep; the default drops the duplicate PyTorch .bin weights (BLIP)."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    out = []
    for s in info.siblings:
        if (keep(s.rfilename) if keep else not _ignored(s.rfilename)) is False:
            continue
        lfs = getattr(s, "lfs", None)
        sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        out.append({"name": s.rfilename, "size": s.size, "sha256": sha, "blob_id": getattr(s, "blob_id", None)})
    return info.sha, out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_blob_sha1(path):
    size = os.path.getsize(path)
    h = hashlib.sha1(b"blob %d\0" % size)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_files(dest, expected, check_hash=True):
    """Returns a list of problems (empty means every file is present, the right size, and the right checksum)."""
    problems = []
    for e in expected:
        path = os.path.join(dest, e["name"])
        if not os.path.exists(path):
            problems.append(f"missing: {e['name']}")
            continue
        size = os.path.getsize(path)
        if e["size"] is not None and size != e["size"]:
            problems.append(f"size {size:,} != expected {e['size']:,}: {e['name']}")
            continue
        if not check_hash:
            continue
        if e.get("sha256"):
            if _sha256(path) != e["sha256"]:
                problems.append(f"sha256 mismatch: {e['name']}")
        elif e.get("blob_id"):
            if _git_blob_sha1(path) != e["blob_id"]:
                problems.append(f"checksum mismatch: {e['name']}")
    index = os.path.join(dest, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            shards = set(json.load(f).get("weight_map", {}).values())
        for shard in sorted(shards):
            if not os.path.exists(os.path.join(dest, shard)):
                problems.append(f"index lists a shard that is absent: {shard}")
    return problems


def write_marker(dest, repo, revision, expected, hashed, smoke_tested):
    info = {
        "repo": repo,
        "revision": revision,
        "verified": True,
        "hash_checked": bool(hashed),
        "smoke_tested": bool(smoke_tested),
        "verified_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "files": {e["name"]: os.path.getsize(os.path.join(dest, e["name"])) for e in expected},
    }
    tmp = os.path.join(dest, MARKER + ".tmp")
    with open(tmp, "w") as f:
        json.dump(info, f, indent=2)
    os.replace(tmp, os.path.join(dest, MARKER))


def smoke_test(dest):
    """One real caption on CPU from the local copy: proves the offline load and the generate path work."""
    from PIL import Image
    from data.blip_local import load_blip
    t0 = time.time()
    processor, model, dtype = load_blip("cpu", dest)
    print(f"  model loaded from disk in {time.time() - t0:.0f}s ({dtype})", flush=True)
    image = Image.new("RGB", (224, 224), (200, 40, 40))
    inputs = processor(images=image, text="Describe the subject of the image using a short, descriptive search query.",
                       return_tensors="pt").to("cpu", dtype)
    t1 = time.time()
    out = model.generate(**inputs, max_length=20, num_beams=1)
    text = processor.batch_decode(out, skip_special_tokens=True)[0].strip()
    print(f"  generated {text!r} in {time.time() - t1:.0f}s", flush=True)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", default=DEFAULT_LOCAL_DIR)
    p.add_argument("--repo", default=MODEL_ID)
    p.add_argument("--revision", default=PINNED_REVISION)
    p.add_argument("--no-hash", action="store_true", help="check sizes only (skips reading 16 GB back for checksums)")
    p.add_argument("--no-smoke-test", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()

    print(f"{args.repo} @ {args.revision[:10]} -> {args.dest}", flush=True)
    revision, expected = list_expected(args.repo, args.revision)
    need = sum(e["size"] or 0 for e in expected)
    os.makedirs(args.dest, exist_ok=True)
    free = shutil.disk_usage(args.dest).free
    print(f"{len(expected)} files, {need / 1e9:.1f} GB to keep; {free / 1e9:.0f} GB reported free "
          f"(a quota may be tighter).", flush=True)

    if not args.verify_only:
        from huggingface_hub import snapshot_download
        t0 = time.time()
        snapshot_download(repo_id=args.repo, revision=args.revision, local_dir=args.dest, ignore_patterns=IGNORE)
        print(f"download finished in {(time.time() - t0) / 60:.1f} min", flush=True)

    t0 = time.time()
    problems = verify_files(args.dest, expected, check_hash=not args.no_hash)
    print(f"verification ({'sizes only' if args.no_hash else 'sizes + checksums'}) took {time.time() - t0:.0f}s", flush=True)
    if problems:
        print("\nVERIFICATION FAILED:")
        for pr in problems:
            print(f"  - {pr}")
        print("\nNo marker written. Re-run to fetch the missing or damaged files.")
        sys.exit(1)

    smoke_ok = False
    if not args.no_smoke_test:
        print("smoke test (one caption on CPU)...", flush=True)
        write_marker(args.dest, args.repo, revision, expected, not args.no_hash, False)   # load_blip needs the marker
        try:
            smoke_ok = smoke_test(args.dest)
        except Exception as e:  # noqa: BLE001
            os.remove(os.path.join(args.dest, MARKER))
            print(f"\nSMOKE TEST FAILED: {type(e).__name__}: {e}\nMarker removed; the files verified but the model does not load/generate here.")
            sys.exit(2)
    write_marker(args.dest, args.repo, revision, expected, not args.no_hash, smoke_ok)
    print(f"\nREADY: {args.dest}/{MARKER} written (hash_checked={not args.no_hash}, smoke_tested={smoke_ok})")


if __name__ == "__main__":
    main()
