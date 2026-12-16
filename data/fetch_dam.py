"""One-time local copy of DAM-3B-Self-Contained (about 7.1 GB), verified file by file, patched for Python 3.9, then self-tested (CHANGES.md 7zzzl).

    python data/fetch_dam.py                 # download (files already there are kept), verify, patch, load, name three synthetic pictures, measure speed
    python data/fetch_dam.py --verify-only   # the same without downloading

Same safeguards as data/fetch_vlm.py: a pinned revision, every file checked against the Hub's sizes and checksums (the code file BEFORE it is patched), and the marker
(LOCAL_MODEL.json) marked self-tested only after the model loaded and answered. Run on a node with outbound access and one GPU (data/dam_pilot.sh does).
"""
import argparse
import os
import shutil
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.dam_captioner import CODE_FILE, DEFAULT_DIR, PRESET, apply_patch, keep_original  # noqa: E402
from data.fetch_blip import list_expected, verify_files, write_marker  # noqa: E402


def keep(name):
    return name not in (".gitattributes", "README.md", "trainer_state.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", default=None, help=f"default {DEFAULT_DIR}")
    p.add_argument("--no-hash", action="store_true")
    p.add_argument("--no-selfcheck", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()

    dest = args.dest or DEFAULT_DIR
    print(f"{PRESET['repo']} @ {PRESET['revision'][:10]} -> {dest}", flush=True)
    revision, expected = list_expected(PRESET["repo"], PRESET["revision"], keep=keep)
    need = sum(e["size"] or 0 for e in expected)
    os.makedirs(dest, exist_ok=True)
    print(f"{len(expected)} files, {need / 1e9:.1f} GB; {shutil.disk_usage(dest).free / 1e9:.0f} GB reported free", flush=True)

    if not args.verify_only:
        from huggingface_hub import snapshot_download
        t0 = time.time()
        snapshot_download(repo_id=PRESET["repo"], revision=PRESET["revision"], local_dir=dest, allow_patterns=[e["name"] for e in expected])
        print(f"download finished in {(time.time() - t0) / 60:.1f} min", flush=True)

    keep_original(dest)
    as_downloaded = [dict(e, name=CODE_FILE + ".orig") if e["name"] == CODE_FILE else e for e in expected]
    problems = verify_files(dest, as_downloaded, check_hash=not args.no_hash)
    if problems:
        print("\nVERIFICATION FAILED:")
        for pr in problems:
            print(f"  - {pr}")
        sys.exit(1)
    print(f"verified {len(expected)} files ({'sizes only' if args.no_hash else 'sizes + checksums'})", flush=True)
    apply_patch(dest)
    print(f"patched {CODE_FILE} for Python 3.9 (downloaded file kept as {CODE_FILE}.orig)", flush=True)

    write_marker(dest, PRESET["repo"], revision, expected, not args.no_hash, False)
    if not args.no_selfcheck:
        os.environ["DAM_ALLOW_UNCHECKED"] = "1"                                       # this run is what earns smoke_tested=true
        import torch
        from data.dam_captioner import DamCaptioner
        device = "cuda" if torch.cuda.is_available() else "cpu"
        t0 = time.time()
        cap = DamCaptioner(device, local_dir=dest)                                    # an error here is the result of this job: let it print in full
        print(f"loaded in {time.time() - t0:.0f}s; running the self-check...", flush=True)
        ok, report = cap.selfcheck()
        print(report, flush=True)
        if not ok:
            print("\nSELF-CHECK FAILED: the copy is not marked usable.")
            sys.exit(3)
        speed = cap.throughput()
        print(f"SELF-CHECK PASSED; {speed:.1f} captions/s on this {device}" + (f", peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if device == "cuda" else ""), flush=True)
        write_marker(dest, PRESET["repo"], revision, expected, not args.no_hash, True)
    print(f"\nREADY: {dest}")


if __name__ == "__main__":
    main()
