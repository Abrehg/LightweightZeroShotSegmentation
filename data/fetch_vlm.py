"""One-time local copy of the vision-language captioner (Qwen2-VL-7B-Instruct), verified file by file, then self-tested.

    python data/fetch_vlm.py                 # download, verify, load, name three synthetic pictures, measure speed
    python data/fetch_vlm.py --verify-only   # re-check an existing copy without downloading

Same safeguards as data/fetch_blip.py and data/fetch_judge.py: a pinned revision, every file checked against the Hub's sizes and checksums, and a marker
(LOCAL_MODEL.json) written only after everything passes. The self-check loads the model in float16 and then bfloat16 (the first to pass wins, as with the judge;
a V100 has no bf16 tensor cores, fp16 is faster but some models overflow) and asks it to name the marked region of three synthetic pictures. A model that fails
is NOT marked ready, and data/recaption_rejected.py refuses to use it. Run on a node with outbound access and one GPU (data/fetch_vlm.sh).
"""
import argparse
import gc
import json
import os
import shutil
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.blip_local import MARKER  # noqa: E402
from data.context_captioner import DEFAULT_DIR, PRESET  # noqa: E402
from data.fetch_blip import list_expected, verify_files, write_marker  # noqa: E402

REJECTED_PER_SHARD = 139000      # about 37% of a shard's 375,200 captions (CHANGES.md 7zl)


def keep(name):
    return name not in (".gitattributes", "README.md")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", default=None, help=f"default {DEFAULT_DIR}")
    p.add_argument("--no-hash", action="store_true")
    p.add_argument("--no-selfcheck", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--dtypes", default="auto", help="comma list tried in order, first to pass wins (default: float16 then bfloat16 below compute capability 8, else the reverse)")
    args = p.parse_args()

    dest = args.dest or DEFAULT_DIR
    print(f"{PRESET['repo']} @ {PRESET['revision'][:10]} -> {dest}", flush=True)
    revision, expected = list_expected(PRESET["repo"], PRESET["revision"], keep=keep)
    need = sum(e["size"] or 0 for e in expected)
    os.makedirs(dest, exist_ok=True)
    print(f"{len(expected)} files, {need / 1e9:.1f} GB to keep; {shutil.disk_usage(dest).free / 1e9:.0f} GB reported free", flush=True)

    if not args.verify_only:
        from huggingface_hub import snapshot_download
        t0 = time.time()
        snapshot_download(repo_id=PRESET["repo"], revision=PRESET["revision"], local_dir=dest, allow_patterns=[e["name"] for e in expected])
        print(f"download finished in {(time.time() - t0) / 60:.1f} min", flush=True)

    problems = verify_files(dest, expected, check_hash=not args.no_hash)
    if problems:
        print("\nVERIFICATION FAILED:")
        for pr in problems:
            print(f"  - {pr}")
        sys.exit(1)
    print(f"verified {len(expected)} files ({'sizes only' if args.no_hash else 'sizes + checksums'})", flush=True)

    checked, chosen, speed, peak, tried = False, None, None, None, []
    if not args.no_selfcheck:
        write_marker(dest, PRESET["repo"], revision, expected, not args.no_hash, False)       # the loader requires the marker
        os.environ["VLM_ALLOW_UNCHECKED"] = "1"                                               # this run is what earns smoke_tested=true
        import torch
        from data.context_captioner import ContextCaptioner
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if args.dtypes != "auto":
            names = [x.strip() for x in args.dtypes.split(",") if x.strip()]
        elif device != "cuda":
            names = ["float32"]
        else:
            names = ["float16", "bfloat16"] if torch.cuda.get_device_capability()[0] < 8 else ["bfloat16", "float16"]
        reached = False
        for name in names:
            cap, ok = None, False
            try:
                t0 = time.time()
                cap = ContextCaptioner(device, local_dir=dest, dtype=getattr(torch, name))
                print(f"[{name}] loaded on {device} in {time.time() - t0:.0f}s; running the self-check...", flush=True)
                reached = True
                ok, report = cap.selfcheck()
                print(report, flush=True)
                if ok:
                    try:
                        speed = cap.throughput()
                        peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None
                        print(f"[{name}] SELF-CHECK PASSED; {speed:.1f} captions/s on this {device}" + (f", peak GPU memory {peak:.1f} GB" if peak else "")
                              + f" (a shard's about {REJECTED_PER_SHARD:,} rejected captions would take about {REJECTED_PER_SHARD / speed / 3600:.1f} h)", flush=True)
                    except Exception as e:  # noqa: BLE001 -- a failed speed measurement must not undo a passed self-check
                        print(f"[{name}] SELF-CHECK PASSED (the speed measurement failed: {type(e).__name__}: {str(e)[:150]})", flush=True)
                else:
                    print(f"[{name}] SELF-CHECK FAILED", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[{name}] could not load or run: {type(e).__name__}: {str(e)[:300]}", flush=True)
            tried.append({"dtype": name, "passed": bool(ok)})
            cap = None
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            if ok:
                chosen = name
                break
        if chosen is None:
            os.remove(os.path.join(dest, MARKER))
            print(f"\nNo dtype passed ({', '.join(t['dtype'] for t in tried)}). Marker removed; this model is not usable as configured.")
            sys.exit(3 if reached else 2)
        checked = True
    write_marker(dest, PRESET["repo"], revision, expected, not args.no_hash, checked)
    if chosen:
        marker = os.path.join(dest, MARKER)
        with open(marker) as f:
            info = json.load(f)
        info.update(dtype=chosen, captions_per_second=round(speed, 2) if speed else None, peak_gpu_gb=round(peak, 1) if peak else None, tried=tried)
        with open(marker + ".tmp", "w") as f:
            json.dump(info, f, indent=2)
        os.replace(marker + ".tmp", marker)
    print(f"\nREADY: {dest}/{MARKER} written (self_checked={checked}" + (f", dtype={chosen}" if chosen else "") + (f", {speed:.1f} captions/s" if speed else "") + ")")


if __name__ == "__main__":
    main()
