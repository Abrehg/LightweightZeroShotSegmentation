"""One-time local copy of a caption-judge model, verified file by file, then self-checked.

    python data/fetch_judge.py --judge qwen2.5-7b      # works on the current transformers 4.x environment
    python data/fetch_judge.py --judge jev-9b          # needs transformers 5.x / Python 3.10+; may not load on this cluster
    python data/fetch_judge.py --judge qwen2.5-0.5b    # tiny, for testing the pipeline

Same safeguards as data/fetch_blip.py: pinned revision, only the files that are needed, every file checked against the Hub's
sizes and checksums, and a marker (LOCAL_MODEL.json) written only after everything passes. The final step loads the model and
runs its self-check (does P(yes) separate obvious good captions from nonsense, and does padding leave results unchanged). For
JEV it also has to reproduce the model card's published example. A model that fails is NOT marked ready.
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
from data.caption_judge import PRESETS, default_dir, load_judge  # noqa: E402
from data.fetch_blip import list_expected, verify_files, write_marker  # noqa: E402


def default_dtypes(torch, device):
    """Order to try: fp16 first below compute capability 8.0 (V100: fast tensor cores, but some models overflow), then bf16 (slower there, never overflows)."""
    if device != "cuda":
        return ["float32"]
    return ["float16", "bfloat16"] if torch.cuda.get_device_capability()[0] < 8 else ["bfloat16", "float16"]


def throughput(judge, n_captions=64):
    """Captions per second for short captions (two questions each), after a warm-up pass. Measured on this hardware, with this dtype."""
    import torch
    from data.caption_judge import SELFCHECK_CASES
    texts = [c for c, _, _ in SELFCHECK_CASES]
    pairs = [(q, texts[i % len(texts)]) for i in range(n_captions) for q in ("coherent", "background")]
    judge.p_true(pairs[:8])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.time()
    judge.p_true(pairs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return n_captions / (time.time() - t)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--judge", required=True, choices=sorted(PRESETS))
    p.add_argument("--dest", default=None)
    p.add_argument("--no-hash", action="store_true")
    p.add_argument("--no-selfcheck", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--dtypes", default="auto", help="comma list tried in order, first to pass the self-check wins (default: float16 then bfloat16 on a V100; "
                   "float32 does not fit a 7B model in 32 GB)")
    args = p.parse_args()

    cfg = PRESETS[args.judge]
    dest = args.dest or default_dir(args.judge)
    print(f"{args.judge}: {cfg['repo']} @ {cfg['revision'][:10]} -> {dest}", flush=True)
    revision, expected = list_expected(cfg["repo"], cfg["revision"], keep=cfg["keep"])
    need = sum(e["size"] or 0 for e in expected)
    os.makedirs(dest, exist_ok=True)
    print(f"{len(expected)} files, {need / 1e9:.1f} GB to keep; {shutil.disk_usage(dest).free / 1e9:.0f} GB reported free", flush=True)

    if not args.verify_only:
        from huggingface_hub import snapshot_download
        t0 = time.time()
        snapshot_download(repo_id=cfg["repo"], revision=cfg["revision"], local_dir=dest,
                          allow_patterns=[e["name"] for e in expected])
        print(f"download finished in {(time.time() - t0) / 60:.1f} min", flush=True)

    problems = verify_files(dest, expected, check_hash=not args.no_hash)
    if problems:
        print("\nVERIFICATION FAILED:")
        for pr in problems:
            print(f"  - {pr}")
        sys.exit(1)
    print(f"verified {len(expected)} files ({'sizes only' if args.no_hash else 'sizes + checksums'})", flush=True)

    checked, chosen, speed, tried = False, None, None, []
    if not args.no_selfcheck:
        write_marker(dest, cfg["repo"], revision, expected, not args.no_hash, False)    # the loaders require the marker
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        names = default_dtypes(torch, device) if args.dtypes == "auto" else [x.strip() for x in args.dtypes.split(",") if x.strip()]
        reached_selfcheck = False
        for name in names:
            judge, ok = None, False
            try:
                t0 = time.time()
                judge = load_judge(cfg["backend"], dest, device, dtype=getattr(torch, name))
                print(f"[{name}] loaded on {device} in {time.time() - t0:.0f}s; running self-check...", flush=True)
                reached_selfcheck = True
                ok, report = judge.selfcheck()
                print(report, flush=True)
                if ok:
                    try:
                        speed = throughput(judge)
                        print(f"[{name}] SELF-CHECK PASSED; {speed:.1f} captions/s on this {device} "
                              f"(a shard of about 123,000 captions would take about {123000 / speed / 3600:.1f} h)", flush=True)
                    except Exception as e:  # noqa: BLE001 -- a failed speed measurement must not undo a passed self-check
                        speed = None
                        print(f"[{name}] SELF-CHECK PASSED (the speed measurement failed: {type(e).__name__}: {str(e)[:150]})", flush=True)
                else:
                    print(f"[{name}] SELF-CHECK FAILED", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[{name}] could not load or run: {type(e).__name__}: {str(e)[:300]}", flush=True)
            tried.append({"dtype": name, "passed": bool(ok)})
            judge = None
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            if ok:
                chosen = name
                break
        if chosen is None:
            os.remove(os.path.join(dest, MARKER))
            print(f"\nNo dtype passed ({', '.join(t['dtype'] for t in tried)}). Marker removed; this judge is not usable as configured.")
            sys.exit(3 if reached_selfcheck else 2)
        checked = True
    write_marker(dest, cfg["repo"], revision, expected, not args.no_hash, checked)
    if chosen:
        marker = os.path.join(dest, MARKER)
        with open(marker) as f:
            info = json.load(f)
        info.update(dtype=chosen, captions_per_second=round(speed, 2) if speed else None, tried=tried)
        with open(marker + ".tmp", "w") as f:
            json.dump(info, f, indent=2)
        os.replace(marker + ".tmp", marker)
    print(f"\nREADY: {dest}/{MARKER} written (self_checked={checked}" + ((f", dtype={chosen}" + (f", {speed:.1f} captions/s" if speed else "")) if chosen else "") + ")")

if __name__ == "__main__":
    main()
