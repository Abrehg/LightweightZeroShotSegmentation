"""Measure how fast the captioner really is on THIS GPU, for the real model, on real masks, across batch sizes and generation settings.

    python data/bench_captioner.py --model-dir <BLIP_LOCAL_DIR> --src <seg>/raw/sa1b/gpu_shards/shard_00/val.json.gz

Settings (the same prompt throughout; they differ in generation and in how the text is cleaned):
    approved        3 beams, up to 75 tokens, the approved cleaning only   what job 4859125 does (about 47 words, several sentences)
    short75         3 beams, up to 75 tokens, first sentence kept          the same generation, cleaned to the useful first sentence
    short32         3 beams, up to 32 tokens, first sentence kept          stops generating early: fewer decoding steps, so faster
    short32_greedy  1 beam,  up to 32 tokens, first sentence kept          fastest, cruder
For each (setting, batch size) it prints captions per second, seconds per caption, where the time goes (cutting the object out and
preprocessing, the model's generate call, decoding the text), the GPU memory used, and what that rate would mean for one 122,730-caption
shard and for all 30 shards of the 500K sample on 30 GPUs. 'kept%' is the share of captions that pass the rule layer (data/caption_rules.py), the yield that matters. It also compares the captions at the largest batch size with one-at-a-time
captions for the same masks, and saves example captions of each setting so the quality can be looked at.
"""
import argparse
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.caption_segmentation import BlipCaptioner, decode_image, decode_mask, iter_json_array  # noqa: E402
from data.blip_local import DEFAULT_LOCAL_DIR, local_model_ready  # noqa: E402
from data.caption_rules import rule_reasons  # noqa: E402

SETTINGS = {"approved": (3, 75, "approved"), "short75": (3, 75, "short"), "short32": (3, 32, "short"), "short32_greedy": (1, 32, "short")}
SHARD_CAPTIONS, SAMPLE_CAPTIONS = 122_730, 3_681_913


def load_pairs(src, n):
    pairs = []
    for rec in iter_json_array(src):
        if rec["type"] != "image":
            continue
        image = decode_image(rec["image"])
        pairs += [(image, decode_mask(m)) for m in rec["masks"]]
        if len(pairs) >= n:
            break
    return pairs[:n]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", default=DEFAULT_LOCAL_DIR)
    p.add_argument("--src", required=True, help="a train.json.gz or val.json.gz of image records")
    p.add_argument("--n-masks", type=int, default=192, help="real masks to draw from")
    p.add_argument("--batch-sizes", default="1,8,16,32,64")
    p.add_argument("--settings", default="approved,short75,short32,short32_greedy")
    p.add_argument("--single-n", type=int, default=8, help="masks timed at batch size 1 (it is slow)")
    p.add_argument("--out", default="bench_captioner.json")
    args = p.parse_args()

    import torch
    ready, reason = local_model_ready(args.model_dir)
    if not ready:
        sys.exit(f"model not ready: {reason}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}" + (f" ({torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB)" if device == "cuda" else ""), flush=True)
    pairs = load_pairs(args.src, args.n_masks)
    print(f"{len(pairs)} real masks from {args.src}", flush=True)
    t0 = time.time()
    cap = BlipCaptioner(device, args.model_dir)
    print(f"model loaded in {time.time() - t0:.0f}s ({cap.dtype})", flush=True)
    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]
    results, samples, outputs = [], {}, {}
    header = f"{'setting':9s} {'batch':>5s} {'masks':>5s} {'secs':>7s} {'capt/s':>7s} {'s/capt':>7s} {'prep%':>6s} {'gen%':>6s} {'dec%':>5s} {'GB':>5s} {'avg words':>9s} {'kept%':>6s} {'shard h':>8s} {'500K on 30 GPUs':>16s}"
    print("\n" + header, flush=True)
    for name in args.settings.split(","):
        cap.num_beams, cap.max_length, cap.style = SETTINGS[name]
        for B in batch_sizes:
            n = min(len(pairs), args.single_n if B == 1 else max(16, 2 * B))
            work = pairs[:n]
            cap.captions_for_batch(work[:min(B, 4)], 1, batch_size=B)                 # warm-up (kernels, allocator)
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            tm = {}
            t = time.perf_counter()
            caps = cap.captions_for_batch(work, 1, batch_size=B, timings=tm)
            dt = time.perf_counter() - t
            rate = n / dt
            gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
            words = sum(len(c[0].split()) for c in caps) / n
            tot = sum(tm.values()) or 1.0
            row = dict(setting=name, batch_size=B, masks=n, seconds=round(dt, 2), captions_per_s=round(rate, 3), s_per_caption=round(1 / rate, 3),
                       prep_pct=round(100 * tm.get("prep", 0) / tot), generate_pct=round(100 * tm.get("generate", 0) / tot), decode_pct=round(100 * tm.get("decode", 0) / tot),
                       gpu_gb=round(gb, 1), avg_words=round(words, 1), kept_pct=round(100 * sum(not rule_reasons(c[0]) for c in caps) / n), shard_hours=round(SHARD_CAPTIONS / rate / 3600, 1), sample_hours_30_gpus=round(SAMPLE_CAPTIONS / rate / 3600 / 30, 1))
            results.append(row)
            outputs[(name, B)] = [c[0] for c in caps[:8]]
            samples.setdefault(name, {})[str(B)] = [c[0] for c in caps[:12]]
            print(f"{name:9s} {B:>5d} {n:>5d} {dt:>7.1f} {rate:>7.2f} {1 / rate:>7.2f} {row['prep_pct']:>6d} {row['generate_pct']:>6d} {row['decode_pct']:>5d} {gb:>5.1f} {words:>9.1f} {row['kept_pct']:>6d} {row['shard_hours']:>8.1f} {row['sample_hours_30_gpus']:>13.1f} h", flush=True)
    print("\nCaptions at the largest batch size against one-at-a-time, same 8 masks (differences come from half-precision arithmetic):")
    for name in args.settings.split(","):
        if (name, 1) in outputs and (name, batch_sizes[-1]) in outputs:
            a, b = outputs[(name, 1)], outputs[(name, batch_sizes[-1])]
            print(f"  {name:9s} identical {sum(x == y for x, y in zip(a, b))}/{len(a)}")
    with open(args.out, "w") as f:
        json.dump({"device": device, "dtype": str(cap.dtype), "results": results, "samples": samples}, f, indent=1)
    print(f"\nsaved {args.out} (example captions per setting are in it)")


if __name__ == "__main__":
    main()
