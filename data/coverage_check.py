"""Is there a COVERAGE gap? How does the trained decoder do on the masks the first captioner failed on, when it is given the RIGHT caption?

    python data/coverage_check.py                                   # reads the two review label files, the shards they point into, and the decoder of job 4923716
    python data/coverage_check.py --device cpu --max-rows 40        # a quick look

Why. The noise probe (CHANGES.md 7zzj) says wrong captions are a small lever, so the case for recaptioning the 4.17 million rejected masks (7zzh) rests on COVERAGE: those masks are of the
kinds the first captioner could not describe (cutouts, background, scenery), they are absent from the pack, and the decoder has never seen them. If it is much worse on them than on ordinary
masks even when it is handed a correct caption, more data of that kind could help; if it is about as good, the recaption would add little the decoder does not already have.

What is measured. The 300 masks of the first review (`review/review_labels.jsonl`: 100 'kept' = ordinary masks from the pack, 100 rejected by the judge, 100 by the rules) and the 167 of them that
got a new caption in review_v3 (`review_v3/review_v3_labels.jsonl`). Your GOLD caption for a mask is the one you corrected it to, or the original when you called it good. Each mask goes through
the decoder (the best checkpoint of --checkpoint-dir, grid28) with
  gold      your caption                                                  <- the question: can the decoder segment this kind of mask when told what it is?
  original  the caption the first captioner wrote (for the rejected rows, the rejected one)
  recaption the new caption of review_v3 (167 rows only)
  wrong     another row's gold caption: the floor, how it does without the right text
and is scored by ranked IoU (the best k pixels by score, k = the true mask size), IoU at logit 0 and the training loss, at the stored image size, exactly as data/diagnose_decoder.py scores the
validation split (0.512 ranked IoU). Masks differ in size between the sets, and size drives the score (small 2-10% 0.41, medium 0.66, large 0.90 on the validation split), so each set is also
STANDARDISED to the validation split's mix of sizes, and the number of rows per size is printed. With 100 to 200 rows per set a difference below about 0.05 is within sampling noise
(bootstrap 95% intervals are printed).
Limits. The kept rows come from the first 3,000 records of their shards, which the decoder may have seen once in training (one pass over 7 million samples: its training loss was about its validation
loss); a gap on the rejected masks can also be inherent difficulty (ambiguous regions such as 'the sky') and not missing training data; the rows are a sample of 300, not the whole rejected set.
"""
import argparse
import collections
import json
import math
import os
SCRATCH_ROOT = os.environ.get("SCRATCH") or os.path.join(os.environ.get("CLUSTER_HOME", ""), "scratch")   # the cluster home comes from .secrets.env (see README)
import random
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

BINS = (("small 2-10%", 0.0, 0.10), ("medium 10-30%", 0.10, 0.30), ("large >30%", 0.30, 1.01))      # the single image below 2% of the validation split is folded into 'small'
VAL_SHARE = {"small 2-10%": 825 / 1199, "medium 10-30%": 251 / 1199, "large >30%": 124 / 1199}         # the validation split's mix (CHANGES.md 7zzf: 1 / 824 / 251 / 124)
VAL_REF = {"ranked": 0.512, "small 2-10%": 0.408, "medium 10-30%": 0.664, "large >30%": 0.896}         # job 4931252 (diagnostics/decoder_1124_1921.json), best checkpoint


def size_bin(frac):
    for name, lo, hi in BINS:
        if lo <= frac < hi:
            return name
    return BINS[-1][0]


def key_of(r):
    return (r["shard"].rstrip("/").split("/")[-1], int(r["record"]), int(r["slot"]))


def gold_of(r):
    return (r.get("corrected") or r["text"]).strip()


def load_rows(args):
    first = [json.loads(l) for l in open(args.first_labels) if l.strip()]
    v3 = {key_of(r): r for r in map(json.loads, (l for l in open(args.v3_labels) if l.strip()))}
    rows = []
    for r in first:
        if r["category"] not in ("kept", "judge", "rule"):
            continue
        rows.append({"key": key_of(r), "set": "kept" if r["category"] == "kept" else "rejected", "category": r["category"], "gold": gold_of(r), "original": r["text"].strip(),
                     "label": r["label"], "recaption": (v3[key_of(r)]["text"].strip() if key_of(r) in v3 else None)})
    if args.max_rows:
        per = max(1, args.max_rows // 3)
        keep, seen = [], collections.Counter()
        for r in rows:
            if seen[r["category"]] < per:
                keep.append(r)
                seen[r["category"]] += 1
        rows = keep
    return rows


def _fetch_shard(shard, wanted, seg_dir):
    """{(shard, record, slot): (image, mask)} for the wanted (record, slot) pairs of one shard, streaming its json array up to the last record needed."""
    from data.caption_segmentation import iter_json_array
    from data.segmentation import decode_seg_image, decode_seg_mask
    path = os.path.join(seg_dir, "verified", "sa1b", shard, "train.json.gz")
    last = max(i for i, _ in wanted)
    by_record = collections.defaultdict(list)
    for i, slot in wanted:
        by_record[i].append(slot)
    out, t0 = {}, time.time()
    for n, rec in enumerate(iter_json_array(path)):
        if n in by_record and rec.get("type") == "image":
            image = decode_seg_image(rec["image"])
            for slot in by_record[n]:
                out[(shard, n, slot)] = (image, decode_seg_mask(rec["masks"][slot]))
        if n >= last:
            break
    print(f"[records] {shard}: read {last + 1} records for {len(wanted)} masks in {time.time() - t0:.0f} s", flush=True)
    return out


def fetch_records(rows, seg_dir, cache_path=None):
    """{(shard, record, slot): (image uint8 [3,H,W], mask uint8 [H,W])}. The shards are streamed two at a time (the stream over the network, not the decoding, is the slow part: about 8 minutes a shard
    over an sshfs mount; five at once dropped the mount), and the decoded records are kept in cache_path (a file of this tool's own making) so that a rerun reads nothing."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    out = {}
    if cache_path and os.path.exists(cache_path):
        out = torch.load(cache_path, weights_only=False)
        print(f"[records] {len(out)} decoded records in {cache_path}", flush=True)
    need = collections.defaultdict(set)
    for r in rows:
        if r["key"] not in out:
            need[r["key"][0]].add((r["key"][1], r["key"][2]))
    if need:
        with ThreadPoolExecutor(max_workers=min(2, len(need))) as pool:                  # two streams: five at once overloaded the sshfs mount and dropped it
            for part in pool.map(lambda kv: _fetch_shard(kv[0], kv[1], seg_dir), sorted(need.items())):
                out.update(part)
        if cache_path:
            torch.save(out, cache_path)
    missing = [r["key"] for r in rows if r["key"] not in out]
    if missing:
        print(f"[records] {len(missing)} masks not found (left out): {missing[:3]} ...", flush=True)
    return out


def bootstrap_ci(xs, n=2000, seed=0):
    if len(xs) < 2:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--first-labels", default=os.path.join(REPO_ROOT, "review", "review_labels.jsonl"))
    p.add_argument("--v3-labels", default=os.path.join(REPO_ROOT, "review_v3", "review_v3_labels.jsonl"))
    p.add_argument("--seg-dir", default=os.environ.get("SEG_DIR", os.path.join(SCRATCH_ROOT, "segmentation")))
    p.add_argument("--teacher-dir", default=os.environ.get("TEACHER_DIR", os.path.join(REPO_ROOT, "weights")), help="CLIP text and Prior weights")
    p.add_argument("--checkpoint-dir", default=os.environ.get("CHECKPOINT_DIR", os.path.join(SCRATCH_ROOT, "weights_seg_v2")))
    p.add_argument("--variant", default=os.environ.get("SAM_VARIANT", "grid28"))
    p.add_argument("--device", default=None)
    p.add_argument("--records-cache", default=None, help="a file in which the decoded records are kept, so that a rerun does not read the shards again (about 8 minutes a shard over a network mount)")
    p.add_argument("--max-rows", type=int, default=0, help="a quick look: about this many rows (a third from each category)")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    args.no_clip_baseline = True

    import torch
    import torch.nn.functional as F
    from data.diagnose_decoder import best_checkpoint, hard_iou, load_models, ranked_iou
    from models.clip_model import CLIPTokenize
    from models.SAM_model import create_SAM, iou_loss

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    rows = load_rows(args)
    print(f"{len(rows)} labeled masks: {dict(collections.Counter(r['category'] for r in rows))}; {sum(r['recaption'] is not None for r in rows)} of them with a review_v3 recaption", flush=True)
    data = fetch_records(rows, args.seg_dir, args.records_cache)
    rows = [r for r in rows if r["key"] in data]

    text_encoder, prior, _ = load_models(args, torch, device)
    ckpt = best_checkpoint(args.checkpoint_dir, "sam_decoder")
    if not ckpt:
        sys.exit(f"no sam_decoder checkpoint in {args.checkpoint_dir}")
    decoder = create_SAM(variant=args.variant).to(device)
    decoder.load_weights(ckpt)
    decoder.eval()
    print(f"decoder: {ckpt} ({args.variant}); device {device}", flush=True)

    cache = {}

    def prior_of(text):
        if text not in cache:
            with torch.no_grad():
                cache[text] = prior(text_encoder(CLIPTokenize(text).to(device))).float()
        return cache[text]

    # the wrong-caption control: the gold caption of the previous row of the same set
    by_set = collections.defaultdict(list)
    for r in rows:
        by_set[r["set"]].append(r)
    for rs in by_set.values():
        for i, r in enumerate(rs):
            r["wrong"] = rs[i - 1]["gold"]

    results, t0 = [], time.time()
    for n, r in enumerate(rows):
        image, mask = data[r["key"]]
        frame = (image.float().div(255.0) if image.dtype == torch.uint8 else image.float()).unsqueeze(0).to(device)
        m = mask.float().to(device)
        frac = float(m.mean())
        for ctype in ("gold", "original", "recaption", "wrong"):
            text = r.get(ctype)
            if not text:
                continue
            with torch.no_grad():
                logits = decoder(frame, prior_of(text), decoder.init_memory(1, device), 0)[0]
            results.append({"key": list(r["key"]), "set": r["set"], "category": r["category"], "caption": ctype, "label": r["label"], "frac": frac, "bin": size_bin(frac),
                            "ranked": ranked_iou(logits, m), "hard": hard_iou(logits, m), "loss": float(iou_loss(logits, m)), "has_recaption": r["recaption"] is not None})
        if (n + 1) % 25 == 0:
            print(f"  {n + 1}/{len(rows)} masks, {time.time() - t0:.0f} s", flush=True)

    # ------------------------------------------------------------------------------------------------ the tables
    def pick(set_name=None, category=None, caption=None, recap_only=False):
        return [x for x in results if (set_name is None or x["set"] == set_name) and (category is None or x["category"] == category) and (caption is None or x["caption"] == caption)
                and (not recap_only or x["has_recaption"]) and x["ranked"] is not None]

    def summarize(xs):
        if not xs:
            return None
        rk = [x["ranked"] for x in xs]
        lo, hi = bootstrap_ci(rk)
        per_bin = {b: [x["ranked"] for x in xs if x["bin"] == b] for b, _, _ in BINS}
        std = sum(VAL_SHARE[b] * (sum(v) / len(v)) for b, v in per_bin.items() if v) / sum(VAL_SHARE[b] for b, v in per_bin.items() if v)
        return {"n": len(xs), "mask_pct": 100 * sum(x["frac"] for x in xs) / len(xs), "ranked": sum(rk) / len(rk), "ci": [lo, hi], "iou_at_0": sum(x["hard"] for x in xs if x["hard"] is not None) / max(1, sum(x["hard"] is not None for x in xs)),
                "loss": sum(x["loss"] for x in xs) / len(xs), "standardised": std, "by_bin": {b: {"n": len(v), "ranked": (sum(v) / len(v)) if v else None} for b, v in per_bin.items()}}

    f3 = lambda v: "  -  " if v is None or v != v else f"{v:5.3f}"      # noqa: E731
    table = [("kept (ordinary masks), gold caption", pick("kept", caption="gold")), ("kept, original caption", pick("kept", caption="original")), ("kept, wrong caption (control)", pick("kept", caption="wrong")),
             ("rejected (all), gold caption", pick("rejected", caption="gold")), ("   rejected by the rules, gold", pick(category="rule", caption="gold")), ("   rejected by the judge, gold", pick(category="judge", caption="gold")),
             ("rejected, original (rejected) caption", pick("rejected", caption="original")), ("rejected, wrong caption (control)", pick("rejected", caption="wrong")),
             ("rejected with a recaption: gold", pick("rejected", caption="gold", recap_only=True)), ("rejected with a recaption: the recaption", pick("rejected", caption="recaption")),
             ("rejected with a recaption: original", pick("rejected", caption="original", recap_only=True))]
    summary = {}
    print("\n" + "=" * 168)
    print(f"{'set, caption given to the decoder':44} {'n':>4} {'mask %':>6} | {'ranked IoU':>10} {'95% interval':>14} | {'standardised to val sizes':>25} | {'IoU@0':>6} {'loss':>6} | rows by size: small / medium / large (ranked)")
    for label, xs in table:
        s = summarize(xs)
        summary[label.strip()] = s
        if not s:
            continue
        bb = s["by_bin"]
        print(f"{label:44} {s['n']:4d} {s['mask_pct']:6.1f} | {s['ranked']:10.3f} {f3(s['ci'][0])}..{f3(s['ci'][1])} | {s['standardised']:25.3f} | {s['iou_at_0']:6.3f} {s['loss']:6.3f} | "
              + "  ".join(f"{bb[b]['n']:3d} ({f3(bb[b]['ranked'])})" for b, _, _ in BINS))
    print(f"{'(reference) the validation split, true captions':44} {1200:4d} {11.8:6.1f} | {VAL_REF['ranked']:10.3f} {'':14} | {VAL_REF['ranked']:25.3f} | {0.474:6.3f} {0.753:6.3f} | "
          + "  ".join(f"{int(round(VAL_SHARE[b] * 1199)):3d} ({VAL_REF[b]:5.3f})" for b, _, _ in BINS))
    print("=" * 168)
    k, rj = summary.get("kept (ordinary masks), gold caption"), summary.get("rejected (all), gold caption")
    if k and rj:
        gap_k, gap_v = k["standardised"] - rj["standardised"], VAL_REF["ranked"] - rj["standardised"]
        print(f"\nSize-standardised ranked IoU with the GOLD caption: rejected masks {rj['standardised']:.3f}, ordinary masks of the same review {k['standardised']:.3f}, validation split {VAL_REF['ranked']:.3f}. "
              f"The rejected masks are {gap_k:+.3f} below the ordinary ones ({gap_v:+.3f} below the validation split). Intervals of the unstandardised means: rejected {rj['ci'][0]:.3f}..{rj['ci'][1]:.3f}, "
              f"ordinary {k['ci'][0]:.3f}..{k['ci'][1]:.3f}.")
    out = args.out or os.path.join(REPO_ROOT, "diagnostics", f"coverage_{time.strftime('%m%d_%H%M')}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"decoder": ckpt, "variant": args.variant, "summary": summary, "rows": results, "val_reference": VAL_REF}, open(out, "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
