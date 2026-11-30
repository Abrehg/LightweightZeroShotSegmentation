"""Check every generated caption before it is tokenized. One shard at a time, resumable, inputs never modified.

Reads   captioned/<dataset>/shard_NN/{val,train}.json.gz     raw-text captions straight from data/caption_segmentation.py
Writes  verified/<dataset>/shard_NN/{val,train}.json.gz      same records, with unusable captions removed, plus an audit
        verified/<dataset>/shard_NN/<split>.report.json      counts per reason, thresholds, which judge produced them

For each caption: the deterministic rules (data/caption_rules.py) run first; what passes goes to the model judge
(data/caption_judge.py), which answers two yes/no questions in one forward pass each. A caption is kept only if the rules
pass AND the judge says it is coherent (P >= --coherent-min) AND does not describe a background (P <= --background-max).

A rejected caption becomes null, so the training loader never picks it; the text, the reasons and both probabilities stay in
`caption_audit` (image records: one entry per mask on the record; video records: one entry per object), so nothing is lost.
Slots already tokenized or already audited are left alone.

The model pass is the expensive part and the thresholds are cheap, so to try other thresholds do not re-judge: --rethreshold
re-applies them to the stored probabilities (CPU, minutes) and writes a new copy. Do this before tokenizing.

    python data/judge_captions.py --judge qwen2.5-7b --shard 3
    python data/judge_captions.py --judge jev-9b --shard 3 --coherent-min 0.6
    python data/judge_captions.py --summary-only --src-dir verified/sa1b/shard_03     # recount an existing result
    python data/judge_captions.py --rethreshold --shard 3 --coherent-min 0.7 --background-max 0.3 --dst-dir verified_t2/sa1b/shard_03

Next: tokenize the verified output (python data/caption_segmentation.py --mode tokenize --dst-dir <verified shard dir>).
"""
import argparse
import gzip
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

DEFAULT_WINDOW_RECORDS = 128      # about 90 captions (the rules drop a third before the model) = 180 prompts = 5 full batches of 32

from data.blip_local import local_model_ready  # noqa: E402
from data.caption_judge import DEFAULT_THRESHOLDS, PRESETS, default_dir, judge_captions, load_judge  # noqa: E402
from data.caption_rules import RULE_VERSION  # noqa: E402
from data.caption_segmentation import DEFAULT_SEG_DIR, exclusive_shard_lock, is_raw, iter_json_array, stream_split  # noqa: E402


def _slots(rec):
    """Yields (get_entry, put_entry, get_audit, put_audit) for each caption slot of a record. Reading never changes the record."""
    if rec["type"] == "image":
        def get_audit(i):
            a = rec.get("caption_audit")
            return a[i] if a else None

        def put_audit(v, i):
            rec.setdefault("caption_audit", [None] * len(rec["captions"]))[i] = v

        for i in range(len(rec["captions"])):
            yield (lambda i=i: rec["captions"][i], lambda v, i=i: rec["captions"].__setitem__(i, v),
                   lambda i=i: get_audit(i), lambda v, i=i: put_audit(v, i))
    else:
        for obj in rec["objects"]:
            yield (lambda o=obj: o["captions"], lambda v, o=obj: o.__setitem__("captions", v),
                   lambda o=obj: o.get("caption_audit"), lambda v, o=obj: o.__setitem__("caption_audit", v))


def judge_records(recs, judge, thresholds, judge_name):
    """Judges every raw-text caption in a window of records, in place, with ONE call to the judge. Returns how many captions were judged.

    The judge works on batches of prompts. With one caption per image (the usual setting at this scale) a single record is only two prompts,
    so judging record by record leaves the GPU nearly idle: a window of records keeps its batches full and lets the prompts be sorted by
    length, which wastes less on padding. The result for each caption is the same as judging it alone (the self-check proves batch and
    single agree); only the speed changes."""
    todo = []     # (setter, audit_setter, texts)
    for rec in recs:
        for get, put, get_audit, put_audit in _slots(rec):
            entry = get()
            if get_audit() is not None or not is_raw(entry):
                continue                          # already audited, empty, or already tokenized
            todo.append((put, put_audit, entry))
    if not todo:
        return 0
    flat = [t for _, _, texts in todo for t in texts]
    verdicts = judge_captions(judge, flat, thresholds)
    k = 0
    for put, put_audit, texts in todo:
        mine = verdicts[k:k + len(texts)]
        k += len(texts)
        kept = [t for t, v in zip(texts, mine) if v["ok"]]
        put(kept if kept else None)
        put_audit({"judge": judge_name, "checks": [dict(text=t, **v) for t, v in zip(texts, mine)]})
    return len(flat)


def judge_record(rec, judge, thresholds, judge_name):
    """One record at a time; the window version with a window of one."""
    return judge_records([rec], judge, thresholds, judge_name)


def rethreshold_record(rec, thresholds, stats):
    """Re-applies thresholds to the probabilities stored in caption_audit; no model needed. Tokenized slots are left alone."""
    for get, put, get_audit, _ in _slots(rec):
        audit = get_audit()
        if not audit:
            continue
        entry = get()
        if entry is not None and not is_raw(entry):
            stats["tokenized_skipped"] += 1               # token ids cannot be turned back into a decision; redo from verified/ before tokenizing
            continue
        kept = []
        for c in audit["checks"]:
            if c["p_coherent"] is not None:                # rule rejections have no probabilities and stay rejected
                reasons = []
                if not c["p_coherent"] >= thresholds["coherent_min"]:
                    reasons.append("judge_incoherent")
                if not c["p_background"] <= thresholds["background_max"]:
                    reasons.append("judge_background")
                c["ok"], c["reasons"] = not reasons, reasons
            if c["ok"]:
                kept.append(c["text"])
        put(kept if kept else None)
    return 0


def summarize_split(path):
    """Counts per outcome and per reason, read back from a verified file (correct across resumed runs)."""
    n_records = n_texts = n_ok = 0
    reasons = {}
    slots_kept = slots_dropped = 0
    judges = set()
    for rec in iter_json_array(path):
        n_records += 1
        for get, _, get_audit, _ in _slots(rec):
            audit = get_audit()
            if not audit:
                continue
            judges.add(audit["judge"])
            for c in audit["checks"]:
                n_texts += 1
                if c["ok"]:
                    n_ok += 1
                for r in c["reasons"]:
                    reasons[r] = reasons.get(r, 0) + 1
            if get() is None:
                slots_dropped += 1
            else:
                slots_kept += 1
    return {"records": n_records, "captions_checked": n_texts, "captions_kept": n_ok,
            "kept_fraction": round(n_ok / n_texts, 4) if n_texts else None,
            "slots_kept": slots_kept, "slots_dropped": slots_dropped,
            "rejections_by_reason": dict(sorted(reasons.items(), key=lambda kv: -kv[1])), "judges": sorted(judges)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--judge", choices=sorted(PRESETS), default=None, help="which local judge model (see data/fetch_judge.py)")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--dataset", choices=["sa1b", "sav"], default="sa1b")
    p.add_argument("--seg-dir", default=DEFAULT_SEG_DIR)
    p.add_argument("--shard", type=int, default=None, help="default: SLURM_ARRAY_TASK_ID")
    p.add_argument("--src-dir", default=None)
    p.add_argument("--dst-dir", default=None)
    p.add_argument("--splits", default="val,train")
    p.add_argument("--coherent-min", type=float, default=DEFAULT_THRESHOLDS["coherent_min"])
    p.add_argument("--background-max", type=float, default=DEFAULT_THRESHOLDS["background_max"])
    p.add_argument("--checkpoint-every", type=int, default=50)
    p.add_argument("--stop-after", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None, help="prompts per forward pass of the judge model (default: the judge's own, 32)")
    p.add_argument("--window-records", type=int, default=DEFAULT_WINDOW_RECORDS,
                   help="records judged together so the model's batches stay full (speed only; 1 = one record at a time). Default %(default)s")
    p.add_argument("--device", default=None)
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--rethreshold", action="store_true",
                   help="no model: re-apply --coherent-min/--background-max to the probabilities already stored in --src-dir "
                        "(default <seg>/verified/<dataset>/shard_NN) and write --dst-dir (required)")
    p.add_argument("--allow-unchecked", action="store_true",
                   help="use a judge whose self-check never passed (testing only; it may filter badly)")
    args = p.parse_args()

    if args.src_dir is None or args.dst_dir is None:
        if args.dataset != "sa1b":
            sys.exit("For --dataset sav pass --src-dir and --dst-dir.")
        shard = args.shard if args.shard is not None else os.environ.get("SLURM_ARRAY_TASK_ID")
        if shard is None:
            sys.exit("Pass --shard N, run as a SLURM array task, or give --src-dir and --dst-dir.")
        name = f"shard_{int(shard):02d}"
        if args.rethreshold:
            if args.dst_dir is None:
                sys.exit("--rethreshold needs an explicit --dst-dir (it must not overwrite the verified copy it reads).")
            args.src_dir = args.src_dir or os.path.join(args.seg_dir, "verified", "sa1b", name)
        else:
            args.src_dir = args.src_dir or os.path.join(args.seg_dir, "captioned", "sa1b", name)
            args.dst_dir = args.dst_dir or os.path.join(args.seg_dir, "verified", "sa1b", name)
    splits = [s for s in args.splits.split(",") if s]

    if args.summary_only:
        for split in splits:
            path = os.path.join(args.src_dir, f"{split}.json.gz")
            print(f"[{split}] {json.dumps(summarize_split(path), indent=2)}")
        return

    if args.rethreshold:
        if args.dst_dir is None or os.path.abspath(args.src_dir) == os.path.abspath(args.dst_dir):
            sys.exit("--rethreshold needs a --dst-dir different from --src-dir.")
        thresholds = {"coherent_min": args.coherent_min, "background_max": args.background_max}
        stats = {"tokenized_skipped": 0}
        print(f"rethreshold {thresholds} src={args.src_dir} dst={args.dst_dir}", flush=True)
        for split in splits:
            if not os.path.exists(os.path.join(args.src_dir, f"{split}.json.gz")):
                sys.exit(f"{args.src_dir}/{split}.json.gz not found")
            make = lambda: (lambda rec: rethreshold_record(rec, thresholds, stats))     # noqa: E731
            result = stream_split(os.path.join(args.src_dir, f"{split}.json.gz"), args.dst_dir, split, make,
                                  args.checkpoint_every, args.stop_after, unit="records")
            final = os.path.join(args.dst_dir, f"{split}.json.gz")
            if result in ("done", "skipped") and os.path.exists(final):
                report = summarize_split(final)
                report.update(thresholds=thresholds, rule_version=RULE_VERSION, rethresholded_from=args.src_dir,
                              summarized_at=time.strftime("%Y-%m-%d %H:%M:%S"))
                with open(os.path.join(args.dst_dir, f"{split}.report.json"), "w") as f:
                    json.dump(report, f, indent=2)
                print(f"[{split}] kept {report['captions_kept']}/{report['captions_checked']} captions ({report['kept_fraction']}); "
                      f"rejections: {report['rejections_by_reason']}", flush=True)
        if stats["tokenized_skipped"]:
            print(f"WARNING: {stats['tokenized_skipped']} slots were already tokenized and were left as they were.", flush=True)
        return

    if args.judge is None:
        sys.exit("--judge is required (one of: " + ", ".join(sorted(PRESETS)) + ")")
    cfg = PRESETS[args.judge]
    model_dir = args.model_dir or default_dir(args.judge)
    ready, reason = local_model_ready(model_dir)
    if not ready:
        sys.exit(f"Judge model '{args.judge}' is not ready: {reason}\nRun data/fetch_judge.sh with JUDGE={args.judge} first.")
    for split in splits:
        if not os.path.exists(os.path.join(args.src_dir, f"{split}.json.gz")):
            sys.exit(f"{args.src_dir}/{split}.json.gz not found; run data/caption_segmentation.py --mode generate first")
    with open(os.path.join(model_dir, "LOCAL_MODEL.json")) as f:
        marker = json.load(f)
        if not marker.get("smoke_tested") and not args.allow_unchecked:
            sys.exit(f"Judge '{args.judge}' has files verified but its self-check never passed (smoke_tested=false), so it is not "
                     f"known to separate good captions from bad. Re-run data/fetch_judge.sh, or pass --allow-unchecked for testing.")
    thresholds = {"coherent_min": args.coherent_min, "background_max": args.background_max}
    print(f"judge={args.judge} ({cfg['repo']}) thresholds={thresholds} rules=v{RULE_VERSION} window_records={args.window_records} "
          f"batch_size={args.batch_size or 'default'} src={args.src_dir} dst={args.dst_dir}", flush=True)

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    # The dtype that passed the self-check is recorded in the marker; JUDGE_DTYPE in the environment overrides it. Never judge in a dtype
    # the self-check did not pass (fp16 overflows to NaN on a V100 for some models).
    marker_dtype = marker.get("dtype")
    dtype = None if os.environ.get("JUDGE_DTYPE") or not marker_dtype else getattr(torch, marker_dtype)
    print(f"dtype: {os.environ.get('JUDGE_DTYPE') or marker_dtype or 'default for this GPU'}", flush=True)
    judge_holder = []

    def make_processor():
        if not judge_holder:
            judge_holder.append(load_judge(cfg["backend"], model_dir, device, dtype=dtype, batch_size=args.batch_size))
        judge = judge_holder[0]
        return lambda recs: judge_records(recs, judge, thresholds, judge.name)

    results = {}
    with exclusive_shard_lock(args.dst_dir, "judge"):
        for split in splits:
            results[split] = stream_split(os.path.join(args.src_dir, f"{split}.json.gz"), args.dst_dir, split, make_processor,
                                          args.checkpoint_every, args.stop_after, unit="captions judged", group_size=max(1, args.window_records))
            final = os.path.join(args.dst_dir, f"{split}.json.gz")
            if results[split] in ("done", "skipped") and os.path.exists(final):
                report = summarize_split(final)
                report.update(thresholds=thresholds, rule_version=RULE_VERSION, judge=args.judge, repo=cfg["repo"], revision=cfg["revision"],
                              summarized_at=time.strftime("%Y-%m-%d %H:%M:%S"))
                with open(os.path.join(args.dst_dir, f"{split}.report.json"), "w") as f:
                    json.dump(report, f, indent=2)
                print(f"[{split}] kept {report['captions_kept']}/{report['captions_checked']} captions "
                      f"({report['kept_fraction']}); rejections: {report['rejections_by_reason']}", flush=True)
    print(f"results: {results}", flush=True)
    if any(r == "stopped" for r in results.values()):
        sys.exit(3)


if __name__ == "__main__":
    main()
