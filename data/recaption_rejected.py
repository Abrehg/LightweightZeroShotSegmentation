"""Caption AGAIN, from the whole picture, the masks whose first caption was rejected, and keep the new caption as a small overlay.

    python data/recaption_rejected.py pilot --review-dir review --out-dir review_v2    # FIRST: the 300 reviewed rows, scored against your corrections
    python data/recaption_rejected.py shard --shard 3                                  # one shard (the packed GPU job calls this for each shard)
    python data/recaption_rejected.py shard --shard 3 --reasons judge --stop-after 200 # only the judge's rejections, a small test

Why (CHANGES.md 7zp): of the 300 hand-labeled captions, 174 were bad and only about 15% of those could be fixed by deleting words; the rest needed the picture
(a sky mask described by the people in front of it, a floor named after the person standing on it). The first captioner only saw a cut-out on black. The model
here (data/context_captioner.py, Qwen2-VL-7B) sees the whole image with the object marked, and a close-up when the object is small.

What it reads and writes, per shard (nothing is modified; no image is copied):
  reads   verified/sa1b/shard_NN/{val,train}.json.gz        the judged records (the images, masks, captions, and why each caption was rejected)
  writes  recaptioned/sa1b/shard_NN/{val,train}.json.gz     ONE SMALL RECORD PER INPUT RECORD, in the same order:
              {"type": "image", "key": <12 hex digits of the image>, "n": <number of caption slots>,
               "recaption": [{"slot": 3, "text": "the blue sky", "ok": true, "reasons": [], "raw": "<what the model said>"}]}
          recaptioned/sa1b/shard_NN/<split>.report.json      counts, the model, the prompt version and the settings
A slot is offered again only if its first caption was generated and then rejected (by the rules, or by the judge); kept captions are never touched, and a mask
that was never captioned is not captioned. The new caption must pass the same rules (data/caption_rules.py) and must not talk about the marking.

How it is used: data/finalize_segmentation.py --recaptioned <root> reads this overlay next to verified/ and fills a slot with the new caption only if that slot
is still rejected at the thresholds in use (a looser threshold that restores the first caption wins). The new captions get no judge probabilities, on purpose:
the text-only judge could not tell a wrong object from a right one (data/judge_review.py score shows how little it added).
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import random
import re
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.caption_segmentation import (DEFAULT_SEG_DIR, decode_image, decode_mask, exclusive_shard_lock, iter_json_array,  # noqa: E402
                                       stream_split)

DEFAULT_WINDOW_RECORDS = 96       # records processed together: about 35 captions to redo, a few full batches
REASON_FILTERS = ("all", "rule", "judge")
ARTICLES = frozenset("a an the".split())


# ------------------------------------------------------------------------------------------------------------ the overlay
def image_key(rec):
    """12 hex digits that identify the image of a record: lets the overlay prove it belongs to the verified record it is applied to."""
    img = rec["image"]
    mid = len(img) // 2
    return hashlib.sha1((img[mid:mid + 256] + str(len(img))).encode()).hexdigest()[:12]


def rejected_slots(rec, reasons="all"):
    """[(slot, first rejected text, reasons)] for the masks of an image record that were captioned and then rejected. Video records and slots that were
    kept or never captioned give nothing. reasons: 'rule' = only rule rejections, 'judge' = only judge rejections, 'all'."""
    if rec.get("type") != "image":
        return []
    audits = rec.get("caption_audit") or []
    out = []
    for slot, caption in enumerate(rec["captions"]):
        audit = audits[slot] if slot < len(audits) else None
        if caption is not None or not audit or not audit.get("checks"):
            continue
        why = sorted({r for c in audit["checks"] for r in c.get("reasons", [])})
        is_judge = any(r.startswith("judge_") for r in why)
        if (reasons == "rule" and is_judge) or (reasons == "judge" and not is_judge):
            continue
        out.append((slot, audit["checks"][0].get("text"), why))
    return out


def recaption_window(recs, captioner, reasons="all"):
    """In place: each record of the window becomes its small overlay record. One call to the captioner covers every rejected slot of the window.
    Returns how many captions were generated."""
    overlays, jobs = [], []
    for ri, rec in enumerate(recs):
        is_image = rec.get("type") == "image"
        overlays.append({"type": rec.get("type"), "key": image_key(rec) if is_image else None,
                         "n": len(rec["captions"]) if is_image else len(rec.get("objects", [])), "recaption": []})
        slots = rejected_slots(rec, reasons)
        if slots:
            image = decode_image(rec["image"])                  # one JPEG decode per record
            for slot, _, _ in slots:
                jobs.append((ri, slot, image, decode_mask(rec["masks"][slot])))
    if jobs:
        for (ri, slot, _, _), (text, why, raw) in zip(jobs, captioner.caption_pairs([(j[2], j[3]) for j in jobs])):
            overlays[ri]["recaption"].append({"slot": slot, "text": text, "ok": bool(text) and not why, "reasons": why, "raw": raw})
    for rec, ov in zip(recs, overlays):
        rec.clear()
        rec.update(ov)
    return len(jobs)


def apply_overlay(rec, ov, stats):
    """Puts the usable recaptions of overlay record `ov` into the verified record `rec`. Only a slot that is still rejected (null) is filled; the original check
    stays in caption_audit and the new one is added to it (source 'recaption', no probabilities). stats counts: offered, applied, unusable, already_kept."""
    if ov is None:
        return
    if ov.get("type") != rec.get("type"):
        raise RuntimeError(f"overlay record is a {ov.get('type')} but the record is a {rec.get('type')}: the overlay does not belong to this shard")
    if rec["type"] != "image":
        return
    if ov["key"] != image_key(rec) or ov["n"] != len(rec["captions"]):
        raise RuntimeError("an overlay record does not match its verified record (different image or slot count): the overlay was made from another copy of "
                           "the shard, or from another order of records. Recaption again from the verified folder you are finalizing.")
    for item in ov["recaption"]:
        stats["offered"] += 1
        i = item["slot"]
        if not item["ok"]:
            stats["unusable"] += 1
        elif rec["captions"][i] is not None:
            stats["already_kept"] += 1                          # a looser threshold restored the first caption: it wins
        else:
            rec["captions"][i] = [item["text"]]
            audit = (rec.get("caption_audit") or [None] * len(rec["captions"]))[i]
            if audit is not None:
                audit["checks"].append({"text": item["text"], "ok": True, "reasons": [], "p_coherent": None, "p_background": None, "source": "recaption"})
            stats["applied"] += 1


def summarize_overlay(path):
    """Counts read back from a finished overlay file (correct across resumed runs)."""
    n_records = offered = ok = 0
    reasons = collections.Counter()
    words = 0
    for ov in iter_json_array(path):
        n_records += 1
        for item in ov["recaption"]:
            offered += 1
            if item["ok"]:
                ok += 1
                words += len(item["text"].split())
            for r in item["reasons"]:
                reasons[r] += 1
    return {"records": n_records, "captions_offered": offered, "usable": ok, "usable_fraction": round(ok / offered, 4) if offered else None,
            "mean_words_of_usable": round(words / ok, 2) if ok else None, "unusable_by_reason": dict(reasons.most_common())}


# ----------------------------------------------------------------------------------------------------------- examples
def pick_examples(rows, n, max_words=6):
    """n short corrected captions from the labeled rows, chosen by a fixed hash of the row id (the same rows every time), to show the model the style wanted.
    Returns (texts, ids of the rows used)."""
    pool = [r for r in rows if r.get("corrected") and r["corrected"].strip() and 1 <= len(r["corrected"].split()) <= max_words]
    pool.sort(key=lambda r: hashlib.sha1(str(r["id"]).encode()).hexdigest())
    texts, ids = [], []
    for r in pool:
        t = r["corrected"].strip().lower().rstrip(".")
        if t not in texts:
            texts.append(t)
            ids.append(r["id"])
        if len(texts) >= n:
            break
    return texts, ids


def load_examples(args):
    from data.context_captioner import DEFAULT_EXAMPLES
    if args.examples:
        return [e.strip() for e in args.examples.split(";") if e.strip()], []
    examples_file = getattr(args, "examples_file", None)
    if examples_file and os.path.exists(examples_file):                      # frozen by the pilot: every shard sees the same examples
        texts = [line.strip() for line in open(examples_file) if line.strip()]
        if texts:
            return texts, []
    if args.examples_from:
        rows = [json.loads(line) for line in open(args.examples_from) if line.strip()]
        texts, ids = pick_examples(rows, args.n_examples)
        if texts:
            return texts, ids
        print(f"[examples] {args.examples_from} has no corrected captions; using the built-in examples", flush=True)
    return list(DEFAULT_EXAMPLES), []


def make_captioner(args, examples):
    import torch
    from data.context_captioner import DEFAULT_DIR, ContextCaptioner
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if getattr(args, "backend", "qwen") == "dam":                            # a captioner that is given the mask itself (data/dam_captioner.py)
        from data.dam_captioner import DEFAULT_DIR as DAM_DIR, DamCaptioner
        return DamCaptioner(device, local_dir=args.model_dir or DAM_DIR)
    return ContextCaptioner(device, local_dir=args.model_dir or DEFAULT_DIR, side=args.side, views=args.views, color=args.color,
                            batch_size=args.batch_size, examples=examples, dim=args.dim, style=args.style, fill=args.fill, shape=args.shape, typed=args.typed)


# ----------------------------------------------------------------------------------------------------------- shard run
def cmd_shard(args):
    from data.context_captioner import PROMPT_VERSION
    shard = args.shard if args.shard is not None else os.environ.get("SLURM_ARRAY_TASK_ID")
    if args.src_dir is None or args.dst_dir is None:
        if shard is None:
            sys.exit("Pass --shard N, run as a SLURM array task, or give --src-dir and --dst-dir.")
        name = f"shard_{int(shard):02d}"
        args.src_dir = args.src_dir or os.path.join(args.seg_dir, "verified", "sa1b", name)
        args.dst_dir = args.dst_dir or os.path.join(args.seg_dir, "recaptioned", "sa1b", name)
    splits = [s for s in args.splits.split(",") if s]
    for split in splits:
        if not os.path.exists(os.path.join(args.src_dir, f"{split}.json.gz")):
            sys.exit(f"{args.src_dir}/{split}.json.gz not found: the shard has to be judged first (it is read from the verified folder).")
    examples, example_ids = load_examples(args)
    print(f"recaption shard src={args.src_dir} dst={args.dst_dir} reasons={args.reasons} views={args.views} style={args.style} fill={args.fill} dim={args.dim} side={args.side} color={args.color} "
          f"batch={args.batch_size} window={args.window_records} prompt v{PROMPT_VERSION}\nexamples shown to the model: {examples}", flush=True)
    holder = []

    def make_processor():
        if not holder:
            holder.append(make_captioner(args, examples))
        cap = holder[0]
        process = lambda recs: recaption_window(recs, cap, args.reasons)       # noqa: E731
        process.profile = cap.profile
        return process

    results = {}
    with exclusive_shard_lock(args.dst_dir, "recaption"):
        for split in splits:
            results[split] = stream_split(os.path.join(args.src_dir, f"{split}.json.gz"), args.dst_dir, split, make_processor, args.checkpoint_every,
                                          args.stop_after, unit="captions redone", group_size=max(1, args.window_records))
            final = os.path.join(args.dst_dir, f"{split}.json.gz")
            if results[split] in ("done", "skipped") and os.path.exists(final):
                report = summarize_overlay(final)
                report.update(model=holder[0].name if holder else None, prompt_version=PROMPT_VERSION, reasons=args.reasons, views=args.views, side=args.side,
                              color=args.color, dim=args.dim, style=args.style, fill=args.fill, shape=args.shape, typed=args.typed, examples=examples, source=args.src_dir, summarized_at=time.strftime("%Y-%m-%d %H:%M:%S"))
                with open(os.path.join(args.dst_dir, f"{split}.report.json"), "w") as f:
                    json.dump(report, f, indent=2)
                print(f"[{split}] {report['usable']}/{report['captions_offered']} new captions usable ({report['usable_fraction']}); "
                      f"unusable: {report['unusable_by_reason']}", flush=True)
    print(f"results: {results}", flush=True)
    if any(r == "stopped" for r in results.values()):
        sys.exit(3)


# --------------------------------------------------------------------------------------------------------------- pilot
def content_words(text):
    from data.caption_rules import FUNCTION_WORDS
    return {w for w in re.findall(r"[a-z]+", (text or "").lower()) if w not in FUNCTION_WORDS and w not in ARTICLES}


def word_f1(reference, candidate):
    """F1 of the content words (articles and function words ignored) of `candidate` against `reference`: 1.0 = the same words, 0.0 = none in common. Extra words
    cost precision, so a long caption that contains your short one scores below it (your corrections are short on purpose)."""
    ref, cand = content_words(reference), content_words(candidate)
    if not ref and not cand:
        return 1.0
    both = len(ref & cand)
    if not both:
        return 0.0
    p, r = both / len(cand), both / len(ref)
    return 2 * p * r / (p + r)


def same_after_articles(a, b):
    norm = lambda t: " ".join(w for w in re.findall(r"[a-z]+", (t or "").lower()) if w not in ARTICLES)     # noqa: E731
    return norm(a) == norm(b) and norm(a) != ""


def pilot_report(rows, speed=None, side_by_side=24):
    """rows: dicts with text (the first caption), new (or None), reasons, category, label, corrected. Prints and returns the summary numbers."""
    mean = lambda xs: (sum(xs) / len(xs)) if xs else float("nan")           # noqa: E731
    print(f"\npilot: {len(rows)} masks recaptioned" + (f", {speed:.1f} captions/s on this GPU (a shard's ~139,000 rejected captions: about {139000 / speed / 3600:.1f} h; "
                                                       f"30 shards on 30 GPUs in one round)" if speed else ""))
    out = {}
    for cat in ("rule", "judge", "kept"):
        rs = [r for r in rows if r["category"] == cat]
        if not rs:
            continue
        usable = [r for r in rs if r["new"] and not r["reasons"]]
        scored = [r for r in rs if r.get("corrected") and not r.get("is_example")]
        line = {"n": len(rs), "usable": len(usable) / len(rs)}
        print(f"  {cat:6} n={len(rs):3}  new caption passes the rules: {100 * len(usable) / len(rs):.0f}%", end="")
        if scored:
            old_rec = mean([word_f1(r["corrected"], r["text"]) for r in scored])
            new_rec = mean([word_f1(r["corrected"], r["new"]) for r in scored])
            exact = sum(same_after_articles(r["corrected"], r["new"]) for r in scored) / len(scored)
            exact_old = sum(same_after_articles(r["corrected"], r["text"]) for r in scored) / len(scored)
            line.update(old_f1=old_rec, new_f1=new_rec, exact=exact, scored=len(scored))
            print(f" | against YOUR corrections (n={len(scored)}): word overlap with yours (F1): first caption {100 * old_rec:.0f}%, new {100 * new_rec:.0f}%; "
                  f"identical to yours {100 * exact_old:.0f}% -> {100 * exact:.0f}%", end="")
        print()
        out[cat] = line
    bad = [r for r in rows if r.get("label") == "bad" and r.get("corrected") and not r.get("is_example")]
    if bad:
        print(f"  the {len(bad)} captions you labeled BAD: word overlap with your correction (F1): first caption {100 * mean([word_f1(r['corrected'], r['text']) for r in bad]):.0f}%, "
              f"new {100 * mean([word_f1(r['corrected'], r['new']) for r in bad]):.0f}%; new caption passes the rules {100 * mean([1.0 if (r['new'] and not r['reasons']) else 0.0 for r in bad]):.0f}%")
    print("  words per caption: first %.1f, yours %.1f, new %.1f" % (mean([len(r["text"].split()) for r in rows]),
          mean([len(r["corrected"].split()) for r in rows if r.get("corrected")]), mean([len((r["new"] or "").split()) for r in rows])))
    top = collections.Counter(r["new"] for r in rows if r["new"]).most_common(4)
    print("  most repeated new captions:", ", ".join(f"{t!r} x{n}" for t, n in top))
    why = collections.Counter(x for r in rows for x in r["reasons"])
    print("  new captions the rules would drop, by reason:", dict(why.most_common()) or "none")
    print(f"\nside by side (first caption | YOURS | NEW) for {side_by_side} rows, rule-rejected first:")
    order = sorted(rows, key=lambda r: ({"rule": 0, "judge": 1, "kept": 2}.get(r["category"], 3), r["id"]))
    for r in order[:side_by_side]:
        print(f"  [{r['category']:5}/{(r.get('label') or '-'):4}] {r['text'][:46]!r:50} | {(r.get('corrected') or '-')[:36]!r:40} | {(r['new'] or '-')[:60]!r}"
              + (f"  <- {','.join(r['reasons'])}" if r["reasons"] else ""))
    return out


# Settings the pilot compares with --sweep, all in one job (the model is loaded once). The first one is the default.
# Settings the pilot compares with --sweep, all in one job (the model is loaded once). The first one is what --make-review writes unless --review-setting names another.
#  v3 (second round, after job 4913334 showed that the region alone beats the whole image): the reference 'cut'; the two other fills (a different fill changes what the model
#  says, and when two fills agree the caption is right far more often); 'short' (2 to 4 words, no details: 'blue sky with clouds' was wrong for a clear sky); 'typed' (first ask
#  whether the region is an object or scenery, then ask for that sort of caption).
#  v2 (first round): the whole-image settings against the region alone.
SWEEPS = {
    "dam": [("dam-name", {"prompt": "name"}), ("dam-what", {"prompt": "what"}), ("dam-sentence", {"prompt": "sentence"})],      # --backend dam: three ways of asking
    "v3": [("cut", {"views": "cut"}), ("cut-black", {"views": "cut", "fill": "black"}), ("cut-gray", {"views": "cut", "fill": "gray"}),
           ("cut-short", {"views": "cut", "shape": "short"}), ("cut-typed", {"views": "cut", "typed": True})],
    "v2": [("cutwhole", {}), ("cut", {"views": "cut"}), ("cut-black", {"views": "cut", "fill": "black"}), ("blur", {"views": "whole", "style": "blur"}), ("old", {"views": "auto"})],
}
CONSENSUS = ("cut", "cut-black", "cut-gray")     # a caption is kept when its fill and at least one other fill say about the same thing
STUFF = frozenset("sky clouds cloud ground floor wall walls ceiling grass road street sidewalk pavement water sea ocean lake river sand snow field fields carpet cobblestone "
                  "forest trees tree mountain mountains hill hillside surface roof".split())
MATCH_F1 = 0.5       # a new caption "matches" your correction when their word overlap (F1) is at least this: a strict proxy (a right caption in other words does not match)


def overall(rows):
    """Over all scored rows: share of new captions that pass the rules, mean word overlap (F1) with your correction, share identical to it."""
    usable = [1.0 if (r["new"] and not r["reasons"]) else 0.0 for r in rows]
    scored = [r for r in rows if r.get("corrected") and not r.get("is_example")]
    f1 = [word_f1(r["corrected"], r["new"]) for r in scored]
    exact = [1.0 if same_after_articles(r["corrected"], r["new"]) else 0.0 for r in scored]
    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0            # noqa: E731
    # the failure seen in the first pilot: your correction names a region (sky, floor, wall, water...) and the new caption names something else in the picture
    gold_region = [r for r in scored if content_words(r["corrected"]) & STUFF]
    region = mean([1.0 if (content_words(r["corrected"]) & content_words(r["new"]) & STUFF) else 0.0 for r in gold_region])
    counts = collections.Counter(r["new"] for r in rows if r["new"])
    repeat = (counts.most_common(1)[0][1] / len(rows)) if counts else 0.0           # one caption given to many masks: copying an example, or a fixed habit
    match = mean([1.0 if word_f1(r["corrected"], r["new"]) >= MATCH_F1 else 0.0 for r in scored])
    return {"usable": mean(usable), "f1": mean(f1), "exact": mean(exact), "scored": len(scored), "region": region, "n_region": len(gold_region), "repeat": repeat,
            "top": counts.most_common(1)[0][0] if counts else None, "match": match}


def auc(pos, neg):
    """Chance that a random positive scores above a random negative (ties count half): 0.5 = no information, 1.0 = perfect. nan when either list is empty."""
    if not pos or not neg:
        return float("nan")
    ordered = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg], key=lambda t: t[0])
    ranks, i = [0.0] * len(ordered), 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1][0] == ordered[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    r_pos = sum(r for r, (_, y) in zip(ranks, ordered) if y == 1)
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def print_thresholds(title, items, thresholds=(0.1, 0.3, 0.5, 0.7, 0.9)):
    """items: [(P(yes), is_good)]. For each threshold: how many are kept, how many of those are good, how many of the good ones are lost."""
    if not items:
        print(f"  {title}: no rows")
        return
    n, good = len(items), sum(1 for _, g in items if g)
    print(f"  {title}: n={n}, good now {100 * good / n:.0f}%, AUC {auc([p for p, g in items if g], [p for p, g in items if not g]):.2f}")
    for t in thresholds:
        kept = [g for p, g in items if p >= t]
        print(f"      P(yes) >= {t:.1f}: keeps {100 * len(kept) / n:3.0f}%, of those good {100 * sum(kept) / len(kept) if kept else float('nan'):3.0f}%, "
              f"good ones lost {100 * (1 - sum(kept) / good) if good else float('nan'):3.0f}%")


def unique_dir(path):
    """`path`, or `path_<time>` if it exists already: a review set you may have started labeling is never overwritten."""
    if not os.path.exists(path):
        return path
    alt = f"{path.rstrip('/')}_{time.strftime('%m%d_%H%M')}"
    print(f"NOTE: {path} exists; writing {alt} instead (nothing there is overwritten)", flush=True)
    return alt


def consensus_block(by_setting, names=CONSENSUS):
    """Prints how a vote between fills does: keep the caption of the first setting only when another fill's caption says about the same (word overlap F1 >= 0.5)."""
    if not all(n in by_setting for n in names):
        return
    base = by_setting[names[0]]
    others = [by_setting[n] for n in names[1:]]
    usable = lambda r: bool(r["new"]) and not r["reasons"]            # noqa: E731
    keep = [i for i, r in enumerate(base) if usable(r) and any(usable(o[i]) and word_f1(r["new"], o[i]["new"]) >= 0.5 for o in others)]
    scored = [i for i in keep if base[i].get("corrected") and not base[i].get("is_example")]
    all_scored = [i for i, r in enumerate(base) if r.get("corrected") and not r.get("is_example")]
    mean = lambda xs: (sum(xs) / len(xs)) if xs else float("nan")       # noqa: E731
    print(f"\n  vote of {', '.join(names)}: keeps {100 * len(keep) / len(base):.0f}% of the masks; among the kept ones that you corrected (n={len(scored)}): "
          f"word overlap F1 {100 * mean([word_f1(base[i]['corrected'], base[i]['new']) for i in scored]):.0f}%, matches yours (F1 >= {MATCH_F1}) "
          f"{100 * mean([word_f1(base[i]['corrected'], base[i]['new']) >= MATCH_F1 for i in scored]):.0f}% (all rows: "
          f"{100 * mean([word_f1(base[i]['corrected'], base[i]['new'] or '') >= MATCH_F1 for i in all_scored]):.0f}%)")


def run_verify(cap, targets, pairs, by_setting, views, out_dir):
    """Option 3: the model looks at the region and answers Yes/No to 'does this caption say what it is'. Scores (1) the pipeline's own first caption of every reviewed row,
    judged against your good/bad labels; (2) your corrected captions, and another row's corrected caption as a wrong answer, to see whether it can tell them apart at all;
    (3) the new captions of every setting, judged against your corrections. Writes verify_pilot.jsonl."""
    t0 = time.time()
    n = len(targets)
    first = cap.verify_pairs([(pairs[i][0], pairs[i][1], targets[i]["text"]) for i in range(n)], views)
    corr = [i for i in range(n) if targets[i].get("corrected")]
    gold = dict(zip(corr, cap.verify_pairs([(pairs[i][0], pairs[i][1], targets[i]["corrected"]) for i in corr], views)))
    rng = random.Random(5)
    other = {}
    for i in corr:
        for _ in range(30):
            j = rng.choice(corr)
            if j != i and word_f1(targets[i]["corrected"], targets[j]["corrected"]) < 0.3:
                other[i] = j
                break
    mism = dict(zip(sorted(other), cap.verify_pairs([(pairs[i][0], pairs[i][1], targets[other[i]]["corrected"]) for i in sorted(other)], views)))
    new = {}
    for label, rows in by_setting.items():
        new[label] = cap.verify_pairs([(pairs[i][0], pairs[i][1], rows[i]["new"] if (rows[i]["new"] and not rows[i]["reasons"]) else None) for i in range(n)], views)
    count = n + len(gold) + len(mism) + sum(1 for v in new.values() for x in v if x is not None)
    elapsed = time.time() - t0
    out_path = os.path.join(out_dir, "verify_pilot.jsonl")
    with open(out_path, "w") as f:
        for i, t in enumerate(targets):
            f.write(json.dumps({"id": t["id"], "category": t["category"], "label": t.get("label"), "corrected": t.get("corrected"), "text": t["text"], "p_first": first[i],
                                "p_gold": gold.get(i), "p_wrong": mism.get(i), "p_new": {k: v[i] for k, v in new.items()}}) + "\n")
    print(f"\n==================== the model as a checker (views={views}): {count} captions scored in {elapsed:.0f} s ({count / max(elapsed, 1e-6):.1f}/s) ====================")
    pg, pm = [v for v in gold.values() if v is not None], [v for v in mism.values() if v is not None]
    print(f"  can it tell a right caption from a wrong one at all? your corrected captions P(yes) mean {sum(pg) / max(len(pg), 1):.2f}; another picture's corrected caption "
          f"{sum(pm) / max(len(pm), 1):.2f}; AUC {auc(pg, pm):.2f} (1.0 = always)")
    lab = [i for i in range(n) if targets[i].get("label") in ("good", "bad") and first[i] is not None]
    print("  THE PIPELINE'S OWN FIRST CAPTIONS against your good/bad labels (what the checker could do for the existing pack):")
    print_thresholds(f"all {len(lab)} labeled rows", [(first[i], targets[i]["label"] == "good") for i in lab])
    for cat, what in (("kept", "kept in the pack now"), ("judge", "rejected by the judge"), ("rule", "rejected by the rules")):
        print_thresholds(f"{cat} ({what})", [(first[i], targets[i]["label"] == "good") for i in lab if targets[i]["category"] == cat])
    print("  THE NEW CAPTIONS against your corrections ('matches' = word overlap F1 >= %.1f, a strict proxy) for each setting:" % MATCH_F1)
    for label, ps in new.items():
        items = [(ps[i], word_f1(targets[i]["corrected"], by_setting[label][i]["new"]) >= MATCH_F1) for i in corr
                 if ps[i] is not None and not targets[i].get("is_example")]
        print_thresholds(f"{label}", items, thresholds=(0.3, 0.5, 0.7, 0.9))
    print(f"wrote {out_path}", flush=True)


def write_review(rows, label, review_src, make_review, strata="all", limit=0):
    """A review set to label: the reviewed rows' ids and pictures with the NEW captions as the text. Captions that fail the rules are left out. Never
    overwrites an existing set (see unique_dir). Returns the folder it wrote."""
    src_rows = {json.loads(line)["id"]: json.loads(line) for line in open(os.path.join(review_src, "review.jsonl")) if line.strip()}
    chosen = [r for r in rows if r["new"] and not r["reasons"] and (strata == "all" or r["category"] in ("rule", "judge"))]
    random.Random(11).shuffle(chosen)                         # shuffled, so stopping early still covers every stratum
    if limit:
        chosen = chosen[:limit]
    review_dir = unique_dir(make_review)
    os.makedirs(review_dir, exist_ok=True)
    with open(os.path.join(review_dir, "review.jsonl"), "w") as f:
        for r in chosen:
            row = dict(src_rows.get(r["id"], {k: r[k] for k in ("id", "shard", "record", "slot", "category", "weight") if k in r}))
            row.update(text=r["new"], label=None, recaption_of=r["text"], setting=label)
            row.pop("corrected", None)
            f.write(json.dumps(row) + "\n")
    link = os.path.join(review_dir, "images")
    if not os.path.exists(link):
        os.symlink(os.path.abspath(os.path.join(review_src, "images")), link)
    print(f"wrote {review_dir}/review.jsonl: {len(chosen)} rows (setting '{label}', {'all strata' if strata == 'all' else 'the rule- and judge-rejected rows'}; "
          f"captions that fail the rules are left out), same ids and pictures, the NEW captions as the text. To label them: python data/judge_review.py html --out {review_dir}")
    return review_dir


def cmd_pilot(args):
    from data.judge_review import records_of
    if (args.backend == "dam") != (args.sweep == "dam") and args.sweep:
        sys.exit("--sweep dam goes with --backend dam (the other sweeps change settings only the Qwen captioner has)")
    if args.backend == "dam" and args.verify:
        sys.exit("--verify is the Qwen model's checker; it is not available with --backend dam")
    labels = args.labels or os.path.join(args.review_dir, "review_labels.jsonl")
    rows = [json.loads(line) for line in open(labels) if line.strip()]
    if args.rows == "rejected":
        rows = [r for r in rows if r["category"] in ("rule", "judge")]
    if args.limit:
        rows = rows[:args.limit]
    examples, example_ids = load_examples(argparse.Namespace(examples=args.examples, examples_file=args.examples_file, examples_from=args.examples_from or labels,
                                                              n_examples=args.n_examples))
    print(f"pilot on {len(rows)} rows from {labels}\n" + (f"examples shown to the model (their rows are left out of the scoring): {examples}" if examples else "no example captions are shown to the model"), flush=True)
    # every run writes into its own folder: earlier pilots and any review set you are labeling are never overwritten
    out_dir = args.out_dir or os.path.join(args.review_dir, f"pilot_{args.sweep or 'run'}_{time.strftime('%m%d_%H%M')}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "recaption_examples.txt"), "w") as f:
        f.write("\n".join(examples) + ("\n" if examples else ""))
    wanted = {}
    for r in rows:
        wanted.setdefault((r["shard"], r.get("split", args.split)), {}).setdefault(r["record"], []).append(r)
    pairs, targets = [], []
    for (shard, split), by_rec in wanted.items():
        for n, rec in enumerate(records_of(shard, split)):
            if n > max(by_rec):
                break
            for r in by_rec.get(n, []):
                if rec["type"] != "image":
                    continue
                pairs.append((decode_image(rec["image"]), decode_mask(rec["masks"][r["slot"]])))
                targets.append(r)
    missing = len(rows) - len(targets)
    if missing:
        print(f"WARNING: {missing} rows could not be found in their shards (or are videos) and are left out", flush=True)
    cap = make_captioner(args, examples)
    settings = SWEEPS[args.sweep] if args.sweep else [("run", {})]
    table, by_setting = [], {}
    for label, overrides in settings:
        saved = {k: getattr(cap, k) for k in overrides}
        for k, v in overrides.items():
            setattr(cap, k, v)                                   # the model stays loaded; only how the pictures are made or what is asked changes
        how = cap.describe() if hasattr(cap, "describe") else f"views={cap.views} shape={cap.shape} typed={cap.typed} style={cap.style} fill={cap.fill} dim={cap.dim} side={cap.side}"
        print(f"\n########## setting '{label}': {how}", flush=True)
        padded_before = cap.padded_batches
        t0 = time.time()
        results = cap.caption_pairs(pairs)
        elapsed = time.time() - t0
        out_rows = [dict(r, new=text, reasons=why, raw=raw, is_example=r["id"] in example_ids) for r, (text, why, raw) in zip(targets, results)]
        if cap.typed:
            for r, t in zip(out_rows, cap.last_types):
                r["type"] = t
        out_path = os.path.join(out_dir, f"recaption_{label}.jsonl")
        with open(out_path, "w") as f:
            for r in out_rows:
                f.write(json.dumps(r) + "\n")
        speed = len(pairs) / max(elapsed, 1e-6)
        pilot_report(out_rows, speed=speed)
        if cap.typed:
            print("  the model called the region:", dict(collections.Counter(cap.last_types)))
        table.append((label, overall(out_rows), speed, cap.padded_batches - padded_before))
        by_setting[label] = out_rows
        print(f"wrote {out_path}", flush=True)
        for k, v in saved.items():
            setattr(cap, k, v)
    if len(table) > 1:
        print("\n==================== settings compared (rows whose corrections were used as examples are left out) ====================")
        print(f"  {'setting':10} {'pass rules':>10} {'overlap F1':>11} {'matches':>8} {'identical':>10} {'region right':>13} {'top repeat':>11}  {'captions/s':>10} {'padded':>7}   most repeated caption")
        for label, o, speed, pad in table:
            print(f"  {label:10} {100 * o['usable']:9.0f}% {100 * o['f1']:10.0f}% {100 * o['match']:7.0f}% {100 * o['exact']:9.0f}% {100 * o['region']:12.0f}% "
                  f"{100 * o['repeat']:10.0f}%  {speed:10.1f} {pad:7d}   {(o['top'] or '')[:40]!r}")
        print("  overlap F1 / matches (F1 >= 0.5) / identical: with YOUR corrected caption.  region right: among the rows where your correction names a region or surface "
              "(sky, floor, wall, water...), the share whose new caption names the same one.  top repeat: share of all rows given the single most common caption.")
        consensus_block(by_setting)
    if args.verify:
        run_verify(cap, targets, pairs, by_setting, args.verify_views, out_dir)
    print(f"\nall outputs of this run are in {out_dir}", flush=True)
    if args.make_review:
        label = args.review_setting if args.review_setting in by_setting else next(iter(by_setting))
        write_review(by_setting[label], label, args.review_dir, args.make_review, strata=args.review_strata, limit=args.review_limit)


def cmd_verify_report(args):
    """After you have labeled a review set made by `pilot --make-review`: how well does the checker's P(yes) predict your good/bad labels of the NEW captions?"""
    ver = {r["id"]: r for r in map(json.loads, open(args.verify))}
    labs = [json.loads(line) for line in open(args.labels) if line.strip()]
    items, by_cat = [], collections.defaultdict(list)
    for r in labs:
        v = ver.get(r["id"])
        p = (v or {}).get("p_new", {}).get(args.setting)
        if r.get("label") in ("good", "bad") and p is not None:
            items.append((p, r["label"] == "good"))
            by_cat[r.get("category")].append((p, r["label"] == "good"))
    print(f"{len(items)} labeled new captions of setting '{args.setting}' joined with the checker's scores ({len(labs) - len(items)} rows without a label or a score are left out)")
    print_thresholds("all labeled rows", items, thresholds=(0.3, 0.5, 0.7, 0.9))
    for cat, its in sorted(by_cat.items(), key=lambda kv: str(kv[0])):
        print_thresholds(f"  {cat}", its, thresholds=(0.5, 0.7, 0.9))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--model-dir", default=None, help="default: scratch/models/qwen2-vl-7b (VLM_LOCAL_DIR)")
        q.add_argument("--views", choices=("auto", "whole", "zoom", "both", "cut", "cutwhole"), default="cutwhole",
                       help="pictures given to the model: cutwhole = the region alone (the rest a flat colour) plus the whole image with the region outlined, for context only; "
                            "cut = the region alone; whole / zoom / both / auto = the whole image (and a close-up) with the region outlined and the rest darkened")
        q.add_argument("--style", choices=("dim", "blur"), default="dim", help="in the outlined pictures: darken the outside, or blur and darken it")
        q.add_argument("--fill", choices=("magenta", "black", "gray"), default="magenta", help="colour that replaces everything outside the region in the cut-out picture")
        q.add_argument("--shape", choices=("normal", "short"), default="normal", help="caption length asked for: normal = 2 to 6 words, short = 2 to 4 words with no details")
        q.add_argument("--typed", action="store_true", help="two steps (views cut only): first ask whether the region is an object or scenery, then ask for that sort of caption")
        q.add_argument("--side", type=int, default=336, help="long side of each picture in pixels (memory grows with its square)")
        q.add_argument("--color", choices=("red", "yellow"), default="red", help="outline colour of the marked object")
        q.add_argument("--dim", type=float, default=0.35, help="brightness kept outside the marked object, 0 = black, 1 = untouched (a lower value may make the model "
                       "talk about a dark background)")
        q.add_argument("--batch-size", type=int, default=8, help="masks per generate call (a batch that runs out of memory is split)")
        q.add_argument("--device", default=None)
        q.add_argument("--examples", default=None, help="captions to show the model as the wanted style, separated by ';'")
        q.add_argument("--examples-from", default=None, help="a labels file (review_labels.jsonl): picks short corrected captions of yours as the examples")
        q.add_argument("--examples-file", default=None, help="a text file, one example caption per line (the pilot writes recaption_examples.txt; shard runs should read it, "
                       "so that every shard shows the model the same examples)")
        q.add_argument("--n-examples", type=int, default=0, help="how many corrected captions to show the model as style examples (default 0: the first pilot showed it copying them)")

    s = sub.add_parser("shard", help="recaption the rejected masks of one judged shard")
    common(s)
    s.add_argument("--seg-dir", default=DEFAULT_SEG_DIR)
    s.add_argument("--shard", type=int, default=None, help="default: SLURM_ARRAY_TASK_ID")
    s.add_argument("--src-dir", default=None, help="default <seg>/verified/sa1b/shard_NN")
    s.add_argument("--dst-dir", default=None, help="default <seg>/recaptioned/sa1b/shard_NN")
    s.add_argument("--splits", default="val,train")
    s.add_argument("--reasons", choices=REASON_FILTERS, default="all", help="which rejected captions to redo: those the rules rejected, those the judge rejected, or all")
    s.add_argument("--window-records", type=int, default=DEFAULT_WINDOW_RECORDS)
    s.add_argument("--checkpoint-every", type=int, default=50)
    s.add_argument("--stop-after", type=int, default=None)
    s.set_defaults(fn=cmd_shard)

    q = sub.add_parser("pilot", help="recaption the reviewed rows and compare with your labels and corrections")
    common(q)
    q.add_argument("--backend", choices=("qwen", "dam"), default="qwen", help="the captioner: qwen = Qwen2-VL on a redrawn picture of the region; dam = DAM-3B, given the image and the mask")
    q.add_argument("--review-dir", default="review")
    q.add_argument("--labels", default=None, help="default <review-dir>/review_labels.jsonl")
    q.add_argument("--out-dir", default=None, help="where recaption_pilot.jsonl goes (default: the review dir)")
    q.add_argument("--rows", choices=("all", "rejected"), default="all", help="rejected = only the rule and judge strata")
    q.add_argument("--split", default="train")
    q.add_argument("--limit", type=int, default=0)
    q.add_argument("--sweep", nargs="?", const="v3", choices=sorted(SWEEPS), default=None,
                   help="run the same rows under several settings in this one job and compare them (v3: cut, cut with a black fill, cut with a gray fill, short captions, "
                        "object-or-scenery in two steps; v2: the first round). The model is loaded once, so this costs minutes, not another job")
    q.add_argument("--verify", action="store_true", help="also run the checker: the model looks at the region and answers Yes/No to 'does this caption say what it is'; scores the "
                   "pipeline's first captions (against your labels), your corrections, and every setting's new captions, and writes verify_pilot.jsonl")
    q.add_argument("--verify-views", choices=("cut", "cutwhole"), default="cut", help="pictures the checker looks at")
    q.add_argument("--make-review", default=None, help="also write a review set (same ids and pictures) whose text is the NEW captions, to label with the same page; "
                   "never overwrites an existing folder")
    q.add_argument("--review-setting", default="cut", help="which setting's captions go into --make-review (default cut)")
    q.add_argument("--review-strata", choices=("rejected", "all"), default="rejected", help="rejected = only the rows the rules or the judge rejected, the masks a recaption would fill")
    q.add_argument("--review-limit", type=int, default=0, help="at most this many rows in the review set (0 = all)")
    q.set_defaults(fn=cmd_pilot)

    v = sub.add_parser("verify-report", help="after labeling a --make-review set: how well the checker's P(yes) predicts your good/bad labels of the new captions")
    v.add_argument("--labels", required=True, help="the file the labeling page's Download button saved for the review set")
    v.add_argument("--verify", required=True, help="verify_pilot.jsonl from the pilot run that made that review set")
    v.add_argument("--setting", default="cut")
    v.set_defaults(fn=cmd_verify_report)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
