"""A quick look at the captions a captioning run produced, before the judge sees them: how many pass the rules, how varied they are, what they start with.

    python data/caption_stats.py --shards 0 7 14 21 28 --records 2000           # first 2000 records of each of those captioned shards
    python data/caption_stats.py --dirs captioned/sa1b/shard_03 --records 500

Reads <seg>/captioned/sa1b/shard_NN/train.json.gz (the raw-text captions, one per image at one mask per image). The rules are the same deterministic
ones the judge applies first (data/caption_rules.py), so the pass rate here is the share that would even reach the model. Diversity matters most for
training, so it prints the share of captions that are unique, the most repeated ones, and the commonest openings.
"""
import argparse
import collections
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.caption_rules import rule_reasons  # noqa: E402
from data.caption_segmentation import DEFAULT_SEG_DIR, is_raw, iter_json_array  # noqa: E402


def collect(path, n):
    texts, records, empty = [], 0, 0
    for rec in iter_json_array(path):
        records += 1
        slots = rec["captions"] if rec["type"] == "image" else [o["captions"] for o in rec["objects"]]
        got = False
        for entry in slots:
            if is_raw(entry):
                texts.extend(entry)
                got = True
        empty += 0 if got else 1
        if records >= n:
            break
    return texts, records, empty


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seg-dir", default=DEFAULT_SEG_DIR)
    p.add_argument("--shards", type=int, nargs="*", default=[], help="shard numbers under <seg>/captioned/sa1b")
    p.add_argument("--dirs", nargs="*", default=[], help="or explicit shard directories")
    p.add_argument("--records", type=int, default=2000, help="records to read from the start of each shard")
    p.add_argument("--out", default=None, help="also write the numbers as JSON")
    args = p.parse_args()
    dirs = [os.path.join(args.seg_dir, "captioned", "sa1b", f"shard_{k:02d}") for k in args.shards] + list(args.dirs)
    if not dirs:
        sys.exit("Give --shards or --dirs.")
    texts, records, empty = [], 0, 0
    for d in dirs:
        t, r, e = collect(os.path.join(d, "train.json.gz"), args.records)
        print(f"{d}: {r} records, {len(t)} captions, {e} records with none", flush=True)
        texts += t
        records += r
        empty += e
    n = len(texts)
    if not n:
        sys.exit("no captions found")
    reasons = collections.Counter()
    passed = 0
    for t in texts:
        rs = rule_reasons(t)
        passed += not rs
        reasons.update(rs)
    words = [len(t.split()) for t in texts]
    lowered = [t.lower().strip(" .") for t in texts]
    counts = collections.Counter(lowered)
    openings = collections.Counter(" ".join(t.split()[:2]) for t in lowered)
    nouns = collections.Counter(t.split()[-1] for t in lowered if t.split())
    res = {"records": records, "captions": n, "records_without_caption": empty, "pass_rules": round(passed / n, 4),
           "rule_reasons": {k: round(v / n, 4) for k, v in reasons.most_common()}, "mean_words": round(sum(words) / n, 2),
           "median_words": sorted(words)[n // 2], "unique_share": round(len(counts) / n, 4),
           "top_captions": counts.most_common(15), "top_openings": openings.most_common(10), "top_last_words": nouns.most_common(15)}
    print(f"\n{n} captions from {records} records ({empty} records had none)")
    print(f"pass the rules: {100 * passed / n:.1f}%   rejected by: " + ", ".join(f"{k} {100 * v / n:.1f}%" for k, v in reasons.most_common()))
    print(f"length: mean {res['mean_words']} words, median {res['median_words']}")
    print(f"unique captions: {100 * len(counts) / n:.1f}% of all (higher is more varied)")
    print("most repeated:", "; ".join(f"{c!r} x{k}" for c, k in counts.most_common(8)))
    print("commonest openings:", "; ".join(f"{c!r} {100 * k / n:.0f}%" for c, k in openings.most_common(6)))
    print("commonest last words:", ", ".join(f"{c} {100 * k / n:.1f}%" for c, k in nouns.most_common(10)))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
