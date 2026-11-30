"""Re-clean captions that are already written, without the model: apply the short caption style (first sentence only) to raw-text captions.

Why: job 4859125 wrote the old long style (about 47 words, several sentences) for the validation split and the first 150 training records of
shard 0 before the short style existed, and a later job resumed after them. The long text is only the approved cleaning of the model's output,
and the short style is a deterministic text step on top of it, so the old captions can be converted exactly, with no GPU and no re-captioning.

    python data/restyle_captions.py --dst-dir <seg>/captioned/sa1b/shard_00                  # val and train
    python data/restyle_captions.py --dst-dir <seg>/captioned/sa1b/shard_00 --splits val --dry-run

Only raw-text caption lists are touched (tokenized and null entries are left alone). Safe to run twice: a second run changes nothing. A split
that changes is rewritten atomically and the original is kept next to it as <split>.approved_style.json.gz (never overwritten).
"""
import argparse
import gzip
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.caption_segmentation import clean_caption_short, is_raw, iter_json_array  # noqa: E402


def restyle_record(rec):
    """Applies the short style to every raw-text caption list in rec. Returns how many caption lists changed."""
    changed = 0
    slots = [(rec["captions"], i) for i in range(len(rec["captions"]))] if rec["type"] == "image" else [(o, "captions") for o in rec["objects"]]
    for holder, key in slots:
        entry = holder[key]
        if is_raw(entry):
            new = [clean_caption_short(t) for t in entry]
            if new != entry:
                holder[key] = new
                changed += 1
    return changed


def restyle_split(path, dry_run=False):
    """Returns (records, lists changed). Rewrites path (keeping the original) only if something changed and not dry_run."""
    tmp = path + ".restyle.tmp"
    n = changed = 0
    out = None if dry_run else gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3)
    try:
        if out:
            out.write("[")
        for rec in iter_json_array(path):
            changed += restyle_record(rec)
            if out:
                out.write(("," if n else "") + json.dumps(rec))
            n += 1
        if out:
            out.write("]")
            out.close()
    except BaseException:
        if out:
            out.close()
            if os.path.exists(tmp):
                os.remove(tmp)
        raise
    if dry_run or changed == 0:
        if out and os.path.exists(tmp):
            os.remove(tmp)
        return n, changed
    backup = path[:-len(".json.gz")] + ".approved_style.json.gz"
    if os.path.exists(backup):
        os.remove(tmp)
        raise FileExistsError(f"{backup} already exists; refusing to overwrite it. Move it away if you really want to restyle again.")
    os.replace(path, backup)
    os.replace(tmp, path)
    return n, changed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dst-dir", required=True, help="a captioned shard directory holding val.json.gz and train.json.gz")
    p.add_argument("--splits", default="val,train")
    p.add_argument("--dry-run", action="store_true", help="count what would change, write nothing")
    args = p.parse_args()
    for split in [s for s in args.splits.split(",") if s]:
        path = os.path.join(args.dst_dir, f"{split}.json.gz")
        if not os.path.exists(path):
            sys.exit(f"{path} not found (is that split finished? a partial file is not restyled)")
        t = time.time()
        n, changed = restyle_split(path, args.dry_run)
        print(f"[{split}] {n} records, {changed} caption lists " + ("would change (dry run)" if args.dry_run else "changed" if changed else "already in the short style; nothing written")
              + f" ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
