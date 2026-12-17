"""Shorten a long region description into the short label a person would type (CHANGES.md 7zzzn).

DAM-3B (data/dam_captioner.py) names the region far better than the first captioner, but it writes sentences ("the sky is a clear, vibrant blue with no clouds visible"),
often cut off at its token limit, however it is asked. This is a second, TEXT-ONLY step: a local instruction model (Qwen2.5-7B-Instruct, already in scratch as the caption
judge) rewrites each one as "clear blue sky". It sees no picture, so it cannot repair a wrong name, and it must not add anything: a label with a word that is not in the
description, or one that drops the thing the description is about, is refused and the row gets a safe fallback. A label that only dropped that thing is joined back
to it when the description shows how ("boy in a blue jacket", CHANGES.md 7zzzs); otherwise the fallback is the thing alone, or else the description.
Every caption written, fallbacks included, then starts with "the" ("the clear blue sky"), as a request for that one thing would (CHANGES.md 7zzzr).

    python data/shorten_captions.py --input review/pilot_dam_<time>/recaption_dam-name.jsonl --make-review review_dam_short
"""
import argparse
import collections
import json
import os
import re
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.blip_local import MARKER, _dtype_kwarg, default_model_dir, local_model_ready  # noqa: E402
from data.caption_rules import FUNCTION_WORDS  # noqa: E402
from data.context_captioner import judge_text  # noqa: E402

DEFAULT_DIR = os.environ.get("SHORTEN_LOCAL_DIR") or default_model_dir("judge-qwen2.5-7b")
MAX_WORDS = 6
SYSTEM = ("You turn a description of one region of a photo into the short label a person would type to pick out that region. "
          "Name the thing the description is about, not the things on it or around it. Use one to four words: the thing, with at most two words before it that say which one "
          "(its colour or material). Use only words from the description. The description may be cut off in the middle. Answer with the label only.")
# Made up for this prompt: none of them comes from the reviewed rows the result is measured on.
EXAMPLES = (
    ("the visible part of the vehicle is a bright red, glossy surface with a", "red vehicle"),
    ("a woman in a yellow raincoat, holding an umbrella over her head", "woman in yellow raincoat"),
    ("the table is made of light brown wood with a smooth finish and", "brown wooden table"),
    ("the object is a silver bicycle leaning against a wall", "silver bicycle"),
    ("the surface is a grey, rough, uneven area of stone with patches of moss", "grey stone"),
    ("the dog has a short brown coat and is lying on a rug", "brown dog"),
    ("a green road sign with the words \"main street\" in white letters", "green road sign"),
    ("the lake is calm and dark, reflecting the trees along the", "dark lake"),
    ("the wall features a row of small windows and a", "wall with small windows"),
    ("two people sitting on a wooden bench in a park", "two people"),
)
SELFCHECK = (                                                                          # (description, the thing the label must name)
    ("the grass is a lush, vibrant green with a mix of short and long blades", "grass"),
    ("the visible part of the bridge is made of grey concrete with a", "bridge"),
    ("a man in a black suit, standing next to a parked car", "man"),
    ("the object is a yellow taxi with a sign on its roof", "taxi"),
    ("the ceiling features a series of round lamps and", "ceiling"),
)
GENERIC_WORDS = frozenset("object surface area region part portion section image picture view thing item structure visible".split())
ARTICLES = ("a ", "an ", "the ")
DETERMINERS = frozenset("this that these those my your his her its our their some any each every".split())     # "the" cannot go in front of these
SUBJECT = re.compile(r"^(?:the )?(?:visible (?:part|portion) of (?:the |a |an ))?(?:the )?([a-z]+(?: [a-z]+){0,2}?) (?:is|are|features|has|have|consists|appears)\b")
# keep_detail: how a thing named in a description belongs to its subject
WORD_OR_STOP = re.compile(r"[a-z]+(?:[-'][a-z]+)*|[.;:]")
KEPT_VERBS = frozenset("wearing holding carrying riding".split())
GARMENTS = frozenset("shirt t-shirt sweatshirt sweater hoodie jacket coat blouse dress gown robe suit uniform vest pants jeans shorts skirt outfit top polo jersey swimsuit clothing".split())
HAVING = frozenset("with featuring features has have".split())                  # written "with"
BREAKS = frozenset(". ; : on in at by from to into under over above below behind near next beside against around between is are was that which while who "
                   "than like as without for not no".split())
COLOURS = frozenset("red orange yellow green blue purple pink brown black white gray grey beige tan silver gold navy teal maroon turquoise".split())


def words(text):
    return re.findall(r"[a-z]+", (text or "").lower().replace("'s", ""))


def content(text):
    return [w for w in words(text) if w not in FUNCTION_WORDS]


def _stem(w):
    for suffix in ("dish", "ish", "ing", "es", "ed", "en", "s", "y"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[:-len(suffix)]
    return w


def same_word(a, b):
    """Is one a form of the other (brick/bricks, wood/wooden, cloud/cloudy, tile/tiled, metal/metallic)? Deliberately loose: it only has to catch words that were made up."""
    if a == b or _stem(a) == _stem(b):
        return True
    common = len(os.path.commonprefix([a, b]))
    return common >= 4 and common >= min(len(a), len(b)) - 1


def subject_of(description):
    """The thing a description of the form "the X is/features/has ..." is about (its last word), or None when the form does not say, or X is only "object", "surface"..."""
    m = SUBJECT.match((description or "").strip().lower())
    if not m:
        return None
    named = m.group(1).split()
    if any(w in FUNCTION_WORDS for w in named) or named[-1] in GENERIC_WORDS:
        return None
    return named[-1]


def tidy_label(raw):
    """First line of the model's answer: no quotes, no "label:", no final stop, no leading article, lower case."""
    t = (raw or "").strip()
    t = t.splitlines()[0].strip().lower() if t else ""
    t = re.sub(r"^(label|answer)\s*:\s*", "", t).strip(" \"'`.,;:")
    for article in ARTICLES:
        if t.startswith(article):
            t = t[len(article):]
    return re.sub(r"\s+", " ", t)


def label_problems(label, description):
    """Why this label cannot replace this description. Empty list = it can."""
    if not content(label):
        return ["empty"]
    problems = []
    if len(label.split()) > MAX_WORDS:
        problems.append("too_long")
    source = content(description)
    if any(not any(same_word(w, s) for s in source) for w in content(label)):
        problems.append("added_words")
    if all(w in GENERIC_WORDS for w in content(label)):
        problems.append("generic")
    subject = subject_of(description)
    if subject and not any(same_word(subject, w) for w in content(label)):
        problems.append("lost_subject")
    return problems


def with_the(caption):
    """"blue sky" -> "the blue sky": a leading "a" or "an" becomes "the", a caption starting with another determiner is left alone, an empty one stays empty."""
    t = (caption or "").strip()
    parts = t.split(None, 1)
    if not parts or parts[0].lower() in DETERMINERS:
        return t
    if parts[0].lower() in ("a", "an", "the"):
        t = parts[1] if len(parts) > 1 else ""
    return "the " + t if t else ""


def keep_detail(label, description):
    """For a label that left the subject out ("blue jacket" for "the boy is wearing a blue jacket"): the two joined the way the description relates them, or None
    when it does not clearly say how. "X is wearing a Y" -> "X in a Y" for clothing, else "X with a Y"; "X is holding Y" -> "X holding Y"; "X features/has Y",
    "... with Y" -> "X with Y"; "X is a Y" names X again, so only the words that describe Y move over ("the shirt is a navy polo" -> "navy shirt")."""
    text = (description or "").strip().lower()
    m = SUBJECT.match(text)
    if not m or not label:
        return None
    subject, verb = m.group(1).split(), m.group(0).split()[-1]
    named = label.split()
    extra = [w for w in named if w not in subject]
    if not extra:
        return None
    own_noun = named[-1] not in subject                        # False: "white car" for "car door", where what is left describes the subject itself
    target = named[-1] if own_noun else extra[-1]
    tokens = [verb] + WORD_OR_STOP.findall(text[m.end():])
    at = next((i for i in range(1, len(tokens)) if tokens[i] == target), None)
    if at is None:
        return None
    between = tokens[1:at]                                     # everything from the verb to the named thing
    # "sitting on a bench", "next to a house with ...", "not wearing", another sentence: the relation is not one we can write
    if any(w in BREAKS or (w.endswith("ing") and w not in KEPT_VERBS and w not in HAVING) for w in between):
        return None
    link = next((w for w in reversed(between) if w in KEPT_VERBS or w in HAVING), verb if verb in HAVING else None)
    if link:
        if link == "wearing":                                  # "boy in a blue jacket", "person with a blue backpack"
            join = ["in" if named[-1] in GARMENTS else "with"]
        else:
            join = [link if link in KEPT_VERBS else "with"]
        article = []                                           # "a"/"an" only where the description has one in front of the thing
        for w in reversed(tokens[1:next((i for i in range(1, at + 1) if tokens[i] == named[0]), 1)]):
            if w in ("a", "an"):
                article = ["an" if named[0][0] in "aeiou" else "a"]
            if article or w in KEPT_VERBS or w in HAVING or w == "of":
                break
        options = [s + join + a + named for s in (subject, subject[-1:]) for a in (article, [])]
    else:
        if verb not in ("is", "are", "appears") or "the" in between or "of" in between or any(w in ("a", "an") for w in between[1:]):
            return None
        detail = extra[:-1] if own_noun and extra[-1] not in COLOURS else extra
        if not detail:
            return None
        options = [detail + s for s in (subject, subject[-1:])]
    for option in options:
        joined = " ".join(option)
        if not label_problems(joined, description):
            return joined
    return None


def finish(raw, description):
    """(caption to use, problem or None) from the model's answer. An answer whose only fault is leaving the subject out is joined to it (keep_detail); any other
    refused answer, or one that cannot be joined, is replaced by the thing the description is about, or by the description itself.
    The label is checked without its article; the caption returned starts with "the"."""
    label = tidy_label(raw)
    problems = label_problems(label, description)
    if not problems:
        return with_the(label), None
    detailed = keep_detail(label, description) if problems == ["lost_subject"] else None
    return with_the(detailed or subject_of(description) or description), ",".join(problems)


class CaptionShortener:
    def __init__(self, device, local_dir=DEFAULT_DIR, batch_size=32, max_new_tokens=14):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        ready, reason = local_model_ready(local_dir)
        if not ready:
            raise FileNotFoundError(f"Local text model is not ready: {reason}. Run data/fetch_judge.sh first.")
        with open(os.path.join(local_dir, MARKER)) as f:
            tested = json.load(f).get("dtype")
        # the dtype the fetch's self-check PASSED with: float16 overflows with this model on a V100
        dtype = torch.float32 if device == "cpu" else getattr(torch, tested or "bfloat16")
        self.device, self.batch_size, self.max_new_tokens = device, batch_size, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
        self.tok.padding_side = "left"                                       # generation continues from the right edge of every row
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            local_dir, local_files_only=True, low_cpu_mem_usage=True, **{_dtype_kwarg(transformers.__version__): dtype}).to(device).eval()
        print(f"[shorten] {os.path.basename(os.path.normpath(local_dir))} loaded on {device} ({str(dtype).replace('torch.', '')})", flush=True)

    def _prompt(self, description):
        messages = [{"role": "system", "content": SYSTEM}]
        for long, short in EXAMPLES:
            messages += [{"role": "user", "content": long}, {"role": "assistant", "content": short}]
        messages.append({"role": "user", "content": description})
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, descriptions):
        import torch
        out = []
        for start in range(0, len(descriptions), self.batch_size):
            prompts = [self._prompt(d) for d in descriptions[start:start + self.batch_size]]
            enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with torch.inference_mode():
                ids = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False, num_beams=1, pad_token_id=self.tok.pad_token_id)
            out += self.tok.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return out

    def shorten(self, descriptions):
        """[(caption to use, problem or None, the model's raw answer)], in order. An empty description gives ("", "empty", "")."""
        todo = [i for i, d in enumerate(descriptions) if d and d.strip()]
        answers = self.generate([descriptions[i] for i in todo]) if todo else []
        out = [("", "empty", "")] * len(descriptions)
        for i, raw in zip(todo, answers):
            out[i] = finish(raw, descriptions[i]) + (raw,)
        return out

    def selfcheck(self):
        results = self.shorten([d for d, _ in SELFCHECK])
        lines, right = [], 0
        for (description, thing), (label, problem, raw) in zip(SELFCHECK, results):
            hit = problem is None and any(same_word(thing, w) for w in content(label))
            right += hit
            lines.append(f"  {'ok  ' if hit else 'MISS'} {description!r} -> {raw!r} -> {label!r} {problem or ''}")
        ok = right >= len(SELFCHECK) - 1
        return ok, "\n".join([f"self-check: {right}/{len(SELFCHECK)} labels name the right thing"] + lines)


def make_shortener(args):
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    return CaptionShortener(device, local_dir=args.model_dir or DEFAULT_DIR, batch_size=args.batch_size)


def report(rows, speed, side_by_side=30):
    from data.recaption_rejected import overall
    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0                 # noqa: E731
    print(f"\n{len(rows)} captions shortened, {speed:.1f} captions/s on this GPU (all 11,255,988 masks: {11255988 / max(speed, 1e-6) / 3600:.0f} GPU-hours)")
    problems = collections.Counter(r["short_problem"] for r in rows if r["short_problem"])
    refused = sum(problems.values())
    print(f"refused and replaced by a fallback: {refused} ({100 * refused / max(len(rows), 1):.0f}%) {dict(problems.most_common()) if problems else ''}")
    for r in [r for r in rows if r["short_problem"]][:10]:
        print(f"    {r['short_problem']:14} {r['long'][:70]!r} -> model said {r['short_raw'].strip()[:40]!r} -> kept {r['new'][:40]!r}")
    print(f"\n  {'captions':14} {'words':>6} {'pass rules':>10} {'overlap F1':>11} {'matches':>8} {'region right':>13}")
    for name, key in (("first", "text"), ("DAM", "long"), ("DAM shortened", "new")):
        as_new = rows if key == "new" else [dict(r, new=r[key], reasons=judge_text(r[key])) for r in rows]
        o = overall(as_new)
        print(f"  {name:14} {mean([len((r['new'] or '').split()) for r in as_new]):6.1f} {100 * o['usable']:9.0f}% {100 * o['f1']:10.0f}% {100 * o['match']:7.0f}% {100 * o['region']:12.0f}%")
    print("  words are compared with YOUR corrections (word overlap): a right label in other words does not count. Your own good/bad labels are the real measure.")
    print(f"\nside by side (DAM | SHORTENED | yours) for {min(side_by_side, len(rows))} rows:")
    for r in sorted(rows, key=lambda r: r["id"])[:side_by_side]:
        print(f"  {r['long'][:64]!r:68} | {r['new'][:40]!r:42} | {(r.get('corrected') or '-')[:32]!r}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="a pilot output (review/pilot_dam_<time>/recaption_dam-name.jsonl)")
    p.add_argument("--out", default=None, help="default: recaption_dam-short.jsonl next to --input")
    p.add_argument("--model-dir", default=None, help=f"default {DEFAULT_DIR}")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default=None)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--review-dir", default="review", help="the reviewed set the input rows came from (its pictures are used)")
    p.add_argument("--make-review", default=None, help="write a review set with the short captions here, and its labelling page")
    args = p.parse_args(argv)

    from data.recaption_rejected import write_review
    rows = [json.loads(line) for line in open(args.input) if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        sys.exit(f"no rows in {args.input}")
    shortener = make_shortener(args)
    ok, text = shortener.selfcheck()
    print(text, flush=True)
    if not ok:
        sys.exit("SELF-CHECK FAILED: the text model does not shorten as asked; nothing was written.")
    described = [r.get("new") or r.get("raw") or "" for r in rows]
    t0 = time.time()
    results = shortener.shorten(described)
    speed = len(rows) / max(time.time() - t0, 1e-6)
    out_rows = [dict(r, long=long, new=label, reasons=judge_text(label), short_raw=raw, short_problem=problem) for r, long, (label, problem, raw) in zip(rows, described, results)]
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.input)), "recaption_dam-short.jsonl")
    if os.path.exists(out):                                              # an earlier run's output is never overwritten
        stem, ext = os.path.splitext(out)
        out = f"{stem}_{time.strftime('%m%d_%H%M%S')}{ext}"
    with open(out, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    report(out_rows, speed)
    print(f"\nwrote {out}", flush=True)
    if args.make_review:
        from data.judge_review import cmd_html
        folder = write_review(out_rows, "dam-short", args.review_dir, args.make_review)
        cmd_html(argparse.Namespace(out=folder, size=360, ctx_size=720, split="train"))


if __name__ == "__main__":
    main()
