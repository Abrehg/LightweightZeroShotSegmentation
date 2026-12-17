"""Deterministic first pass over generated captions: cheap, instant, no model.

Catches the failures seen in earlier captioning tests plus a few mechanical ones, before any model judge is consulted
(a caption that fails here never costs a model call).

  background   the caption describes the black padding around the cutout ("on a black background", "against a dark
               backdrop", "a black surface"), or another backdrop word, instead of the object
  cutout       it describes the cutout itself: silhouette, "cut out", "masked", "isolated on"
  generic      it says nothing: "object", "thing", "it", "image" (also what the captioner writes for an empty mask)
  empty        no letters
  too_short    only single-letter words ("a b")
  too_long     over MAX_WORDS, usually a runaway generation cut off at the 75-token limit
  repetition   a content word repeated four or more times, or a repeated two-word phrase of content words, or mostly repeated content
               words (function words such as "a", "of", "the" are ignored: "a model of a ship ... of a real ship" is ordinary English)
  non_ascii    a large share of non-ASCII letters (the word-salad signature of a broken generation)
  control_chars  stray control characters or markup

A caption passes only if no rule fires. Each rule is a named, separate test so the per-reason counts in the judge's
report show which one is doing the work and can be tuned. Heuristics, not ground truth: the model judge and the
human-labelled sample in data/judge_review.py are what set the final bar.
"""
import re

RULE_VERSION = 3          # 2: repetition looks at content words only (function words repeat naturally in a 15-word caption)
                          # 3: a leading article does not count for "generic" and "too_short" ("the object" says as little as "object")
MAX_WORDS = 25
FUNCTION_WORDS = frozenset("a an the of in on at to with and or but is are was were be been it its it's by for from that this these those which who "
                           "as has have had into onto over under near there their his her him them than then also very".split())

# Deliberately narrow. "wall", "floor", "screen", "surface", "mask" and colour words are real objects and real
# attributes in SA-1B ("a white wall", "a black screen", "a face mask", "a man in a black suit"), so they are NOT
# rejected on their own. Only phrasing that describes the padding around the cutout is.
BACKGROUND = [
    re.compile(r"\b(background|backgrounds|backdrop)\b", re.IGNORECASE),                       # any mention
    re.compile(r"\b(on|against|in front of|over|atop)\s+(a|an|the)?\s*(black|dark|blank|empty|plain)\s+"
               r"(\w+\s+)?(surface|screen|canvas|field|space|void|area|ground)\b", re.IGNORECASE),   # "on a black surface"
    re.compile(r"\bin\s+the\s+dark\b|\b(in|into)\s+(the\s+)?(darkness|void)\b|\bblackness\b|\bpitch[\s-]black\b", re.IGNORECASE),
    re.compile(r"\b(on|against|in front of)\s+(a|an|the)\s+(black|dark)\s*[.,!?]?\s*$", re.IGNORECASE),   # sentence ends "...on a black"
]
CUTOUT = [
    re.compile(r"\bsilhouette", re.IGNORECASE),
    re.compile(r"\bcut[\s-]?out\b|\bcutout\b", re.IGNORECASE),
    re.compile(r"\b(segmentation|binary|object)\s+mask\b|\bmasked\s+(out|image|area|region)\b", re.IGNORECASE),
    re.compile(r"\bisolated\s+(on|against|from)\b", re.IGNORECASE),
]
GENERIC = {
    "object", "objects", "thing", "things", "item", "items", "it", "this", "that", "image", "picture", "photo",
    "something", "stuff", "unknown", "none", "n/a", "na", "null", "nothing", "invalid_persona_index",
}
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]|<[^>]{1,20}>|\[[^\]]{0,20}\]\s*$")
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")


def rule_reasons(text):
    """Names of every rule that rejects this caption; an empty list means it passes the rules."""
    reasons = []
    if not isinstance(text, str):
        return ["empty"]
    t = text.strip()
    words = _WORD.findall(t)
    if not words:
        return ["empty"]
    low = [w.lower() for w in words]

    if _CONTROL.search(t):
        reasons.append("control_chars")
    if len(t) > 0:
        letters = [c for c in t if c.isalpha()]
        if letters and sum(1 for c in letters if ord(c) > 127) / len(letters) > 0.10:
            reasons.append("non_ascii")
    bare = low[1:] if len(low) > 1 and low[0] in ("a", "an", "the") else low        # the caption without its leading article
    if t.lower().strip(" .,!?") in GENERIC or (len(bare) == 1 and bare[0] in GENERIC):
        reasons.append("generic")
    elif not any(len(w) >= 2 for w in bare):
        reasons.append("too_short")        # only single letters, e.g. "a b"; "tv" and "an ox" are fine
    if len(low) > MAX_WORDS:
        reasons.append("too_long")
    if any(p.search(t) for p in BACKGROUND):
        reasons.append("background")
    if any(p.search(t) for p in CUTOUT):
        reasons.append("cutout")

    content = [w for w in low if w not in FUNCTION_WORDS]
    if len(content) >= 2:
        counts = {}
        for w in content:
            if len(w) > 2:
                counts[w] = counts.get(w, 0) + 1
        bigrams = {}
        for a, b in zip(low, low[1:]):
            if a not in FUNCTION_WORDS and b not in FUNCTION_WORDS:
                bigrams[(a, b)] = bigrams.get((a, b), 0) + 1
        mostly_repeated = len(content) >= 5 and len(set(content)) / len(content) < 0.6
        if (counts and max(counts.values()) >= 4) or (bigrams and max(bigrams.values()) >= 2) or mostly_repeated:
            reasons.append("repetition")
    return reasons
