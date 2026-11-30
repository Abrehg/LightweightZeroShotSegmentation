"""Measure the caption judge against human labels before trusting it on millions of captions.

The judge models are zero-shot for this task, so its thresholds are a guess until a person has looked at a sample.

  1. sample   pick captions from verified shards (a third kept, a third rejected by the rules, a third rejected by the judge),
              write review.jsonl with a blank "label" per row, plus one PNG per row showing exactly what the captioning model saw
              (the object cut out on black)
  2. (you)    open each PNG next to its text and set "label" to "good" or "bad" in review.jsonl.
              Good = a usable description of the object in the image. Bad = describes the black padding, is nonsense, or names the wrong thing.
  3. score    compare the labels with the judge's probabilities, show how many good captions each threshold pair keeps and how many bad
              ones slip through, and suggest thresholds for a target precision

    python data/judge_review.py sample --src verified/sa1b/shard_00 verified/sa1b/shard_01 --n 300 --out review
    python data/judge_review.py html --out review          # review/index.html: one page to label them in a browser (G = good, B = bad)
    python data/judge_review.py score --labels review/review.jsonl --target-precision 0.95
    python data/judge_review.py corrections --labels review/labels.jsonl      # what you fixed by hand, as a summary and as pairs (corrections.jsonl)

A shard the judge is still working on is fine as a source: its finished records are read from <split>.partial.jsonl.gz.
The page hides the judge's verdict while you label, so the labels are not biased by it. Download the result from the page and
pass that file to `score --labels`.
"""
import argparse
import base64
import gzip
import io
import json
import os
import random
import sys
import zlib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.caption_segmentation import decode_image, decode_mask, iter_json_array  # noqa: E402


def category(check):
    if check["ok"]:
        return "kept"
    return "judge" if any(r.startswith("judge_") for r in check["reasons"]) else "rule"


def cutout_for(rec, slot, obj=None):
    """The object-on-black picture the captioner was given, or None if it cannot be rebuilt."""
    from data.caption_segmentation import BlipCaptioner
    if rec["type"] == "image":
        return BlipCaptioner.object_on_black(decode_image(rec["image"]), decode_mask(rec["masks"][slot]))
    frame = rec["frames"][obj["rep_frame_idx"]]
    mask = next((m["mask"] for m in frame["masks"] if m["object_id"] == obj["object_id"]), None)
    return BlipCaptioner.object_on_black(decode_image(frame["image"]), decode_mask(mask)) if mask else None


def context_view(image, mask, dim=0.28):
    """The WHOLE original picture at its own size and shape, with everything outside the object dimmed and the object's edge outlined in yellow. This is
    what to look at to judge a caption; the cropped cut-out on black is what the captioning model was given (and is shown small beside it)."""
    import numpy as np
    from PIL import Image, ImageFilter
    img = np.asarray(image.convert("RGB")).astype(np.float32)
    m = np.asarray(mask.convert("L")) > 127
    out = np.where(m[..., None], img, img * dim)
    band = (np.asarray(mask.filter(ImageFilter.MaxFilter(3))) > 127) & ~(np.asarray(mask.filter(ImageFilter.MinFilter(3))) > 127)     # 1 px each side
    out[band] = (255, 214, 0)
    return Image.fromarray(out.clip(0, 255).astype("uint8"))


def context_for(rec, slot, obj=None):
    """context_view for one caption slot of a record (the representative frame for a video object), or None if it cannot be rebuilt."""
    if rec["type"] == "image":
        return context_view(decode_image(rec["image"]), decode_mask(rec["masks"][slot]))
    frame = rec["frames"][obj["rep_frame_idx"]]
    mask = next((m["mask"] for m in frame["masks"] if m["object_id"] == obj["object_id"]), None)
    return context_view(decode_image(frame["image"]), decode_mask(mask)) if mask else None


def fill_context(rows, out, default_split):
    """Writes images/<id>_ctx.jpg for every review row that lacks one, re-reading just those records from their shards. Rows keep their ids, so labels already
    made in a browser stay valid. Returns how many pictures were made."""
    missing = [r for r in rows if not os.path.exists(os.path.join(out, "images", r["id"] + "_ctx.jpg"))]
    by_shard = {}
    for r in missing:
        by_shard.setdefault((r["shard"], r.get("split", default_split)), {}).setdefault(r["record"], []).append(r)
    made = 0
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    for (shard, split), by_rec in by_shard.items():
        try:
            for n, rec in enumerate(records_of(shard, split)):
                if n > max(by_rec):
                    break
                for r in by_rec.get(n, []):
                    obj = rec["objects"][r["slot"]] if rec["type"] == "video" else None
                    ctx = context_for(rec, r["slot"], obj)
                    if ctx is not None:
                        ctx.save(os.path.join(out, "images", r["id"] + "_ctx.jpg"), quality=88)
                        made += 1
        except (OSError, ValueError) as e:
            print(f"  cannot read {shard} ({split}): {e}; those rows will show only the cropped view", flush=True)
    return made


def records_of(shard_dir, split):
    """The records of a judged shard: the finished <split>.json.gz, or, while the judge is still running, the records it has finished so far in
    <split>.partial.jsonl.gz (one gzip member per line; the last one may be cut off while it is being written, and is then ignored)."""
    path = os.path.join(shard_dir, f"{split}.json.gz")
    if os.path.exists(path):
        yield from iter_json_array(path)
        return
    partial = os.path.join(shard_dir, f"{split}.partial.jsonl.gz")
    if not os.path.exists(partial):
        raise FileNotFoundError(f"neither {path} nor {partial} exists: is that shard judged (or being judged)?")
    try:
        with gzip.open(partial, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except ValueError:
                        return
    except (EOFError, OSError, zlib.error):
        return


def candidates(shard_dir, split, max_records):
    for n, rec in enumerate(records_of(shard_dir, split)):
        if n >= max_records:
            return
        if rec["type"] == "image":
            audits = rec.get("caption_audit") or []
            for slot, audit in enumerate(audits):
                for c in (audit or {}).get("checks", []):
                    yield rec, slot, None, c, n
        else:
            for slot, obj in enumerate(rec["objects"]):
                for c in (obj.get("caption_audit") or {}).get("checks", []):
                    yield rec, slot, obj, c, n


def cmd_sample(args):
    rng = random.Random(args.seed)
    pools = {"kept": [], "rule": [], "judge": []}
    per_pool = max(1, args.n // 3)
    seen = {k: 0 for k in pools}
    for shard in args.src:
        for rec, slot, obj, c, n in candidates(shard, args.split, args.max_records):
            cat = category(c)
            seen[cat] += 1
            item = (shard, n, slot, c)
            # reservoir sampling per category, keeping only a reference (the record is re-read when exporting images)
            if len(pools[cat]) < per_pool:
                pools[cat].append(item)
            else:
                j = rng.randint(0, seen[cat] - 1)
                if j < per_pool:
                    pools[cat][j] = item
    print(f"scanned captions: {seen}", flush=True)
    wanted = {}
    for cat, items in pools.items():
        for shard, n, slot, c in items:
            wanted.setdefault(shard, {}).setdefault(n, []).append((slot, cat, c))
    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    rows = []
    for shard, by_rec in wanted.items():
        for n, rec in enumerate(records_of(shard, args.split)):
            if n > max(by_rec):
                break
            for slot, cat, c in by_rec.get(n, []):
                rid = f"{len(rows):05d}"
                obj = rec["objects"][slot] if rec["type"] == "video" else None
                img = cutout_for(rec, slot, obj)
                if img is not None and not args.no_images:
                    img.save(os.path.join(args.out, "images", rid + ".png"))
                    ctx = context_for(rec, slot, obj)
                    if ctx is not None:
                        ctx.save(os.path.join(args.out, "images", rid + "_ctx.jpg"), quality=88)
                # each row stands for `weight` captions of the scanned population (the categories are sampled equally, not in proportion)
                rows.append({"id": rid, "shard": shard, "split": args.split, "record": n, "slot": slot, "text": c["text"], "category": cat,
                             "reasons": c["reasons"], "p_coherent": c["p_coherent"], "p_background": c["p_background"],
                             "weight": round(seen[cat] / len(pools[cat]), 4), "label": None})
    rng.shuffle(rows)
    path = os.path.join(args.out, "review.jsonl")
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {path}; label each one 'good' or 'bad', then run the score command", flush=True)


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Caption review</title><style>
:root{--bg:#fff;--fg:#1c1c1e;--mut:#6b6b70;--line:#d9d9de;--good:#1a7f37;--bad:#c62828;--card:#f6f6f8}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--fg:#ececf0;--mut:#9a9aa2;--line:#34343a;--good:#4cc16b;--bad:#ff6b6b;--card:#202024}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.45 system-ui,sans-serif}
main{max-width:900px;margin:0 auto;padding:16px}
.top{display:flex;gap:12px;align-items:center;flex-wrap:wrap;color:var(--mut);font-size:14px}
.bar{flex:1;min-width:120px;height:8px;background:var(--card);border-radius:4px;overflow:hidden}
.bar>div{height:100%;background:var(--good);width:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin-top:12px;text-align:center}
.stage{position:relative;display:inline-block;max-width:100%;line-height:0}
#main{display:block;width:auto;height:auto;max-width:100%;max-height:64vh;min-height:240px;background:#000;border-radius:8px;object-fit:contain}
.inset{position:absolute;right:8px;bottom:8px;background:#000;border:1px solid var(--line);border-radius:6px;padding:3px;cursor:pointer;line-height:1.2;text-align:center}
.inset img{display:block;max-width:150px;max-height:110px;image-rendering:auto;margin:0 auto}
.inset span{display:block;font-size:11px;color:#bbb;padding-top:2px}
.legend{color:var(--mut);font-size:13px;margin-top:8px}
.cap{font-size:22px;margin:14px 0 4px;font-weight:600;overflow-wrap:anywhere}
#edit{box-sizing:border-box;width:100%;margin-top:12px;padding:10px 12px;font:600 21px/1.35 system-ui,sans-serif;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:10px;resize:vertical}
#edit.changed{border-color:var(--good);box-shadow:0 0 0 2px color-mix(in srgb,var(--good) 25%,transparent)}
.editnote{color:var(--mut);font-size:13px;margin-top:4px;min-height:1.2em}
.row{display:flex;gap:10px;justify-content:center;margin-top:12px;flex-wrap:wrap}
button{font:inherit;padding:10px 20px;border-radius:10px;border:1px solid var(--line);background:var(--bg);color:var(--fg);cursor:pointer;min-width:96px}
button.g{border-color:var(--good);color:var(--good)} button.b{border-color:var(--bad);color:var(--bad)}
button.on.g{background:var(--good);color:#fff} button.on.b{background:var(--bad);color:#fff}
.help{color:var(--mut);font-size:14px;margin-top:12px} kbd{border:1px solid var(--line);border-radius:4px;padding:0 5px;background:var(--card)}
</style></head><body><main>
<div class="top"><b>Caption review</b><span id="pos"></span><div class="bar"><div id="fill"></div></div><span id="done"></span></div>
<div class="card"><div class="stage"><img id="main" alt="the picture"><div class="inset" id="insetwrap" title="click or press T to swap"><img id="inset" alt=""><span id="insetlabel"></span></div></div>
<div class="legend" id="legend"></div><textarea id="edit" rows="2" spellcheck="true" aria-label="the caption; edit it to correct it"></textarea><div class="editnote" id="editnote"></div></div>
<div class="row"><button class="g" id="bg">Good (G)</button><button class="b" id="bb">Bad (B)</button>
<button id="bp">&larr; Back</button><button id="bn">Next &rarr;</button></div>
<div class="row"><button id="be">Edit caption (E)</button><button id="br">Reset text</button><button id="bu">Next unlabeled (U)</button><button id="bt">Swap pictures (T)</button><button id="bd">Download labels</button></div>
<p class="help"><b>Good</b> = a usable description of the object. <b>Bad</b> = it describes the black padding or a background, is nonsense, or names the wrong thing.
The large picture is the whole original image at its own shape; the object is bright with a yellow outline and the rest is dimmed. The small inset is what the captioning model
was actually given (the object cut out on black); <kbd>T</kbd> swaps them. Keys: <kbd>G</kbd> good, <kbd>B</kbd> bad, <kbd>&larr;</kbd> <kbd>&rarr;</kbd> move, <kbd>U</kbd> next unlabeled.
<b>To correct a caption</b> press <kbd>E</kbd> (or click the text), type the caption it should have been, press <kbd>Enter</kbd>, then label it: <b>Good/Bad is about the caption as it was generated</b>,
the correction is saved beside it (a caption you had to fix is normally Bad). <kbd>Esc</kbd> puts the original text back.
Labels are kept in this browser as you go; <b>Download labels</b> saves <code>__DOWNLOAD__</code> (put it in the review folder and run <code>judge_review.py score --labels</code> on it).
The judge's own verdict is hidden on purpose.</p>
</main><script>
const ROWS = __ROWS__;
const KEY = "caption-review-labels-v1-" + ROWS.length + "-" + (ROWS[0] ? ROWS[0].id : "");
let labels = {}; try { labels = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
let edits = {}; try { edits = JSON.parse(localStorage.getItem(KEY + "-edits") || "{}"); } catch (e) {}
let i = 0, swapped = false;
const $ = id => document.getElementById(id);
function save() { try { localStorage.setItem(KEY, JSON.stringify(labels)); localStorage.setItem(KEY + "-edits", JSON.stringify(edits)); } catch (e) {} }
function nEdits() { return Object.keys(edits).length; }
function count() { return Object.keys(labels).length; }
function show() {
  const r = ROWS[i];
  const hasCtx = !!r.ctx;
  const big = (hasCtx && !swapped) ? r.ctx : r.img;
  $("main").src = big;
  $("insetwrap").style.display = hasCtx ? "" : "none";
  if (hasCtx) { $("inset").src = swapped ? r.ctx : r.img; $("insetlabel").textContent = swapped ? "whole image" : "captioner saw"; }
  $("legend").textContent = (hasCtx && !swapped) ? "Whole image: the object is bright with a yellow outline, everything else is dimmed." : (hasCtx ? "What the captioning model was given: the object cut out on black." : "");
  const ed = $("edit"); ed.value = (edits[r.id] !== undefined) ? edits[r.id] : r.text;
  ed.classList.toggle("changed", edits[r.id] !== undefined);
  $("editnote").textContent = edits[r.id] !== undefined ? "corrected: your text will be saved next to the original" : "press E to correct this caption";
  $("pos").textContent = (i + 1) + " / " + ROWS.length; $("done").textContent = count() + " labeled, " + nEdits() + " corrected";
  $("fill").style.width = (100 * count() / ROWS.length) + "%";
  $("bg").classList.toggle("on", labels[r.id] === "good"); $("bb").classList.toggle("on", labels[r.id] === "bad");
}
function label(v) { labels[ROWS[i].id] = v; save(); if (i < ROWS.length - 1) i++; show(); }
function move(d) { i = Math.min(ROWS.length - 1, Math.max(0, i + d)); show(); }
function nextUnlabeled() { for (let k = 1; k <= ROWS.length; k++) { const j = (i + k) % ROWS.length; if (!labels[ROWS[j].id]) { i = j; show(); return; } } }
function swap() { swapped = !swapped; show(); }
function onEdit() {
  const r = ROWS[i], v = $("edit").value;
  if (v.trim() === "" || v.trim() === r.text.trim()) delete edits[r.id]; else edits[r.id] = v;
  save();
  $("edit").classList.toggle("changed", edits[r.id] !== undefined);
  $("editnote").textContent = edits[r.id] !== undefined ? "corrected: your text will be saved next to the original" : "press E to correct this caption";
  $("done").textContent = count() + " labeled, " + nEdits() + " corrected";
}
function resetText() { delete edits[ROWS[i].id]; save(); show(); }
function focusEdit() { const ed = $("edit"); ed.focus(); const n = ed.value.length; try { ed.setSelectionRange(n, n); } catch (e) {} }
function download() {
  const out = ROWS.map(r => { const o = Object.assign({}, r.meta); o.label = labels[r.id] || null; o.corrected = (edits[r.id] !== undefined) ? edits[r.id].trim() : null; return JSON.stringify(o); }).join("\\n") + "\\n";
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([out], {type: "application/json"}));
  a.download = "__DOWNLOAD__"; a.click();
}
$("bg").onclick = () => label("good"); $("bb").onclick = () => label("bad");
$("bp").onclick = () => move(-1); $("bn").onclick = () => move(1); $("bu").onclick = nextUnlabeled; $("bd").onclick = download;
$("bt").onclick = swap; $("insetwrap").onclick = swap; $("be").onclick = focusEdit; $("br").onclick = resetText;
$("edit").addEventListener("input", onEdit);
document.addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.target && e.target.tagName === "TEXTAREA") {                    // typing in the caption box: no shortcuts
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); e.target.blur(); }
    else if (e.key === "Escape") { e.preventDefault(); resetText(); e.target.blur(); }
    return;
  }
  const k = e.key.toLowerCase();
  if (k === "e") { e.preventDefault(); focusEdit(); return; }
  if (k === "g") label("good"); else if (k === "b") label("bad"); else if (k === "arrowleft") move(-1);
  else if (k === "arrowright") move(1); else if (k === "u") nextUnlabeled(); else if (k === "t") swap();
});
show();
</script></body></html>
"""


def _data_uri(path, longest, quality):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((longest, longest))        # only ever shrinks: a small picture keeps its own size
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def cmd_html(args):
    """One self-contained page to label review.jsonl in a browser: the whole picture with the object outlined, the cropped input beside it, the caption,
    Good/Bad. The judge's probabilities are not shown."""
    rows = [json.loads(line) for line in open(os.path.join(args.out, "review.jsonl")) if line.strip()]
    made = fill_context(rows, args.out, args.split)
    if made:
        print(f"made {made} whole-image picture(s) from the shards", flush=True)
    items = []
    for r in rows:
        crop = os.path.join(args.out, "images", r["id"] + ".png")
        ctx = os.path.join(args.out, "images", r["id"] + "_ctx.jpg")
        if not os.path.exists(crop):
            continue
        items.append({"id": r["id"], "text": r["text"], "img": _data_uri(crop, args.size, 82),
                      "ctx": _data_uri(ctx, args.ctx_size, 85) if os.path.exists(ctx) else None, "meta": r})
    if not items:
        sys.exit(f"No rows with an image under {args.out}/images (was `sample` run without --no-images?).")
    without = sum(1 for it in items if it["ctx"] is None)
    if without:
        print(f"WARNING: {without} row(s) have no whole-image picture (the shard could not be read from here); they show the cropped view only. "
              f"Run this on the cluster, where the shards are.", flush=True)
    # The download is named after the folder (review -> review_labels.jsonl as before, review_v3 -> review_v3_labels.jsonl), so that labeling a second set can never
    # overwrite the file of the first one.
    download = os.path.basename(os.path.abspath(args.out)) + "_labels.jsonl"
    page = PAGE.replace("__DOWNLOAD__", download).replace("__ROWS__", json.dumps(items).replace("</", "<\\/"))
    dest = os.path.join(args.out, "index.html")
    with open(dest + ".tmp", "w", encoding="utf-8") as f:
        f.write(page)
    os.replace(dest + ".tmp", dest)
    print(f"wrote {dest}: {len(items)} captions, {os.path.getsize(dest) / 1e6:.1f} MB. Open it in a browser, label, press 'Download labels' (it saves {download}).")


def _word_ops(original, corrected):
    """Word-level difference between a generated caption and the corrected one: (deleted phrases, inserted phrases, replaced (old, new) pairs, similarity 0..1)."""
    import difflib
    a, b = original.lower().split(), corrected.lower().split()
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    dele, ins, rep = [], [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "delete":
            dele.append(" ".join(a[i1:i2]))
        elif tag == "insert":
            ins.append(" ".join(b[j1:j2]))
        elif tag == "replace":
            rep.append((" ".join(a[i1:i2]), " ".join(b[j1:j2])))
    return dele, ins, rep, sm.ratio()


def corrections_report(rows, top=15):
    """What the person changed, summarised so it can become rules, an evaluation set or training pairs. Prints; returns the correction records."""
    import collections
    fixed = [r for r in rows if r.get("corrected") and r["corrected"].strip() and r["corrected"].strip().lower() != r["text"].strip().lower()]
    labeled = [r for r in rows if r.get("label") in ("good", "bad")]
    if not fixed:
        print("No corrections found (no row has a 'corrected' text different from the generated one).")
        return []
    bad = [r for r in labeled if r["label"] == "bad"]
    bad_fixed = [r for r in fixed if r.get("label") == "bad"]
    print(f"\n{len(fixed)} caption(s) corrected by hand. Of the {len(bad)} labeled bad, {len(bad_fixed)} were repaired ({100 * len(bad_fixed) / max(len(bad), 1):.0f}%); "
          f"the others had no usable description to write, or were left alone")
    by_cat = collections.Counter(r["category"] for r in fixed)
    print("  corrected, by what the pipeline had decided:", dict(by_cat), "(kept = it would have been used as it was)")
    dels, inss, reps, sims, pure_del = collections.Counter(), collections.Counter(), collections.Counter(), [], 0
    for r in fixed:
        d, i, rp, sim = _word_ops(r["text"], r["corrected"])
        sims.append(sim)
        dels.update(d); inss.update(i); reps.update(rp)
        pure_del += (not i and not rp)
    print(f"  how far they were from usable: mean word similarity {sum(sims) / len(sims):.2f} (1.0 = identical); {pure_del} of {len(fixed)} corrections only REMOVED words "
          f"({100 * pure_del / len(fixed):.0f}%): those could be done by a rule, with no model")
    print("  most often removed:   " + ("; ".join(f"'{t}' x{n}" for t, n in dels.most_common(top)) or "-"))
    print("  most often added:     " + ("; ".join(f"'{t}' x{n}" for t, n in inss.most_common(top)) or "-"))
    print("  most often replaced:  " + ("; ".join(f"'{a}' -> '{b}' x{n}" for (a, b), n in reps.most_common(top)) or "-"))
    return fixed


def cmd_corrections(args):
    """Writes the corrections as clean pairs (generated caption, your caption, where to find the picture) and prints what was changed."""
    rows = [json.loads(line) for line in open(args.labels) if line.strip()]
    fixed = corrections_report(rows)
    if not fixed:
        return
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.labels)), "corrections.jsonl")
    with open(out, "w") as f:
        for r in fixed:
            f.write(json.dumps({"id": r["id"], "original": r["text"], "corrected": r["corrected"].strip(), "label": r.get("label"), "category": r["category"],
                                "reasons": r.get("reasons"), "shard": r["shard"], "split": r.get("split", "train"), "record": r["record"], "slot": r["slot"]}) + "\n")
    print(f"\nwrote {len(fixed)} pairs to {out}  (shard, split, record and slot say which picture each belongs to)")


def cmd_score(args):
    rows = [json.loads(line) for line in open(args.labels) if line.strip()]
    labeled = [r for r in rows if r.get("label") in ("good", "bad")]
    if not labeled:
        sys.exit("No rows have label 'good' or 'bad' yet.")
    w = lambda r: r.get("weight", 1.0)                                                      # noqa: E731
    good = sum(1 for r in labeled if r["label"] == "good")
    print(f"{len(labeled)} labeled rows ({len(rows) - len(labeled)} unlabeled ignored): {good} good, {len(labeled) - good} bad")
    by_cat = {}
    for r in labeled:
        by_cat.setdefault(r["category"], [0, 0])[0 if r["label"] == "good" else 1] += 1
    print("by what the pipeline decided at the default thresholds (good / bad):")
    for cat, (g, b) in sorted(by_cat.items()):
        print(f"  {cat:6s} good={g:4d} bad={b:4d}")
    rule_good = by_cat.get("rule", [0, 0])[0]
    if rule_good:
        print(f"  NOTE: {rule_good} caption(s) the rules rejected were labeled good; look at those rows, the rules may be too strict")

    # Weighted by how many captions each row stands for, so the sweep describes the whole scanned population, not the review sample.
    total_good = sum(w(r) for r in labeled if r["label"] == "good")
    scored = [r for r in labeled if r["p_coherent"] is not None]                      # rows the model judge actually saw
    rule_lost_good = sum(w(r) for r in labeled if r["p_coherent"] is None and r["label"] == "good")
    print(f"estimated good share of all scanned captions: {total_good / sum(w(r) for r in labeled):.1%}")
    results = []
    for a in [x / 20 for x in range(2, 19)]:
        for b in [x / 20 for x in range(1, 19)]:
            kept = [r for r in scored if r["p_coherent"] >= a and r["p_background"] <= b]
            if not kept:
                continue
            kw = sum(w(r) for r in kept)
            kg = sum(w(r) for r in kept if r["label"] == "good")
            results.append({"coherent_min": a, "background_max": b, "kept": len(kept), "kept_share": kw / sum(w(r) for r in labeled),
                            "precision": kg / kw, "recall": kg / total_good if total_good else 0.0})
    if not results:
        sys.exit("No threshold pair keeps anything; the judge probabilities look unusable on this sample.")
    ok = [r for r in results if r["precision"] >= args.target_precision]
    print(f"\ntarget precision {args.target_precision} (share of kept captions that are good); recall = share of all good captions kept "
          f"(good captions the rules rejected, about {rule_lost_good / total_good:.1%} of all good ones, count against recall)" if total_good else "")
    if ok:
        best = max(ok, key=lambda r: (round(r["recall"], 6), round(r["precision"], 6), -abs(r["coherent_min"] - 0.5) - abs(r["background_max"] - 0.5)))   # ties: nearest the middle
        print(f"SUGGESTED: --coherent-min {best['coherent_min']:.2f} --background-max {best['background_max']:.2f}  "
              f"(precision {best['precision']:.3f}, recall {best['recall']:.3f}, keeps about {best['kept_share']:.1%} of captions)")
    else:
        top = max(results, key=lambda r: r["precision"])
        print(f"NO threshold pair reaches {args.target_precision}. Best precision is {top['precision']:.3f} at "
              f"--coherent-min {top['coherent_min']:.2f} --background-max {top['background_max']:.2f} (recall {top['recall']:.3f}). "
              f"The judge is not separating good from bad well enough on this sample. A larger text judge (data/fetch_judge.sh) will probably not fix it: the judge reads only the caption, so it cannot see a fluent caption that names the wrong thing. Captioning the rejected masks again from the whole picture (data/recaption_rejected.py) addresses the cause.")
    print("\ndefault thresholds (0.50 / 0.50) for comparison:")
    d = [r for r in results if abs(r["coherent_min"] - 0.5) < 1e-9 and abs(r["background_max"] - 0.5) < 1e-9]
    print("  " + (f"precision {d[0]['precision']:.3f}, recall {d[0]['recall']:.3f}, keeps about {d[0]['kept_share']:.1%}" if d else "keeps nothing"))
    print(f"labeled rows are a sample of {len(labeled)}; with fewer than ~200 labels treat the third decimal as noise.")
    corrections_report(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--src", nargs="+", required=True, help="verified shard directories")
    s.add_argument("--split", default="train")
    s.add_argument("--n", type=int, default=300)
    s.add_argument("--max-records", type=int, default=3000, help="records to scan per shard")
    s.add_argument("--out", default="review")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--no-images", action="store_true")
    s.set_defaults(fn=cmd_sample)
    h = sub.add_parser("html")
    h.add_argument("--out", default="review", help="the folder `sample` wrote (review.jsonl and images/)")
    h.add_argument("--size", type=int, default=360, help="longest side of the small cropped picture, pixels (never enlarged)")
    h.add_argument("--ctx-size", type=int, default=720, help="longest side of the whole-image picture, pixels (never enlarged; the stored images are about 375 x 560)")
    h.add_argument("--split", default="train", help="split the rows were sampled from (only for review.jsonl files made before rows recorded it)")
    h.set_defaults(fn=cmd_html)
    c = sub.add_parser("corrections", help="summarise the captions you corrected by hand and write them out as pairs")
    c.add_argument("--labels", required=True, help="the file the page's Download labels button saved")
    c.add_argument("--out", default=None, help="default: corrections.jsonl next to the labels file")
    c.set_defaults(fn=cmd_corrections)
    t = sub.add_parser("score")
    t.add_argument("--labels", required=True)
    t.add_argument("--target-precision", type=float, default=0.95)
    t.set_defaults(fn=cmd_score)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
