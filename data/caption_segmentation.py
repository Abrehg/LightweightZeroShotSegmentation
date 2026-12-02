"""Caption the segmentation data, one shard at a time, offline and resumable.

Logic is the approved captioning logic from the packaged populate_segmentation_dataset.py, in this order:
  slot      one per mask (image records) or per tracked object (video records)
  crop      cut the object out at its mask's bounding box and paste it on black
  generate  InstructBLIP flan-t5-xl, fixed prompt per persona, beam search 3, max 75 tokens, repetition penalty 1.5
  clean     strip opening boilerplate ("a photo of"...), black-background phrases, tidy punctuation
  state     a slot goes null -> raw text -> CLIP token ids, in two separate runs (generate, then tokenize)

What differs from the packaged script, on purpose:
  * SA-V: the caption is generated from the frame where the object's mask is LARGEST (earliest frame on a tie), not the
    frame where it first appears. rep_frame_idx is updated to that frame so data/sam3_labels.py, which looks
    at rep_frame_idx, stays consistent with the caption; the original is kept as first_seen_frame_idx.
  * Resumable: progress is flushed every --checkpoint-every records, so a job cut off by its time limit restarts where it
    stopped (losing at most that many records) instead of from zero.
  * Offline: the model is read from the local copy only (data/fetch_blip.py); no network fallback.
  * Refuses to run on data that data/prep_segmentation.py has not verified.
  * Inputs are never modified; outputs go to a separate directory.

    # generate raw captions for SA-1B shard 3 (also reads SLURM_ARRAY_TASK_ID)
    python data/caption_segmentation.py --mode generate --shard 3
    # after reviewing the raw text, convert it to CLIP token ids (no GPU, no model)
    python data/caption_segmentation.py --mode tokenize --shard 3
    # SA-V, after data/prepare_sav.py has merged and sharded it (reads raw/sav_sharded/shard_03, writes captioned/sav/shard_03)
    python data/caption_segmentation.py --mode generate --dataset sav --shard 3
    # or any directory holding train.json.gz and val.json.gz
    python data/caption_segmentation.py --mode generate --dataset sav --src-dir RAW --dst-dir OUT
"""
import argparse
import base64
import contextlib
import fcntl
import gzip
import hashlib
import io
import json
import os
SCRATCH_ROOT = os.environ.get("SCRATCH") or os.path.join(os.environ.get("CLUSTER_HOME", ""), "scratch")   # the cluster home comes from .secrets.env (see README)
import random
import re
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.blip_local import DEFAULT_LOCAL_DIR, local_model_ready  # noqa: E402

DEFAULT_SEG_DIR = os.path.join(SCRATCH_ROOT, "segmentation")
PROMPTS = [
    "Describe the subject of the image using a short, descriptive search query.",
    "A simple description of the subject, including its main color and what it is doing.",
    "Write a brief, one-sentence caption for this image.",
    "A factual label for the subject in the image.",
]
BOILERPLATE_PREFIXES = [
    "a photo of", "a close-up of", "it's a photo of", "the image shows",
    "the image depicts", "the image features", "the picture shows", "in this image,",
    "this image shows", "this is a photo of", "this is a picture of",
    "the subject of the image is", "the main subject of this image is",
    # seen in the shard-0 captions ("an image of a stone wall ..."); LAION-style captions, which CLIP and the Prior were trained on, do not start this way
    "this is an image of", "an image showing", "a picture showing", "an image of", "a picture of", "a photograph of", "a close up of", "a closeup of",
]
BLACK_BACKGROUND = re.compile(r"\s*(on|in|with|against|in front of)\s+(a|the)\s+black\s+(background|surface|area)\b", re.IGNORECASE)
CHUNK = 4 << 20
# After "approved" cleaning, the "short" style keeps the first sentence, drops "in the background" phrases and ", which ..." asides.
SENTENCE_END = re.compile(r"(?<=[A-Za-z0-9\"')])\.\s+")
BACKGROUND_PHRASE = re.compile(r"\s*,?\s*\b(in|on|against|from|with|over)\s+(the|a)\s+(background|backdrop)(\s+of\s+(the|this)\s+(image|picture|photo|scene))?", re.IGNORECASE)
WHICH_ASIDE = re.compile(r",?\s+\bwhich\b.*$", re.IGNORECASE)
CAPTION_STYLES = ("approved", "short")
DEFAULT_CAPTION_STYLE = "short"
# Generation settings. The first two are the approved ones (the packaged script's); changing them changes the captions.
DEFAULT_NUM_BEAMS = 3
DEFAULT_MAX_LENGTH = 75
# Batching only changes speed: masks per generate call, and records read ahead so that batches stay full.
DEFAULT_BATCH_SIZE = 64            # measured on a V100 (data/bench_captioner.py, job 4861330): 24x faster than one at a time, 12 to 14 GB of 32
SHORT_MAX_LENGTH = 32              # the short style keeps the first sentence, and 32 tokens gave the same first sentence as 75 for 12 of 12 real masks
TYPICAL_MASKS_PER_IMAGE = 7        # SA-1B average after the area filter, used to size the window of records when no limit is set


# ---------------------------------------------------------------------------------------------- streaming JSON array
@contextlib.contextmanager
def exclusive_shard_lock(directory, what):
    """One writer per shard directory. Two jobs captioning or judging the same shard would append to the same partial file and corrupt it (the same
    thing happened to the extraction when the pipeline was submitted twice). The second process stops at once and says who holds the lock. The lock is
    released when the process ends, however it ends, so a killed job never blocks its own resubmission."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, ".lock")
    f = open(path, "a+")
    try:
        fcntl.lockf(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.seek(0)
        holder = f.read().strip() or "unknown"
        f.close()
        sys.exit(f"Another {what} process holds {path} ({holder}). Two writers on one shard would corrupt it, so this one is not starting. "
                 f"If that job is gone, the lock is already free and this message cannot appear; if it is running, let it finish or cancel it first.")
    # The lock only stops processes that take it. A job started before the lock existed (or by an old copy of the script) holds nothing, but it still appends to
    # <split>.partial.jsonl.gz every few seconds: if a file in the folder changed in the last two minutes, wait; if it keeps changing, someone is still writing.
    waited = 0
    while waited <= 140:
        newest = max([os.path.getmtime(os.path.join(directory, n)) for n in os.listdir(directory) if n.endswith((".partial.jsonl.gz", ".progress.json"))] or [0])
        age = time.time() - newest
        if age > 120:
            break
        if waited == 0:
            print(f"[lock] {directory}: a progress file changed {age:.0f} s ago, so another process may still be writing; waiting up to 140 s to see.", flush=True)
        time.sleep(10)
        waited += 10
    else:
        f.close()
        sys.exit(f"{directory}: files are still being written by a process that holds no lock (a job started before the locks existed, e.g. an array task). "
                 f"Not starting a second writer on this shard; cancel that job (it resumes from its last checkpoint) and run this again.")
    f.seek(0)
    f.truncate()
    f.write(f"{what}: slurm job {os.environ.get('SLURM_ARRAY_JOB_ID') or os.environ.get('SLURM_JOB_ID', '-')} task {os.environ.get('SLURM_ARRAY_TASK_ID', '-')} "
            f"pid {os.getpid()} since {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.flush()
    try:
        yield
    finally:
        f.close()


def iter_json_array(path):
    """Yields the records of a gzip-compressed JSON array one at a time, without loading the file."""
    dec = json.JSONDecoder()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        buf, pos, eof = "", 0, False

        def fill():
            nonlocal buf, pos, eof
            more = f.read(CHUNK)
            if not more:
                eof = True
                return
            buf = buf[pos:] + more
            pos = 0

        fill()
        while True:
            while pos < len(buf) and buf[pos].isspace():
                pos += 1
            if pos < len(buf) or eof:
                break
            fill()
        if pos >= len(buf) or buf[pos] != "[":
            raise ValueError(f"{path} is not a JSON array")
        pos += 1
        while True:
            while True:
                while pos < len(buf) and buf[pos] in " \t\r\n,":
                    pos += 1
                if pos < len(buf) or eof:
                    break
                fill()
            if pos >= len(buf):
                raise ValueError(f"{path} ends before the array is closed (truncated file?)")
            if buf[pos] == "]":
                return
            while True:
                try:
                    rec, end = dec.raw_decode(buf, pos)
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise ValueError(f"{path} ends inside a record (truncated file?)")
                    fill()
            pos = end
            yield rec


# ------------------------------------------------------------------------------------------------- decoding helpers
def decode_image(b64):
    from PIL import Image
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def decode_mask(b64):
    """Binary mask as an 'L' image with values 0 or 255."""
    from PIL import Image
    m = Image.open(io.BytesIO(base64.b64decode(b64))).convert("L")
    return m.point(lambda v: 255 if v > 127 else 0)


def mask_area(b64):
    """Number of mask pixels, from the 256-bin histogram (no per-pixel Python loop)."""
    from PIL import Image
    m = Image.open(io.BytesIO(base64.b64decode(b64))).convert("L")
    return sum(m.histogram()[128:])


def largest_mask_frame(rec, obj, area_fn=mask_area):
    """(frame_index, mask_b64) of the frame where this object's mask covers the most pixels; the earliest frame wins a tie.
    (None, None) if no frame holds a mask for the object."""
    best_idx, best_b64, best_area = None, None, -1
    for idx, frame in enumerate(rec["frames"]):
        for m in frame["masks"]:
            if m["object_id"] != obj["object_id"]:
                continue
            area = area_fn(m["mask"])
            if area > best_area:
                best_idx, best_b64, best_area = idx, m["mask"], area
    return best_idx, best_b64


# ----------------------------------------------------------------------------------------------------------- model
def clean_caption(caption):
    lowered = caption.lower()
    for prefix in BOILERPLATE_PREFIXES:
        if lowered.startswith(prefix):
            caption = caption[len(prefix):].lstrip()
            break
    caption = BLACK_BACKGROUND.sub("", caption)
    kept = [s for s in caption.split(".") if "background is black" not in s.lower() and s.strip()]
    return ". ".join(kept).strip(" .,")


def clean_caption_short(caption):
    """The approved cleaning, then only the first sentence, without "in the background" phrases or ", which ..." asides. The real model
    (data/bench_captioner.py, jobs 4859125) writes about 47 words in several sentences; the first sentence is the useful part."""
    c = clean_caption(caption)
    c = SENTENCE_END.split(c.strip(), maxsplit=1)[0]
    c = BACKGROUND_PHRASE.sub("", c)
    c = WHICH_ASIDE.sub("", c)
    return c.strip(" .,")


def clean_for_style(caption, style):
    return clean_caption_short(caption) if style == "short" else clean_caption(caption)


class BlipCaptioner:
    def __init__(self, device, local_dir=DEFAULT_LOCAL_DIR, num_beams=DEFAULT_NUM_BEAMS, max_length=DEFAULT_MAX_LENGTH, style=DEFAULT_CAPTION_STYLE):
        from data.blip_local import load_blip
        self.device = device
        self.num_beams, self.max_length, self.style = num_beams, max_length, style
        self.processor, self.model, self.dtype = load_blip(device, local_dir)

    @staticmethod
    def object_on_black(image, mask):
        """The object cut out at its bounding box on a black background, or None if the mask is empty."""
        from PIL import Image
        bbox = mask.getbbox()
        if not bbox:
            return None
        rgba = image.convert("RGBA").crop(bbox)
        rgba.putalpha(mask.crop(bbox))
        background = Image.new("RGB", rgba.size, (0, 0, 0))
        background.paste(rgba, mask=rgba.split()[3])
        return background

    def _sync(self):
        if self.device == "cuda":
            import torch
            torch.cuda.synchronize()

    def captions_for_batch(self, pairs, personas, batch_size=DEFAULT_BATCH_SIZE, timings=None):
        """pairs: list of (image, mask). Returns, for each pair in order, a list of `personas` cleaned captions ("object" for an empty
        mask). Up to batch_size cutouts go through one generate call. Every cutout in a call gets the same prompt, so nothing is padded.
        timings (optional dict) accumulates seconds spent in 'prep' (cutout and processor), 'generate' and 'decode'."""
        import torch
        out = [None] * len(pairs)
        todo = []
        for i, (image, mask) in enumerate(pairs):
            cutout = self.object_on_black(image, mask)
            if cutout is None:
                out[i] = ["object"] * personas
            else:
                out[i] = []
                todo.append((i, cutout))
        clock = time.perf_counter
        for p in range(personas):
            for start in range(0, len(todo), batch_size):
                chunk = todo[start:start + batch_size]
                t0 = clock()
                inputs = self.processor(images=[c for _, c in chunk], text=[PROMPTS[p]] * len(chunk), return_tensors="pt",
                                        padding=True).to(self.device, self.dtype)
                self._sync()
                t1 = clock()
                with torch.no_grad():
                    ids = self.model.generate(**inputs, max_length=self.max_length, min_length=1, num_beams=self.num_beams,
                                              repetition_penalty=1.5)
                self._sync()
                t2 = clock()
                texts = self.processor.batch_decode(ids, skip_special_tokens=True)
                for (i, _), text in zip(chunk, texts):
                    out[i].append(clean_for_style(text.strip(), self.style))
                if timings is not None:
                    timings["prep"] = timings.get("prep", 0.0) + (t1 - t0)
                    timings["generate"] = timings.get("generate", 0.0) + (t2 - t1)
                    timings["decode"] = timings.get("decode", 0.0) + (clock() - t2)
        return out

    def captions_for(self, image, mask, personas):
        return self.captions_for_batch([(image, mask)], personas, batch_size=1)[0]


# --------------------------------------------------------------------------------------------------- record logic
def _choose_masks(rec, pending, keep, pick, area_fn):
    """Which `keep` of the uncaptioned mask slots to caption. 'random' is reproducible (seeded from the image itself, so a resumed or
    repeated run chooses the same masks); 'largest' takes the biggest masks."""
    if pick == "largest":
        ranked = sorted(pending, key=lambda i: -area_fn(rec["masks"][i]))
        return sorted(ranked[:keep])
    img = rec["image"]
    mid = len(img) // 2
    seed = int(hashlib.sha1((img[mid:mid + 512] + str(len(img))).encode()).hexdigest()[:12], 16)
    return sorted(random.Random(seed).sample(pending, keep))


def plan_record(rec, personas, decode_image_fn=decode_image, decode_mask_fn=decode_mask, area_fn=mask_area, max_masks=None, pick="random"):
    """Decides what in rec needs a caption. Returns (jobs, filled): each job is (setter, image, mask) with setter(captions) writing the result
    into rec; filled counts slots completed on the spot (video objects with no mask in any frame). max_masks (images only) captions at most
    that many masks per image, counting any already captioned; the other slots stay null."""
    jobs, filled = [], 0
    if rec["type"] == "image":
        pending = [i for i, current in enumerate(rec["captions"]) if current is None]
        if max_masks is not None:
            keep = max(0, max_masks - (len(rec["captions"]) - len(pending)))
            if len(pending) > keep:
                pending = _choose_masks(rec, pending, keep, pick, area_fn) if keep else []
        image = None
        for i in pending:
            if image is None:
                image = decode_image_fn(rec["image"])       # one JPEG decode per record, shared by all its masks
            jobs.append((lambda caps, i=i: rec["captions"].__setitem__(i, caps), image, decode_mask_fn(rec["masks"][i])))
    else:
        for obj in rec["objects"]:
            if obj["captions"] is not None:
                continue
            frame_idx, mask_b64 = largest_mask_frame(rec, obj, area_fn)
            if frame_idx is None:
                obj["captions"] = ["object"] * personas     # no frame holds a mask for this object
                filled += 1
                continue
            if obj.get("rep_frame_idx") != frame_idx:
                obj.setdefault("first_seen_frame_idx", obj.get("rep_frame_idx"))
                obj["rep_frame_idx"] = frame_idx
            image = decode_image_fn(rec["frames"][frame_idx]["image"])
            jobs.append((lambda caps, obj=obj: obj.__setitem__("captions", caps), image, decode_mask_fn(mask_b64)))
    return jobs, filled


def caption_record(rec, captioner, personas, decode_image_fn=decode_image, decode_mask_fn=decode_mask, area_fn=mask_area,
                   max_masks=None, pick="random"):
    """Fills the null caption slots of one record in place, one mask at a time. Returns how many slots were filled."""
    jobs, filled = plan_record(rec, personas, decode_image_fn, decode_mask_fn, area_fn, max_masks, pick)
    for setter, image, mask in jobs:
        setter(captioner.captions_for(image, mask, personas))
        filled += 1
    return filled


def caption_records(recs, captioner, personas, batch_size=DEFAULT_BATCH_SIZE, decode_image_fn=decode_image, decode_mask_fn=decode_mask,
                    area_fn=mask_area, max_masks=None, pick="random", profile=None):
    """Same result as caption_record on each record, but the masks of all the records are gathered first and sent through the model
    batch_size at a time. A captioner without captions_for_batch is driven one mask at a time. Returns how many slots were filled."""
    jobs, filled = [], 0
    t_plan = time.perf_counter()
    for rec in recs:
        j, f = plan_record(rec, personas, decode_image_fn, decode_mask_fn, area_fn, max_masks, pick)
        jobs += j
        filled += f
    if profile is not None:
        profile["plan"] = profile.get("plan", 0.0) + (time.perf_counter() - t_plan)
    t_model = time.perf_counter()
    batched = getattr(captioner, "captions_for_batch", None)
    for start in range(0, len(jobs), max(1, batch_size)):
        chunk = jobs[start:start + max(1, batch_size)]
        if batched is not None:
            results = batched([(image, mask) for _, image, mask in chunk], personas, batch_size=max(1, batch_size))
        else:
            results = [captioner.captions_for(image, mask, personas) for _, image, mask in chunk]
        for (setter, _, _), caps in zip(chunk, results):
            setter(caps)
            filled += 1
    if profile is not None:
        profile["model"] = profile.get("model", 0.0) + (time.perf_counter() - t_model)
    return filled


def is_raw(entry):
    return isinstance(entry, list) and len(entry) > 0 and isinstance(entry[0], str)


def tokenize_record(rec, tokenize_fn):
    """Replaces raw-text caption lists with CLIP token ids in place. Returns how many slots changed."""
    changed = 0
    if rec["type"] == "image":
        for i, entry in enumerate(rec["captions"]):
            if is_raw(entry):
                rec["captions"][i] = [tokenize_fn(t) for t in entry]
                changed += 1
    else:
        for obj in rec["objects"]:
            if is_raw(obj["captions"]):
                obj["captions"] = [tokenize_fn(t) for t in obj["captions"]]
                changed += 1
    return changed


# ------------------------------------------------------------------------------------------ resumable file handling
def _read_progress(path):
    try:
        with open(path) as f:
            p = json.load(f)
        return int(p["records"]), int(p["offset"])
    except (OSError, ValueError, KeyError):
        return None


def _write_progress(path, records, offset):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"records": records, "offset": offset}, f)
    os.replace(tmp, path)


def _finalize(partial, final, expected_records):
    """Turns the one-record-per-line partial file into the JSON array the loader reads, atomically."""
    tmp = final + ".tmp"
    n = 0
    with gzip.open(partial, "rt", encoding="utf-8") as src, gzip.open(tmp, "wt", encoding="utf-8") as dst:
        dst.write("[")
        for line in src:
            line = line.strip()
            if not line:
                continue
            if n:
                dst.write(",")
            dst.write(line)
            n += 1
        dst.write("]")
    if n != expected_records:
        os.remove(tmp)
        raise RuntimeError(f"finalize wrote {n} records but {expected_records} were captioned")
    os.replace(tmp, final)


def stream_split(src, dst_dir, split, make_processor, checkpoint_every, stop_after=None, log_every=25, unit="captions", group_size=None):
    """Resumable pass over src into dst_dir/<split>.json.gz, shared by captioning and judging.
    make_processor() is called once, lazily. By default it returns process(rec) -> int, called one record at a time. With group_size=N it
    returns process(list_of_records) -> int instead, called on windows of up to N records (so a batching processor can keep its batches
    full). Either way it edits the records in place and returns how many items it handled; records are written in order, and the
    checkpoint every `checkpoint_every` records is the same, so a window never changes what a resume sees. Returns 'done', 'skipped',
    or 'stopped' (stop_after reached; resumable)."""
    final = os.path.join(dst_dir, f"{split}.json.gz")
    partial = os.path.join(dst_dir, f"{split}.partial.jsonl.gz")
    progress = os.path.join(dst_dir, f"{split}.progress.json")
    if os.path.exists(final):
        print(f"[{split}] already complete: {final}", flush=True)
        return "skipped"
    os.makedirs(dst_dir, exist_ok=True)

    done_records, offset = 0, 0
    prog = _read_progress(progress)
    if prog and os.path.exists(partial):
        done_records, offset = prog
        with open(partial, "r+b") as f:
            f.truncate(offset)      # drop anything written after the last flushed checkpoint
        print(f"[{split}] resuming after {done_records} records", flush=True)
    else:
        open(partial, "wb").close()

    state = {"process": None, "new_records": 0, "new_captions": 0, "next_ckpt": checkpoint_every, "next_log": log_every,
             "last_t": time.time(), "last_n": 0}
    pending = []
    t0 = time.time()
    prof = {"read": 0.0, "process": 0.0, "write": 0.0}

    def flush(out):
        """Processes and writes the pending window. True if stop_after was reached."""
        if not pending:
            return False
        if state["process"] is None:
            state["process"] = make_processor()
        recs = [r for _, r in pending]
        t_p = time.perf_counter()
        state["new_captions"] += state["process"](recs) if group_size is not None else state["process"](recs[0])
        t_w = time.perf_counter()
        prof["process"] += t_w - t_p
        for r in recs:
            out.write(gzip.compress((json.dumps(r) + "\n").encode("utf-8"), compresslevel=3))
        prof["write"] += time.perf_counter() - t_w
        state["new_records"] += len(recs)
        last_idx = pending[-1][0]
        pending.clear()
        n = state["new_records"]
        stop = stop_after is not None and n >= stop_after
        if n >= state["next_ckpt"] or stop:
            out.flush()
            os.fsync(out.fileno())
            _write_progress(progress, last_idx + 1, out.tell())
            state["next_ckpt"] = (n // checkpoint_every + 1) * checkpoint_every
        if n >= state["next_log"]:
            rate = n / max(time.time() - t0, 1e-6)
            span = max(time.time() - t0, 1e-6)
            inner = getattr(state["process"], "profile", None)
            split_txt = f"read {100 * prof['read'] / span:.0f}%, process {100 * prof['process'] / span:.0f}%"
            if inner:
                split_txt += f" (decode/plan {100 * inner.get('plan', 0) / span:.0f}%, model {100 * inner.get('model', 0) / span:.0f}%)"
            split_txt += f", write {100 * prof['write'] / span:.0f}%"
            now = time.time()
            recent = (n - state["last_n"]) / max(now - state["last_t"], 1e-6)       # the overall average hides a node that slows down mid-job
            state["last_t"], state["last_n"] = now, n
            print(f"[{split}] record {last_idx + 1}: {state['new_captions']} {unit} this run ({rate:.2f} records/s overall, {recent:.2f} just now) | time: {split_txt}", flush=True)
            state["next_log"] = (n // log_every + 1) * log_every
        if stop:
            print(f"[{split}] stopping after {n} new records (--stop-after); resumable", flush=True)
        return stop

    total = 0
    with open(partial, "ab") as out:
        records = iter_json_array(src)
        idx = -1
        while True:
            t_r = time.perf_counter()
            rec = next(records, None)
            prof["read"] += time.perf_counter() - t_r
            if rec is None:
                break
            idx += 1
            total = idx + 1
            if idx < done_records:
                continue
            pending.append((idx, rec))
            target = 1 if group_size is None else group_size
            if stop_after is not None:
                target = max(1, min(target, stop_after - state["new_records"]))     # a window never runs past stop_after
            if len(pending) >= target and flush(out):
                return "stopped"
        if flush(out):
            return "stopped"
        out.flush()
        os.fsync(out.fileno())
    _finalize(partial, final, total)
    os.remove(partial)
    if os.path.exists(progress):
        os.remove(progress)
    print(f"[{split}] done: {total} records ({state['new_records']} new, {state['new_captions']} {unit}) -> {final}", flush=True)
    return "done"


def generate_split(src, dst_dir, split, captioner_factory, personas, checkpoint_every, stop_after=None, log_every=25,
                   batch_size=1, window_records=1, max_masks=None, pick="random"):
    """Caption one split into dst_dir. batch_size=1 and window_records=1 is the original one-mask-at-a-time behaviour; larger values batch the
    masks of up to window_records records through the model batch_size at a time. Returns 'done', 'skipped', or 'stopped'."""
    batching = batch_size > 1 or window_records > 1

    class _Grouped:
        """Callable on a window of records; .profile accumulates seconds spent planning (decoding) and in the model."""
        def __init__(self, captioner):
            self.captioner, self.profile = captioner, {}

        def __call__(self, recs):
            return caption_records(recs, self.captioner, personas, batch_size, max_masks=max_masks, pick=pick, profile=self.profile)

    def make_processor():
        captioner = captioner_factory()
        if batching:
            return _Grouped(captioner)
        return lambda rec: caption_record(rec, captioner, personas, max_masks=max_masks, pick=pick)
    return stream_split(src, dst_dir, split, make_processor, checkpoint_every, stop_after, log_every, unit="captions",
                        group_size=max(1, window_records) if batching else None)


def tokenize_split(path, tokenize_fn):
    """Convert raw-text captions to token ids in an already-captioned file, atomically, in place."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run --mode generate first")
    tmp = path + ".tmp"
    n = changed = 0
    with gzip.open(tmp, "wt", encoding="utf-8") as dst:
        dst.write("[")
        for rec in iter_json_array(path):
            changed += tokenize_record(rec, tokenize_fn)
            if n:
                dst.write(",")
            dst.write(json.dumps(rec))
            n += 1
        dst.write("]")
    os.replace(tmp, path)
    print(f"[tokenize] {os.path.basename(path)}: {n} records, {changed} slots converted", flush=True)
    return n, changed


# ------------------------------------------------------------------------------------------------------------ CLI
def check_verified(seg_dir, dataset):
    path = os.path.join(seg_dir, "MANIFEST.json")
    if not os.path.exists(path):
        sys.exit(f"{path} not found. Run data/prep_segmentation.sh first (it unpacks the zips and verifies them).")
    with open(path) as f:
        manifest = json.load(f)
    verified = manifest.get("verified")
    if not isinstance(verified, dict) or not verified.get(dataset):
        sys.exit(f"{path} does not show '{dataset}' as verified (verified={verified}). "
                 f"Re-run data/prep_segmentation.sh and check it reports no problems.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["generate", "tokenize"], required=True)
    p.add_argument("--dataset", choices=["sa1b", "sav"], default="sa1b")
    p.add_argument("--seg-dir", default=DEFAULT_SEG_DIR)
    p.add_argument("--shard", type=int, default=None, help="shard number (default: SLURM_ARRAY_TASK_ID)")
    p.add_argument("--src-dir", default=None, help="directory holding train.json.gz and val.json.gz to caption")
    p.add_argument("--dst-dir", default=None, help="where captioned output goes (also where --mode tokenize reads)")
    p.add_argument("--splits", default="val,train", help="comma list, in order (default: val first, so a quick end-to-end result exists early)")
    p.add_argument("--personas", type=int, default=1, choices=[1, 2, 3, 4], help="captions per mask (default 1, the packaged script's setting)")
    p.add_argument("--checkpoint-every", type=int, default=50, help="records between resume checkpoints")
    p.add_argument("--stop-after", type=int, default=None, help="stop after this many NEW records per split (testing / short jobs); resumable")
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    p.add_argument("--model-dir", default=DEFAULT_LOCAL_DIR)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="masks per generate call (speed only; 1 = the original one at a time)")
    p.add_argument("--window-records", type=int, default=None, help="records read ahead so that batches stay full (speed only); default: enough records to fill one batch")
    p.add_argument("--num-beams", type=int, default=DEFAULT_NUM_BEAMS, help="beam search width; the approved value is 3, 1 (greedy) is faster and cruder")
    p.add_argument("--max-length", type=int, default=None, help="longest caption in tokens; default 32 for the short style (same first sentence as 75, half the time) and 75 for the approved style")
    p.add_argument("--caption-style", choices=CAPTION_STYLES, default=DEFAULT_CAPTION_STYLE,
                   help="'short' keeps the first sentence (the real model writes ~47 words in several sentences, and 99%% of those fail the rule layer); "
                        "'approved' is the original cleaning only")
    p.add_argument("--max-masks-per-image", type=int, default=None, help="caption at most this many masks of each image; the rest stay null and are dropped by finalize (more images per caption budget)")
    p.add_argument("--mask-pick", choices=["random", "largest"], default="random", help="which masks to caption with --max-masks-per-image")
    p.add_argument("--skip-verified-check", action="store_true", help="skip the MANIFEST.json check (tests only)")
    args = p.parse_args()

    if args.src_dir is None or args.dst_dir is None:
        shard = args.shard if args.shard is not None else os.environ.get("SLURM_ARRAY_TASK_ID")
        if shard is None:
            sys.exit("Pass --shard N, run as a SLURM array task, or give --src-dir and --dst-dir.")
        name = f"shard_{int(shard):02d}"
        # SA-1B arrives pre-sharded; SA-V is sharded by data/prepare_sav.py into raw/sav_sharded.
        raw_root = os.path.join(args.seg_dir, "raw", "sa1b", "gpu_shards") if args.dataset == "sa1b" else os.path.join(args.seg_dir, "raw", "sav_sharded")
        args.src_dir = args.src_dir or os.path.join(raw_root, name)
        args.dst_dir = args.dst_dir or os.path.join(args.seg_dir, "captioned", args.dataset, name)
    splits = [s for s in args.splits.split(",") if s]
    if args.mode == "generate" and not args.skip_verified_check:
        # Only generation reads the raw shards that MANIFEST.json vouches for. Tokenizing works on the judged copies, so it must not be blocked
        # while a new delivery is being unpacked (the flag is cleared during extraction).
        check_verified(args.seg_dir, args.dataset)
    print(f"mode={args.mode} src={args.src_dir} dst={args.dst_dir} splits={splits} personas={args.personas}", flush=True)

    if args.mode == "tokenize":
        from models.clip_model import CLIPTokenize
        tokenize_fn = lambda text: CLIPTokenize(text).squeeze(0).tolist()   # noqa: E731
        for split in splits:
            tokenize_split(os.path.join(args.dst_dir, f"{split}.json.gz"), tokenize_fn)
        return

    for split in splits:
        if not os.path.exists(os.path.join(args.src_dir, f"{split}.json.gz")):
            sys.exit(f"{args.src_dir}/{split}.json.gz not found")
    ready, reason = local_model_ready(args.model_dir)
    if not ready:
        sys.exit(f"Local captioning model is not ready: {reason}\nRun data/fetch_blip.sh first.")
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("WARNING: no GPU in use; captioning on CPU is far too slow for real shards.", flush=True)
    max_length = args.max_length or (SHORT_MAX_LENGTH if args.caption_style == "short" else DEFAULT_MAX_LENGTH)
    window_records = args.window_records or max(1, -(-args.batch_size // (args.max_masks_per_image or TYPICAL_MASKS_PER_IMAGE)))
    factory = lambda: BlipCaptioner(device, args.model_dir, num_beams=args.num_beams, max_length=max_length, style=args.caption_style)   # noqa: E731
    print(f"generation: style={args.caption_style} beams={args.num_beams} max_length={max_length} batch_size={args.batch_size} window_records={window_records} "
          f"max_masks_per_image={args.max_masks_per_image} ({args.mask_pick})", flush=True)
    results = {}
    with exclusive_shard_lock(args.dst_dir, "caption"):
        for split in splits:
            results[split] = generate_split(os.path.join(args.src_dir, f"{split}.json.gz"), args.dst_dir, split, factory,
                                            args.personas, args.checkpoint_every, args.stop_after, batch_size=args.batch_size,
                                            window_records=window_records, max_masks=args.max_masks_per_image, pick=args.mask_pick)
    print(f"results: {results}", flush=True)
    if any(r == "stopped" for r in results.values()):
        sys.exit(3)      # not finished; resubmit to continue


if __name__ == "__main__":
    main()
