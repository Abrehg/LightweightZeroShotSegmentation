# populate_laion_dataset.py
#
# Fully standalone LAION dataset builder. This file has no dependency on the rest
# of this repo -- everything it needs from data/custom400m.py and
# models/clip_model.py is copied in below -- so it can be sent to (and run on) any
# other machine on its own, with nothing else from this project.
#
# Why this exists: RPI CCI's compute/login nodes proxy-block arbitrary external
# sites (see docs.cci.rpi.edu/landingpads/Proxy) -- only a whitelist of package
# repositories is reachable. LAION's image URLs point at essentially the entire
# open web, so downloading LAION cannot happen on the cluster itself. Run this on
# a machine with normal internet access instead, then scp/rsync the resulting
# *.jsonl.gz files to the cluster's LAION_LOCAL_DIR (staging through a landing pad
# first, per CCI's workflow -- from there it's visible to compute nodes over the
# shared filesystem).
#
# Output format is byte-for-byte what data/custom400m.py's LAIONDataset expects to
# read on the cluster side: gzip-compressed JSON-lines, one
# {"image": base64 JPEG, "tokens": [...]} record per line, images resized/center-
# cropped to 256x256 JPEG (quality 85), captions pre-tokenized with the CLIP
# tokenizer -- so training never has to redo either step, and the cluster-side
# code doesn't need to change at all to consume this.
#
# Setup (once, in a fresh venv/conda env on the machine you'll run this on):
#   pip install torch transformers datasets requests pillow
#
# Usage:
#   python populate_laion_dataset.py --token YOUR_HF_TOKEN --data-dir ./laion_data
#   python populate_laion_dataset.py --token YOUR_HF_TOKEN --data-dir ./laion_data --split val
#   python populate_laion_dataset.py --data-dir ./laion_data --status   # no token needed
#   python populate_laion_dataset.py --data-dir ./laion_data --zip-only # re-zip existing data
#
# Safe to Ctrl-C and re-run: it resumes from exactly where it left off (a small
# ".consumed" sidecar tracks how far into the stream it's gotten), and running it
# again after completion is a fast no-op.
#
# Once all requested splits finish, the whole data-dir is zipped into a single
# <data-dir>.zip alongside it (pass --no-zip to skip this) -- one file to scp
# instead of several, and it compresses further on top of the per-image JPEG/gzip
# compression already in the files. Unzip it into LAION_LOCAL_DIR on the cluster
# side; the *.jsonl.gz and *.done files just need to end up directly inside it.

import argparse
import base64
import concurrent.futures
import gzip
import io
import json
import os
import random
import shutil
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import requests
from langdetect import DetectorFactory, LangDetectException, detect
from PIL import Image
from datasets import load_dataset
from transformers import CLIPTokenizer

# ============================================================================
# Quality-filter thresholds -- tune these here rather than hunting through
# function signatures. Applied in _passes_prefilters (before download, using
# the dataset's own metadata) and _image_is_valid (after download, checking
# the actual decoded image).
# ============================================================================
FILTER_THRESHOLDS = {
    "min_similarity": 0.25,       # CLIP text/image cosine similarity (dataset's `similarity` field)
    "min_image_size": 200,       # shortest side, in pixels -- checked both pre-download
                                  # (against declared original_width/original_height) and
                                  # post-download (against the actual decoded image)
    "max_aspect_ratio": 4.0,     # reject extreme aspect ratios (post-download only -- no
                                  # dimension metadata beyond width/height to prefilter on)
    "min_caption_tokens": 5,     # untruncated CLIP-tokenized caption length, lower bound
    "max_caption_tokens": 100,   # untruncated CLIP-tokenized caption length, upper bound
}

# ============================================================================
# CLIP tokenizer -- copied from models/clip_model.py (only the piece this script
# needs; the actual encoder model classes live only in the main repo). The
# local-cache-under-assets/ logic is copied too -- see the comment there.
# ============================================================================
MAXSEQLENGTH = 77
_CLIP_TOKENIZER_NAME = "openai/clip-vit-base-patch32"
_CLIP_TOKENIZER_LOCAL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "clip_tokenizer"
)

def _load_clip_tokenizer():
    if os.path.isdir(_CLIP_TOKENIZER_LOCAL_DIR):
        return CLIPTokenizer.from_pretrained(_CLIP_TOKENIZER_LOCAL_DIR)
    tok = CLIPTokenizer.from_pretrained(_CLIP_TOKENIZER_NAME)
    tok.save_pretrained(_CLIP_TOKENIZER_LOCAL_DIR)
    return tok

_tokenizer = _load_clip_tokenizer()

# Fixed seed: langdetect's detector is otherwise non-deterministic (internal
# randomized tie-breaking), which would make the same caption filter
# differently across runs.
DetectorFactory.seed = 0


def clip_tokenize(input_text):
    tokens = _tokenizer(input_text, padding="max_length", truncation=True,
                         max_length=MAXSEQLENGTH, return_tensors="pt")
    return tokens["input_ids"]


def _passes_prefilters(sample):
    """Cheap, metadata-only checks run before ever making an HTTP request.
    similarity/dimensions/caption are already present on every stream item, so
    rejecting on these costs nothing in bandwidth -- unlike the checks in
    _fetch_and_process_sample, which only run after a real download. Ordered
    cheapest/most-selective first so the pricier language check only runs on
    candidates that would otherwise be kept."""
    similarity = sample.get("similarity")
    if similarity is None or similarity < FILTER_THRESHOLDS["min_similarity"]:
        return False
    width, height = sample.get("original_width"), sample.get("original_height")
    if not width or not height or min(width, height) < FILTER_THRESHOLDS["min_image_size"]:
        return False
    caption = (sample.get("caption") or "").strip()
    if not caption:
        return False
    try:
        if detect(caption) != "en":
            return False
    except LangDetectException:
        return False
    token_count = len(_tokenizer(caption, truncation=False)["input_ids"])
    return (FILTER_THRESHOLDS["min_caption_tokens"] <= token_count
            <= FILTER_THRESHOLDS["max_caption_tokens"])


# ============================================================================
# LAION dataset builder -- copied from data/custom400m.py, trimmed to just what's
# needed to build the on-disk files (no torch Dataset/__getitem__ machinery here,
# since this script never trains -- it only ever writes the file).
# ============================================================================
LAION_IMAGE_SIZE = 256
LAION_JPEG_QUALITY = 85


def prepare_image_for_storage(pil_img, size=LAION_IMAGE_SIZE):
    """Resize (short side = size) then center-crop to (size, size)."""
    pil_img = pil_img.convert("RGB")
    w, h = pil_img.size
    scale = size / min(w, h)
    new_w, new_h = max(size, round(w * scale)), max(size, round(h * scale))
    pil_img = pil_img.resize((new_w, new_h), Image.BICUBIC)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    return pil_img.crop((left, top, left + size, top + size))


def encode_sample_to_record(pil_img, token_ids):
    """pre-cropped PIL image + pre-tokenized ids -> a JSON-serializable record."""
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=LAION_JPEG_QUALITY)
    return {
        "image": base64.b64encode(buf.getvalue()).decode("ascii"),
        "tokens": [int(t) for t in token_ids],
    }


def count_jsonl_gz_records(path):
    """Counts complete records in a gzip JSON-lines file without holding them
    all in memory at once (each record is a base64-encoded JPEG, so a full
    list scales memory with dataset size -- fine for small counts but OOMs
    once the file reaches hundreds of thousands of records). Tolerant of a
    truncated/corrupt trailing record (e.g. from a process killed mid-write):
    counts whatever complete records parsed successfully before the
    truncation instead of raising.

    A SIGKILL (e.g. an OOM kill) mid-write can leave worse than a clean
    truncation, though: an incomplete deflate block that the gzip/zlib layer
    itself can't parse (raises zlib.error), rather than a normal end-of-file.
    That's not just a truncated tail -- left as-is, it permanently blocks
    reading past that point in the file even after more good data is
    appended in later runs, since the decompressor can't skip over broken
    bytes to reach subsequent gzip members. When that happens, repair the
    file by rewriting it with just the good records first."""
    count = 0
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    json.loads(line)
                except json.JSONDecodeError:
                    break
                count += 1
    except (EOFError, OSError, zlib.error):
        count = _repair_gzip_tail(path)
    return count


def _repair_gzip_tail(path):
    """Rewrites `path` in place, dropping everything from the first
    unreadable byte onward. Streams record-by-record (not holding the whole
    file in memory) so this stays cheap even on a large dataset. Returns the
    number of records kept.

    Needs roughly as much free space as `path`'s current size during the
    rewrite (old + new copy coexist until the final swap). Cleans up the
    partial temp file on any failure -- including running out of disk space
    mid-write -- instead of leaving debris that makes the next attempt start
    with even less room than this one had."""
    tmp_path = path + ".repair"
    count = 0
    try:
        with gzip.open(path, "rt", encoding="utf-8") as src, \
             gzip.open(tmp_path, "wt", encoding="utf-8") as dst:
            try:
                for line in src:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        json.loads(stripped)
                    except json.JSONDecodeError:
                        break
                    dst.write(stripped + "\n")
                    count += 1
            except (EOFError, OSError, zlib.error):
                pass
        os.replace(tmp_path, path)
    except OSError as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if e.errno == 28:  # ENOSPC
            raise OSError(
                f"Repairing {path} ran out of disk space: it needs roughly as much "
                f"free space as the file's current size to rewrite it (old and new "
                f"copies coexist until the swap). Free up space or attach a larger "
                f"disk, then retry -- the .repair temp file has been cleaned up so "
                f"this won't compound on the next attempt."
            ) from e
        raise
    return count


def _image_is_valid(img):
    w, h = img.size
    return (min(w, h) >= FILTER_THRESHOLDS["min_image_size"]
            and max(w / h, h / w) <= FILTER_THRESHOLDS["max_aspect_ratio"])


@lru_cache(maxsize=None)
def _resolve_laion_hf_dataset(hf_token):
    # The expensive, network-resolving part of load_dataset() -- cached per-process
    # so building both train and val in one run shares a single resolution instead
    # of re-hitting the HF Hub API for each.
    return load_dataset("laion/relaion400m", split="train", streaming=True, token=hf_token)


def _build_hf_stream(split, hf_token, val_size, seed, shuffle_buffer, skip_after_shuffle=0,
                      shard_index=0, shard_count=1):
    """shard_index/shard_count: round-robin partition the (post-shuffle) stream across
    shard_count machines, each keeping every shard_count-th item starting at its own
    shard_index. This is deterministic and collision-free by construction -- unlike a
    manually chosen --start-offset gap between machines (the previous approach), no
    machine can ever catch up to another's territory no matter how fast it runs or how
    long it's been going, since every item belongs to exactly one shard from the start.

    skip_after_shuffle is in shard-relative units (== `consumed`, how many of THIS
    shard's own items have already been pulled in a prior run) -- translated below into
    the equivalent raw position in the underlying stream, then the round-robin filter
    resumes cleanly at shard-relative position 0."""
    hf_dataset = _resolve_laion_hf_dataset(hf_token)
    if split == "train":
        hf_dataset = hf_dataset.skip(val_size)
        hf_dataset = hf_dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)
    else:
        hf_dataset = hf_dataset.take(val_size)
    # Deterministic given the same seed/val_size/shuffle_buffer (and shard_index/
    # shard_count), so resuming lands exactly where a prior, interrupted run left off.
    raw_skip = shard_index + skip_after_shuffle * shard_count
    if raw_skip:
        hf_dataset = hf_dataset.skip(raw_skip)
    if shard_count > 1:
        hf_dataset = (item for i, item in enumerate(hf_dataset) if i % shard_count == 0)
    return hf_dataset


def _fetch_image_bytes(url, sample_timeout, hard_cap_multiplier=3):
    """Streams the response, enforcing a true wall-clock cap on the whole
    request. requests' own `timeout` only bounds the gap between bytes
    received, not total request duration -- a host that trickles in data just
    under that gap (deliberately or just badly congested) can occupy a worker
    thread indefinitely. Threads can't be forcibly killed once wedged like
    this, which permanently shrinks a fixed-size ThreadPoolExecutor's usable
    capacity over a long run, eventually stalling it entirely."""
    hard_cap = sample_timeout * hard_cap_multiplier
    start = time.monotonic()
    with requests.get(url, timeout=sample_timeout, stream=True) as response:
        if response.status_code != 200:
            raise ValueError(f"HTTP {response.status_code}")
        chunks = []
        for chunk in response.iter_content(chunk_size=65536):
            if time.monotonic() - start > hard_cap:
                raise TimeoutError(f"exceeded hard cap of {hard_cap:.0f}s total")
            chunks.append(chunk)
        return b"".join(chunks)


def _fetch_and_process_sample(sample, sample_timeout, max_retries):
    """Returns (record, failure_reason) -- exactly one of the two is None."""
    last_error = "unknown error"
    for attempt in range(max_retries):
        try:
            content = _fetch_image_bytes(sample["url"], sample_timeout)
            img = Image.open(io.BytesIO(content)).convert("RGB")

            if not _image_is_valid(img):
                return None, "image too small or bad aspect ratio"

            img = prepare_image_for_storage(img, size=LAION_IMAGE_SIZE)
            tokens = clip_tokenize(sample["caption"]).squeeze(0).tolist()
            return encode_sample_to_record(img, tokens), None
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            # Back off before retrying the same host -- immediate retries on a
            # struggling host just add to the request storm instead of giving it a
            # chance to recover.
            if attempt < max_retries - 1:
                time.sleep((2 ** attempt) + random.uniform(0, 1))
            continue
    return None, last_error


def _prefilter_and_fetch(sample, sample_timeout, max_retries):
    """Runs the prefilter check inside a worker thread instead of the single
    coordinator thread that pulls from the stream. On modest hardware (few
    vCPUs), the prefilters -- especially langdetect -- are real CPU work; once
    download concurrency stopped being the bottleneck, doing this check
    one-at-a-time on the main thread became the ceiling instead, capping
    throughput regardless of --workers. Spreading it across the worker pool
    lets multiple candidates get filtered concurrently."""
    if not _passes_prefilters(sample):
        return None, "prefiltered"
    return _fetch_and_process_sample(sample, sample_timeout, max_retries)


def download_laion_split(split, data_dir, hf_token, total_samples=200000, val_size=10000,
                          sample_timeout=10, max_retries=3,
                          seed=42, shuffle_buffer=10000, download_workers=16,
                          shard_index=0, shard_count=1):
    """Builds (or resumes/tops up) one split at data_dir/<split>.jsonl.gz. Returns
    the path written to. Safe to interrupt (Ctrl-C) and re-run.

    `target` (val_size for the val split, total_samples for train) bounds how
    much of the upstream stream to traverse, not how many records end up
    stored: most candidates are expected to be rejected by the similarity/
    size/language/caption-length prefilters before ever being downloaded, so
    the kept count is typically well under `target`.

    `shard_index`/`shard_count` (train split only -- forced to 0/1 for val
    below) split the stream round-robin across multiple machines: each shard
    deterministically owns every shard_count-th item, so give every machine
    the same shard_count and a distinct shard_index in [0, shard_count).
    Collision-free by construction, regardless of how far any one machine
    traverses or how long it runs -- unlike a manually chosen --start-offset
    gap (the previous approach here), which a fast/long-running machine could
    eventually catch up to. The resulting *.jsonl.gz files need no merging
    (same as before): they're simply disjoint slices of the same dataset,
    each independently valid to the tolerant multi-member gzip reader."""
    if split not in ("train", "val"):
        raise ValueError(f"Unknown split: {split}")
    if split == "val":
        # val is small and meant to be identical across every machine (so any
        # one shard's val.jsonl.gz is already the complete, canonical
        # validation set) -- sharding only makes sense for the effectively
        # unbounded train stream.
        shard_index, shard_count = 0, 1
    if not (0 <= shard_index < shard_count):
        raise ValueError(f"shard_index must be in [0, {shard_count}), got {shard_index}")

    os.makedirs(data_dir, exist_ok=True)
    local_path = os.path.join(data_dir, f"{split}.jsonl.gz")
    progress_path = local_path + ".consumed"
    target = val_size if split == "val" else total_samples

    records_count = count_jsonl_gz_records(local_path) if os.path.exists(local_path) else 0

    consumed = 0
    if os.path.exists(progress_path):
        try:
            with open(progress_path) as f:
                consumed = int(f.read().strip())
        except (OSError, ValueError):
            consumed = 0

    if consumed >= target:
        print(f"[LAION:{split}] Already traversed {consumed}/{target} stream items "
              f"({records_count} kept) at {local_path} -- nothing to do.")
        open(local_path + ".done", "w").close()
        return local_path

    print(f"[LAION:{split}] {'Resuming' if consumed else 'Starting'} download at "
          f"{local_path}: {consumed}/{target} stream items traversed, {records_count} "
          f"kept so far ({download_workers} concurrent fetches).", flush=True)

    failures = 0
    filtered_out = 0
    last_logged = records_count
    t0 = time.time()
    sample_iter = iter(_build_hf_stream(split, hf_token, val_size, seed, shuffle_buffer,
                                         skip_after_shuffle=consumed,
                                         shard_index=shard_index, shard_count=shard_count))
    if consumed:
        print(f"[LAION:{split}] Resuming past consumed={consumed} stream items -- the "
              f"underlying .skip() is lazy, so this cost lands on the *first* item "
              f"pulled below, not here.", flush=True)
    resume_t0 = time.time()
    first_item_pulled = False
    stream_wait_total = 0.0
    stream_wait_count = 0
    last_logged_traversed = consumed

    out_f = gzip.open(local_path, "at", encoding="utf-8")
    try:
        with ThreadPoolExecutor(max_workers=download_workers) as executor:
            in_flight = {}

            def submit_next():
                nonlocal first_item_pulled, stream_wait_total, stream_wait_count
                # Diagnostic: how long does pulling the next stream item itself
                # take? This call is unavoidably serialized in this one thread
                # regardless of where prefiltering/downloading happen, so if
                # it's slow, no amount of worker-pool restructuring downstream
                # can fix throughput -- worth knowing for certain rather than
                # guessing again.
                t_next_start = time.monotonic()
                sample = next(sample_iter, None)
                stream_wait_total += time.monotonic() - t_next_start
                stream_wait_count += 1
                if not first_item_pulled:
                    first_item_pulled = True
                    if consumed:
                        print(f"[LAION:{split}] First item after resume took "
                              f"{time.time() - resume_t0:.1f}s to arrive (skipped "
                              f"past consumed={consumed} items).", flush=True)
                if sample is None:
                    return False
                fut = executor.submit(_prefilter_and_fetch, sample,
                                       sample_timeout, max_retries)
                in_flight[fut] = sample
                return True

            # Prime the pipeline so all download_workers threads have work
            # immediately, instead of processing in lockstep batches.
            for _ in range(download_workers):
                if not submit_next():
                    break

            resolved_since_checkpoint = 0
            while in_flight and consumed < target:
                done, _ = concurrent.futures.wait(
                    in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    sample = in_flight.pop(future)
                    # Counted on completion, not submission: if the process dies
                    # with this item still in flight, consumed stays one short of
                    # the truth, so resuming re-fetches it instead of silently
                    # skipping past it -- a redundant refetch is safe, a silent
                    # gap in the dataset isn't.
                    consumed += 1
                    record, reason = future.result()
                    if record is not None:
                        out_f.write(json.dumps(record) + "\n")
                        records_count += 1
                        print(f"[LAION:{split}] OK   kept={records_count} traversed={consumed}/{target} "
                              f"(filtered {filtered_out}, failed {failures}) — {sample.get('url', '?')}",
                              flush=True)
                    elif reason == "prefiltered":
                        filtered_out += 1
                    else:
                        failures += 1
                        print(f"[LAION:{split}] FAIL kept={records_count} traversed={consumed}/{target} "
                              f"({reason}) (filtered {filtered_out}, failed {failures}) — {sample.get('url', '?')}",
                              flush=True)
                    resolved_since_checkpoint += 1
                    if consumed < target:
                        submit_next()
                if records_count - last_logged >= 1000:
                    last_logged = records_count
                    elapsed = time.time() - t0
                    print(f"[LAION:{split}] kept={records_count} traversed={consumed}/{target} "
                          f"(filtered {filtered_out}, failed {failures}) in {elapsed/60:.1f}m", flush=True)
                if consumed - last_logged_traversed >= 1000:
                    last_logged_traversed = consumed
                    avg_ms = (stream_wait_total / stream_wait_count * 1000) if stream_wait_count else 0
                    print(f"[LAION:{split}] Diagnostic: avg next(stream) latency "
                          f"= {avg_ms:.1f}ms over {stream_wait_count} calls so far.", flush=True)
                # Close and reopen roughly every download_workers-many resolved
                # fetches, same idea as before: on a fuse mount (e.g. blobfuse),
                # the backend upload happens on the FUSE close handoff, not on an
                # in-process buffer flush, so this file needs to actually be
                # closed periodically for anything to reach blob storage before
                # the whole (potentially multi-day) run ends. Reopening in append
                # mode starts a new gzip member, which the tolerant multi-member
                # reader (count_jsonl_gz_records) already handles.
                if resolved_since_checkpoint >= download_workers:
                    resolved_since_checkpoint = 0
                    out_f.close()
                    out_f = gzip.open(local_path, "at", encoding="utf-8")
                    with open(progress_path, "w") as f:
                        f.write(str(consumed))
    finally:
        out_f.close()
        with open(progress_path, "w") as f:
            f.write(str(consumed))

    if os.path.exists(progress_path):
        os.remove(progress_path)
    # Cheap completion marker: this is what train.py's DDP ranks poll for on the
    # cluster side to know the dataset is ready, without having to decompress and
    # parse a potentially 200k-line file to check.
    open(local_path + ".done", "w").close()
    print(f"[LAION:{split}] Done: kept {records_count}, traversed {consumed}/{target} "
          f"(filtered {filtered_out}, failed {failures}) -> {local_path}")
    return local_path


def report_status(data_dir, split, target):
    local_path = os.path.join(data_dir, f"{split}.jsonl.gz")
    progress_path = local_path + ".consumed"
    done = os.path.exists(local_path + ".done")
    count = count_jsonl_gz_records(local_path) if os.path.exists(local_path) else 0
    consumed = 0
    if os.path.exists(progress_path):
        try:
            with open(progress_path) as f:
                consumed = int(f.read().strip())
        except (OSError, ValueError):
            consumed = 0
    state = "DONE" if done else ("in progress" if (count or consumed) else "not started")
    print(f"[{split}] kept={count} traversed={consumed}/{target} ({state}) -> {local_path}")


def zip_dataset(data_dir, zip_path=None):
    """Zips the contents of data_dir into a single <data_dir>.zip (sibling to
    data_dir, not inside it) so the whole dataset is one file to scp. Returns the
    path to the created zip file.

    Repairs every *.jsonl.gz file first (drops a truncated/corrupt trailing
    gzip member, e.g. from a Spot eviction mid-write, or a snapshot taken
    while a download was still running) -- count_jsonl_gz_records does this
    automatically as a side effect of counting, same as --status, so this is
    the only step needed before transport; a separate --status pass first is
    no longer required. A no-op on an already-clean file."""
    for name in os.listdir(data_dir):
        if name.endswith(".jsonl.gz"):
            count_jsonl_gz_records(os.path.join(data_dir, name))

    if zip_path is None:
        zip_path = data_dir.rstrip("/\\") + ".zip"
    base_name = zip_path[:-4] if zip_path.endswith(".zip") else zip_path
    archive_path = shutil.make_archive(base_name, "zip", root_dir=data_dir)
    size_mb = os.path.getsize(archive_path) / (1024 * 1024)
    print(f"Compressed {data_dir} -> {archive_path} ({size_mb:.1f} MB)")
    return archive_path


def _print_transfer_instructions(local_path):
    print("\nTo move this onto the cluster (CCI requires staging through a landing "
          "pad first):")
    print(f"  scp {local_path} <netid>@<cci-landing-pad>:/gpfs/u/home/ZSIS/ZSISsrtk/scratch/laion/")
    print("(Or wherever LAION_LOCAL_DIR points on the cluster, if you've overridden it.)")
    if str(local_path).endswith(".zip"):
        print("Then on the cluster side, unzip directly into that directory, e.g.:")
        print("  cd /gpfs/u/home/ZSIS/ZSISsrtk/scratch/laion && unzip -o laion_data.zip")


def main():
    parser = argparse.ArgumentParser(
        description="Standalone LAION dataset builder -- run on a machine with "
                     "full internet access, then scp the output to the cluster."
    )
    parser.add_argument("--token", default=None,
                         help="Hugging Face API token (required unless --status)")
    parser.add_argument("--data-dir", default="./laion_data",
                         help="Output directory for train.jsonl.gz / val.jsonl.gz "
                              "(default: ./laion_data)")
    parser.add_argument("--total-samples", type=int, default=200000,
                         help="Number of raw training stream items to traverse, NOT the "
                              "number kept -- most candidates are rejected by the "
                              "similarity/size/language/caption-length prefilters before "
                              "ever being downloaded, so the kept count will be well under "
                              "this (default: 200000)")
    parser.add_argument("--val-size", type=int, default=10000,
                         help="Same, but for the validation split's raw stream traversal "
                              "budget (default: 10000)")
    parser.add_argument("--workers", type=int, default=256,
                         help="Concurrent image fetches (default: 16). No shared "
                              "cluster proxy to worry about here -- limited mainly "
                              "by your own bandwidth.")
    parser.add_argument("--split", choices=["train", "val", "both"], default="both",
                         help="Which split(s) to build (default: both)")
    parser.add_argument("--status", action="store_true",
                         help="Report current progress and exit without downloading anything.")
    parser.add_argument("--no-zip", action="store_true",
                         help="Skip compressing data-dir into a .zip after downloading.")
    parser.add_argument("--zip-only", action="store_true",
                         help="Just (re-)zip an already-built data-dir and exit -- no "
                              "token needed, nothing downloaded.")
    parser.add_argument("--shard-index", type=int, default=0,
                         help="Train split only. This machine's shard index (0-based) "
                              "out of --shard-count total shards. Each shard "
                              "deterministically gets every --shard-count-th item of "
                              "the shuffled stream, so multiple machines never collide "
                              "regardless of how far any one of them traverses or how "
                              "long it runs -- unlike a manually chosen --start-offset "
                              "gap, which a fast/long-running machine could eventually "
                              "catch up to. Give every machine the same --shard-count "
                              "and a distinct --shard-index (default: 0).")
    parser.add_argument("--shard-count", type=int, default=1,
                         help="Train split only. Total number of shards splitting the "
                              "stream across machines (default: 1 -- no sharding, this "
                              "machine gets the whole stream).")
    args = parser.parse_args()

    if not (0 <= args.shard_index < args.shard_count):
        parser.error(f"--shard-index must be in [0, {args.shard_count}) given "
                      f"--shard-count {args.shard_count}")

    splits = ["train", "val"] if args.split == "both" else [args.split]
    targets = {"train": args.total_samples, "val": args.val_size}

    if args.status:
        for split in splits:
            report_status(args.data_dir, split, targets[split])
        return

    if args.zip_only:
        if not os.path.isdir(args.data_dir):
            parser.error(f"--zip-only given but {args.data_dir} doesn't exist.")
        _print_transfer_instructions(zip_dataset(args.data_dir))
        return

    if not args.token:
        parser.error("--token is required unless --status or --zip-only is given")

    print(f"Building LAION dataset at {args.data_dir} "
          f"(traverse: train={args.total_samples}, val={args.val_size}, workers={args.workers})")
    ft = FILTER_THRESHOLDS
    print(f"Prefilters: similarity>={ft['min_similarity']}, "
          f"shortest-side>={ft['min_image_size']}px, "
          f"caption tokens in [{ft['min_caption_tokens']},{ft['max_caption_tokens']}], "
          "English only -- most raw candidates will be rejected before download, kept "
          "count will be well under the traverse targets above.")

    for split in splits:
        download_laion_split(
            split=split,
            data_dir=args.data_dir,
            hf_token=args.token,
            total_samples=args.total_samples,
            val_size=args.val_size,
            download_workers=args.workers,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
        )

    print("\nAll requested splits complete.")
    if args.no_zip:
        _print_transfer_instructions(os.path.join(args.data_dir, "*.jsonl.gz"))
    else:
        _print_transfer_instructions(zip_dataset(args.data_dir))


if __name__ == "__main__":
    main()
