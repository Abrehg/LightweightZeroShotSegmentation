# populate_segmentation_dataset.py
#
# Fully standalone SA-1B / SA-V dataset builder + captioner. This file has no
# dependency on the rest of this repo -- everything it needs from
# data/segmentation.py, data/custom400m.py, and models/clip_model.py is copied in
# below -- so it can be sent to (and run on) any other machine on its own, with
# nothing else from this project. See populate_laion_dataset.py for the LAION
# equivalent of this same pattern.
#
# Unlike LAION, SA-1B/SA-V aren't fetched from arbitrary URLs scattered across the
# web -- they're a fixed number of large tar/tar.gz shards served from pre-signed
# URLs that Meta hands out per-request and that expire after a while. That's why
# download links are supplied at runtime via a plain text file (one URL per line,
# '#'-prefixed lines ignored) rather than baked into the script: generate a fresh
# links file from Meta's SA-1B/SA-V download portal right before you run this.
#
# What one run does, in order:
#   1. Download+process: for each URL in --sa1b-links-file / --sav-links-file not
#      already marked processed, stream the tar down, extract its images/frames +
#      masks (downscaled, JPEG/PNG-encoded, same as data/segmentation.py), append
#      the resulting records to a running pool, delete the raw tar (unless
#      --keep-raw-tars), and mark the URL done so a later run won't redo it.
#   2. Split: reshuffle the *entire* accumulated pool (deterministic seed) into
#      train.json.gz / val.json.gz -- same on-disk spec data/segmentation.py
#      produces, so the cluster-side training code needs zero changes to read it.
#      Note: because this reshuffles the whole pool every run, which records land
#      in train vs val can shift as new tars get added across runs. Caption state
#      travels with each record regardless of which split it ends up in.
#   3. Caption, two-pass (same model as data/precomputeCaptions.py):
#        a) Tokenize: any caption slot holding raw text (written by a *previous*
#           run) is tokenized and the text deleted.
#        b) Generate: any caption slot still empty gets 4 new raw-text captions
#           (one per persona) from the InstructBLIP captioning model, left as
#           plain text for you to review.
#      So: run once -> new captions appear as reviewable text. Review/edit that
#      text at your leisure. Run again (even with no new links) -> that text gets
#      tokenized and replaced with token ids; anything added meanwhile gets its
#      own fresh text captions, ready to be tokenized on the run after that.
#
# Captioning uses Salesforce/instructblip-flan-t5-xl, a multi-billion-parameter
# model -- a GPU is strongly recommended (--device cuda). Use --skip-captions to
# build the raw dataset without running it at all.
#
# Setup (once, in a fresh venv/conda env -- needs Python 3.9+): copy this file
# together with requirements-segmentation.txt, then:
#   pip install -r requirements-segmentation.txt
#
# Usage:
#   python populate_segmentation_dataset.py --sa1b-links-file sa1b_links.txt \
#       --sav-links-file sav_links.txt --data-dir ./seg_data
#   python populate_segmentation_dataset.py --data-dir ./seg_data --status
#   python populate_segmentation_dataset.py --data-dir ./seg_data --zip-only
#
# Safe to Ctrl-C and re-run: already-processed URLs and already-written records
# aren't redone (partial progress on whichever single tar was mid-download/mid-
# process when interrupted is discarded and retried from scratch next run).

import argparse
import base64
import concurrent.futures
import gzip
import io
import json
import os
import random
import re
import shutil
import tarfile
import tempfile
import time
import zlib

import numpy as np
import requests
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from pycocotools import mask as coco_mask
from torchvision import transforms
from transformers import CLIPTokenizer

# ============================================================================
# CLIP tokenizer -- copied from models/clip_model.py (only the piece this script
# needs; the actual encoder model classes live only in the main repo).
# ============================================================================
MAXSEQLENGTH = 77
_tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")


def clip_tokenize(input_text):
    tokens = _tokenizer(input_text, padding="max_length", truncation=True,
                         max_length=MAXSEQLENGTH, return_tensors="pt")
    return tokens["input_ids"]


# ============================================================================
# gzip JSON (array) helpers -- copied from data/custom400m.py. This is the format
# data/segmentation.py's SegmentationDataset actually reads (train.json.gz /
# val.json.gz), unlike LAION's newer JSON-lines format -- kept as-is here so the
# cluster-side code needs no changes at all to consume this script's output.
# ============================================================================
def write_json_gz(path, records):
    """Write records as a gzip JSON array, atomically (write to tmp, then rename)."""
    tmp_path = path + f".tmp{os.getpid()}"
    with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
        json.dump(records, f)
    os.replace(tmp_path, path)


def read_json_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def append_jsonl_gz(path, record):
    """Appends one record as a line to a gzip JSON-lines file -- used only for this
    script's own internal pool (see module docstring), not the final train/val
    output, so an interrupted run loses at most the one record in flight."""
    with gzip.open(path, "at", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def read_jsonl_gz(path):
    """Tolerant of a truncated/corrupt trailing record (e.g. from a process killed
    mid-write): returns whatever complete records parsed successfully.

    A SIGKILL (e.g. an OOM kill) mid-append can leave worse than a clean
    truncation, though: an incomplete deflate block that the gzip/zlib layer
    itself can't parse (raises zlib.error) rather than a normal end-of-file.
    Left as-is, that permanently blocks reading past that point even after
    more good data is appended in later runs, since the decompressor can't
    skip over broken bytes to reach subsequent gzip members -- so repair the
    file (drop the unreadable tail) when this happens, then re-read the now-
    clean file normally."""
    records = []
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    break
    except (EOFError, OSError, zlib.error):
        _repair_jsonl_gz_tail(path)
        return read_jsonl_gz(path)
    return records


def _repair_jsonl_gz_tail(path):
    """Rewrites `path` in place, dropping everything from the first unreadable
    byte onward. Streams line-by-line rather than holding a growing list in
    memory -- records here can carry multiple base64 masks or many video
    frames, so this stays cheap even on a large pool."""
    tmp_path = path + ".repair"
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
        except (EOFError, OSError, zlib.error):
            pass
    os.replace(tmp_path, path)


def count_jsonl_gz_records(path):
    """Counts complete records in a gzip JSON-lines file without holding them
    all in memory at once -- used for status reporting, where only the count
    is needed, not the full (potentially large) record list."""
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
        _repair_jsonl_gz_tail(path)
        return count_jsonl_gz_records(path)
    return count


# ============================================================================
# SA-1B / SA-V processing -- copied from data/segmentation.py.
# ============================================================================
SEG_DOWNSCALE_FACTOR = 4
SEG_JPEG_QUALITY = 85
SEG_MASK_AREA_THRESHOLD = 0.05


def is_caption_tokenized(entry):
    return isinstance(entry, list) and len(entry) > 0 and isinstance(entry[0], list)


def is_caption_raw(entry):
    return isinstance(entry, list) and len(entry) > 0 and isinstance(entry[0], str)


def _downscale_image(pil_img, factor):
    w, h = pil_img.size
    new_w, new_h = max(1, round(w / factor)), max(1, round(h / factor))
    return pil_img.resize((new_w, new_h), Image.BILINEAR)


def _downscale_mask(mask_bool, factor):
    h, w = mask_bool.shape
    new_w, new_h = max(1, round(w / factor)), max(1, round(h / factor))
    pil = Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L")
    return pil.resize((new_w, new_h), Image.NEAREST)


def _encode_image_b64(pil_img, quality):
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_mask_b64(pil_mask_L):
    arr = np.array(pil_mask_L)
    bin_img = Image.fromarray(((arr > 127).astype(np.uint8) * 255), mode="L")
    buf = io.BytesIO()
    bin_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_seg_image(b64str):
    """base64 JPEG -> uint8 CHW tensor. No network access."""
    img = Image.open(io.BytesIO(base64.b64decode(b64str))).convert("RGB")
    return transforms.PILToTensor()(img)


def decode_seg_mask(b64str):
    """base64 PNG -> uint8 HxW binary (0/1) tensor. No network access."""
    m = Image.open(io.BytesIO(base64.b64decode(b64str))).convert("L")
    arr = (np.array(m) > 127).astype(np.uint8)
    return torch.from_numpy(arr)


def _rank_and_filter_masks(items, min_area_fraction):
    """items: [(key, bool HxW ndarray), ...] -> same, filtered to
    area/total > min_area_fraction and sorted by area descending (variable count)."""
    kept = []
    for key, mask in items:
        total = mask.shape[0] * mask.shape[1]
        area = float(mask.sum())
        if total > 0 and area / total > min_area_fraction:
            kept.append((key, mask, area))
    kept.sort(key=lambda t: t[2], reverse=True)
    return [(key, mask) for key, mask, _ in kept]


def _open_tar(path):
    mode = "r:gz" if path.endswith((".tar.gz", ".tgz")) else "r:"
    return tarfile.open(path, mode)


def _process_sa1b_tar(tar_path, downscale_factor, jpeg_quality, min_area_fraction):
    """SA-1B: flat sa_N.jpg / sa_N.json pairs, COCO-RLE masks, one record per image."""
    try:
        tar = _open_tar(tar_path)
    except Exception:
        return
    with tar:
        members = tar.getmembers()
        json_members = [m for m in members if m.name.endswith(".json") and m.isfile()]

        for jm in json_members:
            try:
                data = json.load(tar.extractfile(jm))
                image_name = data["image"]["file_name"]
                image_member = next(
                    (m for m in members if m.isfile() and os.path.basename(m.name) == image_name),
                    None,
                )
                if image_member is None:
                    continue

                mask_items = []
                for ann_idx, ann in enumerate(data.get("annotations", [])):
                    try:
                        rle = {"counts": ann["segmentation"]["counts"], "size": ann["segmentation"]["size"]}
                        mask_items.append((ann_idx, coco_mask.decode(rle).astype(bool)))
                    except Exception:
                        continue
                kept = _rank_and_filter_masks(mask_items, min_area_fraction)
                if not kept:
                    continue

                pil_img = Image.open(tar.extractfile(image_member)).convert("RGB")
                small_img = _downscale_image(pil_img, downscale_factor)

                yield {
                    "type": "image",
                    "image": _encode_image_b64(small_img, jpeg_quality),
                    "masks": [_encode_mask_b64(_downscale_mask(m, downscale_factor)) for _, m in kept],
                    "captions": [None] * len(kept),
                }
            except Exception:
                continue


def _find_subdir(root, name):
    for dirpath, dirnames, _ in os.walk(root):
        if name in dirnames:
            return os.path.join(dirpath, name)
    return None


def _find_frame_jpg(jpeg_dir, frame_num):
    for width in (5, 6, 4, 7):
        for ext in (".jpg", ".jpeg"):
            candidate = os.path.join(jpeg_dir, f"{frame_num:0{width}d}{ext}")
            if os.path.exists(candidate):
                return candidate
    return None


def _process_sav_video(jpeg_dir, annot_dir, downscale_factor, jpeg_quality, min_area_fraction):
    object_ids = sorted(
        d for d in os.listdir(annot_dir) if os.path.isdir(os.path.join(annot_dir, d))
    )
    if not object_ids:
        return None

    frame_to_masks = {}
    for object_id in object_ids:
        obj_dir = os.path.join(annot_dir, object_id)
        for fname in os.listdir(obj_dir):
            if not fname.lower().endswith(".png"):
                continue
            try:
                frame_num = int(os.path.splitext(fname)[0])
            except ValueError:
                continue
            frame_to_masks.setdefault(frame_num, {})[object_id] = os.path.join(obj_dir, fname)

    if not frame_to_masks:
        return None

    frames_out = []
    object_first_seen = {}

    for frame_num in sorted(frame_to_masks.keys()):
        jpg_path = _find_frame_jpg(jpeg_dir, frame_num)
        if jpg_path is None:
            continue

        mask_items = []
        for object_id, mask_path in frame_to_masks[frame_num].items():
            mask_bool = np.array(Image.open(mask_path).convert("L")) > 127
            if mask_bool.any():
                mask_items.append((object_id, mask_bool))
        kept = _rank_and_filter_masks(mask_items, min_area_fraction)
        if not kept:
            continue

        pil_frame = Image.open(jpg_path).convert("RGB")
        small_frame = _downscale_image(pil_frame, downscale_factor)

        frame_out_idx = len(frames_out)
        frames_out.append({
            "image": _encode_image_b64(small_frame, jpeg_quality),
            "masks": [
                {"object_id": oid, "mask": _encode_mask_b64(_downscale_mask(m, downscale_factor))}
                for oid, m in kept
            ],
        })
        for oid, _ in kept:
            if oid not in object_first_seen:
                object_first_seen[oid] = frame_out_idx

    if not frames_out or not object_first_seen:
        return None

    objects = [
        {"object_id": oid, "rep_frame_idx": rep_idx, "captions": None}
        for oid, rep_idx in object_first_seen.items()
    ]
    return {"type": "video", "frames": frames_out, "objects": objects}


def _process_sav_tar(tar_path, downscale_factor, jpeg_quality, min_area_fraction):
    """SA-V: JPEGImages_24fps/<video_id>/<frame>.jpg (every frame) +
    Annotations_6fps/<video_id>/<object_id>/<frame>.png (one subfolder per tracked
    object). One record per video."""
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            tar = _open_tar(tar_path)
        except Exception:
            return
        with tar:
            tar.extractall(tmpdir)

        jpeg_root = _find_subdir(tmpdir, "JPEGImages_24fps")
        annot_root = _find_subdir(tmpdir, "Annotations_6fps")
        if jpeg_root is None or annot_root is None:
            return

        for video_id in sorted(os.listdir(jpeg_root)):
            video_jpeg_dir = os.path.join(jpeg_root, video_id)
            video_annot_dir = os.path.join(annot_root, video_id)
            if not os.path.isdir(video_jpeg_dir) or not os.path.isdir(video_annot_dir):
                continue
            try:
                record = _process_sav_video(
                    video_jpeg_dir, video_annot_dir,
                    downscale_factor, jpeg_quality, min_area_fraction,
                )
                if record is not None:
                    yield record
            except Exception:
                continue


# ============================================================================
# Captioning -- copied from data/segmentation.py (CaptionGenerator) and
# data/precomputeCaptions.py (two-pass tokenize/generate logic).
# ============================================================================
NUM_PERSONAS = 4


class CaptionGenerator:
    def __init__(self, device=None):
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        attn_implementation = "flash_attention_2" if self.device == "cuda" else "eager"
        self.compute_dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        from transformers import InstructBlipProcessor, InstructBlipForConditionalGeneration

        self.processor = InstructBlipProcessor.from_pretrained(
            "Salesforce/instructblip-flan-t5-xl", use_fast=False
        )
        self.model = InstructBlipForConditionalGeneration.from_pretrained(
            "Salesforce/instructblip-flan-t5-xl",
            dtype=self.compute_dtype,
            attn_implementation=attn_implementation,
        ).to(self.device).eval()

    def _post_process_caption(self, caption):
        prefixes = [
            "a photo of", "a close-up of", "it's a photo of", "the image shows",
            "the image depicts", "the image features", "the picture shows", "in this image,",
            "this image shows", "this is a photo of", "this is a picture of",
            "the subject of the image is", "the main subject of this image is",
        ]
        normalized_caption = caption.lower()
        for prefix in prefixes:
            if normalized_caption.startswith(prefix):
                caption = caption[len(prefix):].lstrip()
                break

        background_pattern = r"\s*(on|in|with|against|in front of)\s+(a|the)\s+black\s+(background|surface|area)\b"
        caption = re.sub(background_pattern, "", caption, flags=re.IGNORECASE)

        sentences = caption.split(".")
        cleaned_sentences = []
        for sentence in sentences:
            if "background is black" not in sentence.lower() and sentence.strip():
                cleaned_sentences.append(sentence)
        caption = ". ".join(cleaned_sentences)

        return caption.strip(" .,")

    def generate_all_captions(self, image, mask, index):
        image_pil = TF.to_pil_image(image)
        mask_pil = TF.to_pil_image(mask.float())
        bbox = mask_pil.getbbox()
        if not bbox:
            return "object"
        image_rgba = image_pil.convert("RGBA")
        cropped_image_rgba = image_rgba.crop(bbox)
        cropped_mask = mask_pil.crop(bbox)
        cropped_image_rgba.putalpha(cropped_mask)

        background = Image.new("RGB", cropped_image_rgba.size, (0, 0, 0))
        background.paste(cropped_image_rgba, mask=cropped_image_rgba.split()[3])
        final_masked_image_rgb = background

        with torch.no_grad():
            if index == 0:
                prompt = "Describe the subject of the image using a short, descriptive search query."
            elif index == 1:
                prompt = "A simple description of the subject, including its main color and what it is doing."
            elif index == 2:
                prompt = "Write a brief, one-sentence caption for this image."
            elif index == 3:
                prompt = "A factual label for the subject in the image."
            else:
                return "invalid_persona_index"

            inputs = self.processor(
                images=final_masked_image_rgb, text=prompt, return_tensors="pt"
            ).to(self.device, self.compute_dtype)
            outputs = self.model.generate(
                **inputs, max_length=75, min_length=1, num_beams=3, repetition_penalty=1.5
            )
            caption = self.processor.batch_decode(outputs, skip_special_tokens=True)[0].strip()
            return self._post_process_caption(caption)


def _tokenize_entry(text_entry):
    return [clip_tokenize(text).squeeze(0).tolist() for text in text_entry]


def _iter_caption_slots(records):
    """Yields (get_media, current_captions, set_captions) for every mask (image
    records) / tracked object (video records) in the dataset."""
    for rec in records:
        if rec["type"] == "image":
            for i in range(len(rec["masks"])):
                def get_media(rec=rec, i=i):
                    return decode_seg_image(rec["image"]), decode_seg_mask(rec["masks"][i])

                def set_captions(value, rec=rec, i=i):
                    rec["captions"][i] = value

                yield get_media, rec["captions"][i], set_captions
        else:
            for obj in rec["objects"]:
                def get_media(rec=rec, obj=obj):
                    frame = rec["frames"][obj["rep_frame_idx"]]
                    image = decode_seg_image(frame["image"])
                    mask_b64 = next(m["mask"] for m in frame["masks"] if m["object_id"] == obj["object_id"])
                    return image, decode_seg_mask(mask_b64)

                def set_captions(value, obj=obj):
                    obj["captions"] = value

                yield get_media, obj["captions"], set_captions


def process_captions_for_file(path, caption_generator_holder, device):
    if not os.path.exists(path):
        print(f"  {path} not found, skipping.")
        return

    records = read_json_gz(path)
    tokenized_count, generated_count = 0, 0

    # Pass 2 (of the *previous* run's output): tokenize any raw text, delete it.
    for _, captions, set_captions in _iter_caption_slots(records):
        if is_caption_raw(captions):
            set_captions(_tokenize_entry(captions))
            tokenized_count += 1

    # Pass 1 (of *this* run): generate captions for anything still empty.
    for get_media, captions, set_captions in _iter_caption_slots(records):
        if captions is not None:
            continue
        if caption_generator_holder[0] is None:
            print(f"  Loading InstructBLIP captioning model on {device}...")
            caption_generator_holder[0] = CaptionGenerator(device=device)
        caption_generator = caption_generator_holder[0]

        image, mask = get_media()
        captions_out = [caption_generator.generate_all_captions(image, mask, p) for p in range(NUM_PERSONAS)]
        set_captions(captions_out)
        generated_count += 1
        if generated_count % 100 == 0:
            print(f"  {os.path.basename(path)}: {generated_count} new caption sets generated...", flush=True)

    if tokenized_count or generated_count:
        write_json_gz(path, records)
    print(f"  {os.path.basename(path)}: tokenized {tokenized_count} previous entries, "
          f"generated {generated_count} new caption sets.")


# ============================================================================
# Download + orchestration (new -- not in the main repo, since the cluster never
# downloads these tars itself; you always transfer them in already-built).
# ============================================================================
def _read_links_file(path):
    if not path:
        return []
    with open(path) as f:
        return [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]


def _load_processed_urls(sidecar_path):
    if not os.path.exists(sidecar_path):
        return set()
    with open(sidecar_path) as f:
        return {line.strip() for line in f if line.strip()}


def _mark_url_processed(sidecar_path, url):
    with open(sidecar_path, "a") as f:
        f.write(url + "\n")


def _download_file(url, dest_path, chunk_size=1024 * 1024, timeout=60, max_retries=3):
    """Streams url to dest_path with periodic progress printouts. Returns True on
    success. Retries the whole download from scratch on failure (rather than
    attempting HTTP range resume) -- simpler, and a single tar is small relative
    to the whole dataset, so redoing one on failure is cheap enough."""
    for attempt in range(max_retries):
        try:
            with requests.get(url, stream=True, timeout=timeout) as response:
                response.raise_for_status()
                total = int(response.headers.get("content-length", 0))
                downloaded = 0
                last_logged_mb = 0
                t0 = time.time()
                with open(dest_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        downloaded_mb = downloaded // (1024 * 1024)
                        if downloaded_mb - last_logged_mb >= 100:
                            last_logged_mb = downloaded_mb
                            elapsed = max(time.time() - t0, 1e-6)
                            speed = downloaded / elapsed / (1024 * 1024)
                            if total:
                                print(f"    {downloaded_mb} MB / {total // (1024*1024)} MB "
                                      f"({speed:.1f} MB/s)", flush=True)
                            else:
                                print(f"    {downloaded_mb} MB downloaded ({speed:.1f} MB/s)", flush=True)
            return True
        except Exception as e:
            print(f"    Download attempt {attempt+1}/{max_retries} failed: "
                  f"{type(e).__name__}: {e}", flush=True)
            if os.path.exists(dest_path):
                os.remove(dest_path)
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
    return False


def _download_and_process_links(dataset_name, links, data_dir, pool_path, processed_path,
                                 process_fn, downscale_factor, jpeg_quality, mask_area_threshold,
                                 keep_raw_tars, download_workers=3):
    already_done = _load_processed_urls(processed_path)
    todo = [u for u in links if u not in already_done]
    if not todo:
        print(f"[{dataset_name}] All {len(links)} link(s) already processed.")
        return

    raw_dir = os.path.join(data_dir, "raw_tars") if keep_raw_tars else tempfile.gettempdir()
    if keep_raw_tars:
        os.makedirs(raw_dir, exist_ok=True)

    def dest_path_for(i, url):
        basename = os.path.basename(url.split("?")[0]) or f"{dataset_name}_{i}.tar"
        return os.path.join(raw_dir, basename) if keep_raw_tars else os.path.join(
            tempfile.gettempdir(), f"_dl_{os.getpid()}_{basename}"
        )

    print(f"[{dataset_name}] {len(todo)}/{len(links)} link(s) to download and process "
          f"({download_workers} concurrent downloads prefetched ahead of processing).")

    # Downloads for upcoming tars run concurrently in the background (bounded by
    # download_workers) while the current one is processed -- processing (tar
    # extraction, image/mask decoding, SA-V's full extractall to a temp dir) stays
    # sequential rather than also parallelized, since it's CPU/disk heavy and
    # running several at once would contend for both. Only the network fetch
    # itself overlaps with processing.
    with concurrent.futures.ThreadPoolExecutor(max_workers=download_workers) as executor:
        futures = {i: executor.submit(_download_file, url, dest_path_for(i, url))
                   for i, url in enumerate(todo)}

        for i, url in enumerate(todo):
            dest_path = dest_path_for(i, url)
            print(f"[{dataset_name}] ({i+1}/{len(todo)}) {url}", flush=True)
            if not futures[i].result():
                print(f"[{dataset_name}] Giving up on {url} for this run -- will retry next run.")
                continue

            basename = os.path.basename(dest_path)
            print(f"[{dataset_name}] Processing {basename}...", flush=True)
            count = 0
            for record in process_fn(dest_path, downscale_factor, jpeg_quality, mask_area_threshold):
                append_jsonl_gz(pool_path, record)
                count += 1
            print(f"[{dataset_name}] {basename}: {count} sample(s) added to pool.", flush=True)

            if not keep_raw_tars and os.path.exists(dest_path):
                os.remove(dest_path)
            _mark_url_processed(processed_path, url)


def rebuild_split(data_dir, val_size, seed=42):
    """Reshuffles the entire accumulated pool into train.json.gz / val.json.gz --
    same on-disk spec as data/segmentation.py's SegmentationDataset._build_all."""
    pool_path = os.path.join(data_dir, "pool.jsonl.gz")
    combined = read_jsonl_gz(pool_path) if os.path.exists(pool_path) else []
    if not combined:
        print("Pool is empty -- nothing to split yet. Provide --sa1b-links-file "
              "and/or --sav-links-file to build it first.")
        return

    rng = random.Random(seed)
    rng.shuffle(combined)

    val_count = min(val_size, len(combined) - 1) if len(combined) > 1 else 0
    val_records = combined[:val_count]
    train_records = combined[val_count:]

    write_json_gz(os.path.join(data_dir, "train.json.gz"), train_records)
    write_json_gz(os.path.join(data_dir, "val.json.gz"), val_records)
    print(f"Split pool of {len(combined)} samples -> {len(train_records)} train / "
          f"{len(val_records)} val.")


def zip_dataset(data_dir, zip_path=None):
    """Zips the contents of data_dir into a single <data_dir>.zip (sibling to
    data_dir, not inside it) so the whole dataset is one file to scp."""
    if zip_path is None:
        zip_path = data_dir.rstrip("/\\") + ".zip"
    base_name = zip_path[:-4] if zip_path.endswith(".zip") else zip_path
    archive_path = shutil.make_archive(base_name, "zip", root_dir=data_dir)
    size_mb = os.path.getsize(archive_path) / (1024 * 1024)
    print(f"Compressed {data_dir} -> {archive_path} ({size_mb:.1f} MB)")
    return archive_path


def report_status(data_dir):
    pool_path = os.path.join(data_dir, "pool.jsonl.gz")
    pool_count = count_jsonl_gz_records(pool_path) if os.path.exists(pool_path) else 0
    print(f"Pool: {pool_count} sample(s) at {pool_path}")
    for split in ("train", "val"):
        path = os.path.join(data_dir, f"{split}.json.gz")
        if not os.path.exists(path):
            print(f"[{split}] not built yet")
            continue
        records = read_json_gz(path)
        total_slots, raw, tokenized, empty = 0, 0, 0, 0
        for _, captions, _ in _iter_caption_slots(records):
            total_slots += 1
            if is_caption_raw(captions):
                raw += 1
            elif is_caption_tokenized(captions):
                tokenized += 1
            else:
                empty += 1
        print(f"[{split}] {len(records)} sample(s), {total_slots} caption slot(s): "
              f"{tokenized} tokenized, {raw} raw text (awaiting review), {empty} not yet generated")


def _print_transfer_instructions(local_path):
    print("\nTo move this onto the cluster (CCI requires staging through a landing "
          "pad first):")
    print(f"  scp {local_path} <netid>@<cci-landing-pad>:/gpfs/u/home/ZSIS/ZSISsrtk/scratch/segmentation/")
    print("(Or wherever SEG_LOCAL_DIR points on the cluster, if you've overridden it.)")
    if str(local_path).endswith(".zip"):
        print("Then on the cluster side, unzip directly into that directory, e.g.:")
        print("  cd /gpfs/u/home/ZSIS/ZSISsrtk/scratch/segmentation && unzip -o seg_data.zip")


def main():
    parser = argparse.ArgumentParser(
        description="Standalone SA-1B/SA-V dataset builder + captioner -- run on "
                     "any machine, then scp the output to the cluster."
    )
    parser.add_argument("--sa1b-links-file", default=None,
                         help="Text file of SA-1B tar/tar.gz URLs, one per line "
                              "(generate fresh from Meta's download portal -- these expire).")
    parser.add_argument("--sav-links-file", default=None,
                         help="Text file of SA-V tar/tar.gz URLs, one per line.")
    parser.add_argument("--data-dir", default="./seg_data",
                         help="Output directory (default: ./seg_data)")
    parser.add_argument("--val-size", type=int, default=2000,
                         help="Validation sample count (default: 2000)")
    parser.add_argument("--downscale-factor", type=int, default=SEG_DOWNSCALE_FACTOR)
    parser.add_argument("--jpeg-quality", type=int, default=SEG_JPEG_QUALITY)
    parser.add_argument("--mask-area-threshold", type=float, default=SEG_MASK_AREA_THRESHOLD)
    parser.add_argument("--keep-raw-tars", action="store_true",
                         help="Keep downloaded tar files in data-dir/raw_tars instead "
                              "of deleting each one right after it's processed. SA-1B/"
                              "SA-V tars are large -- off by default to save disk.")
    parser.add_argument("--download-workers", type=int, default=3,
                         help="Tars downloaded concurrently, prefetched ahead of "
                              "processing (default: 3). Processing itself stays "
                              "sequential -- only the network fetch overlaps. Raise "
                              "this if bandwidth is idle between tars, but note each "
                              "concurrent download needs its own local disk space for "
                              "the (large) tar until it's processed.")
    parser.add_argument("--skip-captions", action="store_true",
                         help="Build/update the raw dataset but skip the caption step "
                              "(useful if you don't have a GPU handy yet).")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                         help="Device for the InstructBLIP captioning model (default: "
                              "cuda if available, else cpu -- cpu will be very slow).")
    parser.add_argument("--status", action="store_true",
                         help="Report pool/train/val counts and caption progress, then exit.")
    parser.add_argument("--no-zip", action="store_true",
                         help="Skip compressing data-dir into a .zip after finishing.")
    parser.add_argument("--zip-only", action="store_true",
                         help="Just (re-)zip an already-built data-dir and exit.")
    args = parser.parse_args()

    if args.status:
        report_status(args.data_dir)
        return

    if args.zip_only:
        if not os.path.isdir(args.data_dir):
            parser.error(f"--zip-only given but {args.data_dir} doesn't exist.")
        _print_transfer_instructions(zip_dataset(args.data_dir))
        return

    os.makedirs(args.data_dir, exist_ok=True)
    pool_path = os.path.join(args.data_dir, "pool.jsonl.gz")

    sa1b_links = _read_links_file(args.sa1b_links_file)
    sav_links = _read_links_file(args.sav_links_file)

    if sa1b_links:
        _download_and_process_links(
            "SA-1B", sa1b_links, args.data_dir, pool_path,
            os.path.join(args.data_dir, "sa1b_processed_urls.txt"),
            _process_sa1b_tar, args.downscale_factor, args.jpeg_quality,
            args.mask_area_threshold, args.keep_raw_tars, args.download_workers,
        )
    if sav_links:
        _download_and_process_links(
            "SA-V", sav_links, args.data_dir, pool_path,
            os.path.join(args.data_dir, "sav_processed_urls.txt"),
            _process_sav_tar, args.downscale_factor, args.jpeg_quality,
            args.mask_area_threshold, args.keep_raw_tars, args.download_workers,
        )

    if os.path.exists(pool_path):
        rebuild_split(args.data_dir, args.val_size)
    elif not (os.path.exists(os.path.join(args.data_dir, "train.json.gz"))):
        print("No pool and no existing train/val split -- nothing to caption. "
              "Pass --sa1b-links-file and/or --sav-links-file.")
        return

    if not args.skip_captions:
        caption_generator_holder = [None]  # lazy-loaded only if generation is actually needed
        for split_file in ("train.json.gz", "val.json.gz"):
            path = os.path.join(args.data_dir, split_file)
            print(f"Captioning {path}...")
            process_captions_for_file(path, caption_generator_holder, args.device)

    print("\nDone.")
    if args.no_zip:
        _print_transfer_instructions(os.path.join(args.data_dir, "*.json.gz"))
    else:
        _print_transfer_instructions(zip_dataset(args.data_dir))


if __name__ == "__main__":
    main()
