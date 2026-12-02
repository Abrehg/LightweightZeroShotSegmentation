import torch
from torch.utils.data import Dataset
import os
SCRATCH_ROOT = os.environ.get("SCRATCH") or os.path.join(os.environ.get("CLUSTER_HOME", ""), "scratch")   # the cluster home comes from .secrets.env (see README)
import time
import random
import itertools
import mmap
import struct
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from datasets import load_dataset
from PIL import Image
import numpy as np
import requests
import io
import json
import gzip
import base64
from torchvision import transforms
from typing import Optional, Callable

from models.clip_model import CLIPTokenize

# Standard CLIP stats
OPENAI_DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_DATASET_STD = (0.26862954, 0.26130258, 0.27577711)

_CLIP_NORMALIZE = transforms.Normalize(mean=OPENAI_DATASET_MEAN, std=OPENAI_DATASET_STD)

# ============================================================================
# LAION (laion/relaion400m) dataset
#
# On-disk spec: images are JPEG-encoded (quality LAION_JPEG_QUALITY), resized so the
# short side matches LAION_IMAGE_SIZE and center-cropped to
# (LAION_IMAGE_SIZE, LAION_IMAGE_SIZE); captions are pre-tokenized so training never
# re-runs the tokenizer. Each split (train/val) is stored as a single gzip-compressed
# JSON-lines file (one {"image": base64 JPEG, "tokens": [...]} record per line) under
# LAION_LOCAL_DEFAULT_DIR -- records are appended one at a time as they're
# successfully fetched, not buffered and written once at the end, so a crash,
# preemption, or timeout partway through a multi-hour download loses at most the
# single record that was in flight. Constructing LAIONDataset (or calling
# get_laion_dataset) is enough to get a usable dataset: if the local file for the
# requested split already has enough records, it's just loaded; if not, downloading
# resumes right there using the given hf_token. Callers (e.g. train.py) don't need a
# separate download step.
# ============================================================================
LAION_IMAGE_SIZE = 256
LAION_JPEG_QUALITY = 85
LAION_LOCAL_DEFAULT_DIR = os.environ.get(
    "LAION_LOCAL_DIR", os.path.join(SCRATCH_ROOT, "laion")
)


def prepare_image_for_storage(pil_img: Image.Image, size: int = LAION_IMAGE_SIZE) -> Image.Image:
    """Resize (short side = size) then center-crop to (size, size)."""
    pil_img = pil_img.convert("RGB")
    w, h = pil_img.size
    scale = size / min(w, h)
    new_w, new_h = max(size, round(w * scale)), max(size, round(h * scale))
    pil_img = pil_img.resize((new_w, new_h), Image.BICUBIC)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    return pil_img.crop((left, top, left + size, top + size))


def encode_sample_to_record(pil_img: Image.Image, token_ids) -> dict:
    """pre-cropped PIL image + pre-tokenized ids -> a JSON-serializable record."""
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=LAION_JPEG_QUALITY)
    return {
        "image": base64.b64encode(buf.getvalue()).decode("ascii"),
        "tokens": [int(t) for t in token_ids],
    }


def decode_record(record: dict):
    """record -> (uint8 CHW image tensor, long token-id tensor). No network access."""
    img_bytes = base64.b64decode(record["image"])
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img_tensor = transforms.PILToTensor()(img)
    tokens = torch.tensor(record["tokens"], dtype=torch.long)
    return img_tensor, tokens


def write_json_gz(path: str, records: list):
    """Write records as a gzip JSON array, atomically (write to tmp, then rename)."""
    tmp_path = path + f".tmp{os.getpid()}"
    with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
        json.dump(records, f)
    os.replace(tmp_path, path)


def read_json_gz(path: str) -> list:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl_gz(path: str, limit: Optional[int] = None) -> list:
    """Reads a gzip JSON-lines file. Tolerant of a truncated/corrupt trailing record
    (e.g. from a process killed mid-write): returns whatever complete records parsed
    successfully before the truncation instead of raising, so a crash loses at most
    the one record that was in flight when it happened.

    If limit is given, stops after that many records instead of reading (and holding
    in memory) the whole file. The on-disk LAION dump can be far larger than any one
    run needs -- the full sharded corpus is ~40M pairs -- and every record is a
    base64 JPEG, so an unbounded read is ~15-20 KB * len(file) resident and OOMs well
    before that. Callers that only need the first `target` records should pass it."""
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
                if limit is not None and len(records) >= limit:
                    break
    except (EOFError, OSError):
        pass
    return records


def _image_is_valid(img: Image.Image, min_size: int, max_aspect_ratio: float) -> bool:
    w, h = img.size
    return min(w, h) >= min_size and max(w / h, h / w) <= max_aspect_ratio


@lru_cache(maxsize=None)
def _resolve_laion_hf_dataset(hf_token):
    # This is the expensive, network-resolving part of load_dataset() -- it hits the
    # HF Hub API (GET /api/datasets/laion/relaion400m/revision/...) to resolve the
    # dataset's file listing. Cached per-process so many chunk fetches within one
    # download session share a single resolution instead of each re-hitting the API.
    # Re-resolving once per 100-sample chunk (thousands of times across a long
    # download, claimed concurrently by many nodes) previously hammered the
    # cluster's HTTP proxy hard enough that it started failing every request routed
    # through it -- including the per-image fetches, which is why those were nearly
    # all failing too even though the actual image links were mostly fine.
    return load_dataset("laion/relaion400m", split="train", streaming=True, token=hf_token)


def _build_hf_stream(split: str, hf_token, val_size: int, seed: int, shuffle_buffer: int,
                      skip_after_shuffle: int = 0):
    hf_dataset = _resolve_laion_hf_dataset(hf_token)
    if split == "train":
        hf_dataset = hf_dataset.skip(val_size)
        hf_dataset = hf_dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)
    else:
        hf_dataset = hf_dataset.take(val_size)
    # Deterministic given the same seed/val_size/shuffle_buffer, so a given
    # skip_after_shuffle always lands on the same slice of the stream -- this is what
    # lets multiple independent callers (a resumed download, or a distinct chunk
    # claimed by another node) each land on their own disjoint slice with no overlap.
    if skip_after_shuffle:
        hf_dataset = hf_dataset.skip(skip_after_shuffle)
    return hf_dataset


def _fetch_and_process_sample(sample: dict, text_processor, min_size: int,
                               max_aspect_ratio: float, sample_timeout: int,
                               max_retries: int):
    """Returns (record, failure_reason) -- exactly one of the two is None. Surfacing
    the actual failure reason (timeout vs proxy error vs bad image, etc.) instead of
    swallowing it is what let us tell a real per-image link-rot failure apart from
    the whole download silently failing for an infrastructure reason (e.g. a
    ProxyError meant every fetch was failing the same way, not that the images
    themselves were bad)."""
    last_error = "unknown error"
    for attempt in range(max_retries):
        try:
            response = requests.get(sample['url'], timeout=sample_timeout)
            if response.status_code != 200:
                last_error = f"HTTP {response.status_code}"
                raise ValueError(last_error)
            img = Image.open(io.BytesIO(response.content)).convert("RGB")

            if not _image_is_valid(img, min_size, max_aspect_ratio):
                return None, "image too small or bad aspect ratio"

            img = prepare_image_for_storage(img, size=LAION_IMAGE_SIZE)

            tokens = sample['caption']
            if text_processor:
                tokens = text_processor(tokens)
                if isinstance(tokens, torch.Tensor):
                    tokens = tokens.squeeze(0).tolist()

            return encode_sample_to_record(img, tokens), None
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            # Back off before retrying the same host -- immediate retries on a
            # rate-limited or struggling image host just add to the request
            # storm instead of giving it a chance to recover.
            if attempt < max_retries - 1:
                time.sleep((2 ** attempt) + random.uniform(0, 1))
            continue
    return None, last_error


class LAIONDataset(Dataset):
    """
    Unified LAION dataset handler. Just constructing it is enough:
      - If data_dir already has a local dump for this split, it's loaded (no network).
      - Otherwise, hf_token is required and the full split is downloaded right away —
        streamed from HuggingFace sample by sample (fetch by URL, validate, retry on
        failure, same as plain streaming iteration), postprocessed to the on-disk spec
        below, and dumped to local/shared storage — before __init__ returns.

    val_size controls how many entries are withheld from training: the "train" split
    skips exactly the first val_size stream entries before sampling total_samples from
    the remainder, and the "val" split takes exactly those first val_size entries — so
    the same val_size passed to both splits keeps them disjoint and the model never
    trains on validation data.

    On-disk spec: images -> JPEG (quality LAION_JPEG_QUALITY), resized (short side)
    and center-cropped to (LAION_IMAGE_SIZE, LAION_IMAGE_SIZE); captions -> pre-
    tokenized token-id lists via text_processor (CLIPTokenize by default) so training
    never re-runs the tokenizer.
    """
    def __init__(
        self,
        split: str = "train",
        data_dir: str = LAION_LOCAL_DEFAULT_DIR,
        hf_token: Optional[str] = None,
        text_processor: Optional[Callable] = CLIPTokenize,
        total_samples: int = 200000,
        val_size: int = 10000,
        min_size: int = 32,
        max_aspect_ratio: float = 4.0,
        sample_timeout: int = 10,
        max_retries: int = 3,
        seed: int = 42,
        shuffle_buffer: int = 10000,
        download_workers: int = 4,
    ):
        if split not in ("train", "val"):
            raise ValueError(f"Unknown split: {split}")
        self.split = split
        self.data_dir = data_dir
        self.hf_token = hf_token
        self.text_processor = text_processor
        self.total_samples = total_samples
        self.val_size = val_size
        self.min_size = min_size
        self.max_aspect_ratio = max_aspect_ratio
        self.sample_timeout = sample_timeout
        self.max_retries = max_retries
        self.seed = seed
        self.shuffle_buffer = shuffle_buffer
        # Kept modest so a single download session stays a sustained, well-behaved
        # concurrent-request scale against LAION's external image hosts rather than
        # a burst.
        self.download_workers = download_workers

        # Packed mode: if the (retired) LAION packer has produced <data_dir>/pack/,
        # the "train" split is served straight off mmap'd binary shards -- one
        # record decoded per __getitem__, no in-RAM record list. This is the only
        # way the full ~40M-pair corpus fits. "val" always uses the eager path
        # below (a 30-40k gzip file is <1 GB).
        self._packed = False
        if split == "train":
            pack_dir = os.path.join(self.data_dir, "pack")
            if os.path.exists(os.path.join(pack_dir, "manifest.json")):
                self._init_packed(pack_dir, total_samples)
                return

        target = val_size if split == "val" else total_samples
        # Only ever need `target` records; cap the read so a large pre-staged dump
        # (the assembled subset can hold millions) isn't fully loaded into RAM.
        read_limit = target if target and target > 0 else None
        existing = read_jsonl_gz(self.local_path, limit=read_limit) if os.path.exists(self.local_path) else []
        if target and len(existing) >= target:
            self.records = existing[:target]
        elif not target:
            self.records = existing
        else:
            if not hf_token:
                raise ValueError(
                    f"No local LAION '{split}' data at {self.local_path} (only "
                    f"{len(existing)}/{target} samples) and no hf_token was given "
                    f"to download the rest."
                )
            self.records = self._download_all()

    @property
    def local_path(self) -> str:
        filename = "train.jsonl.gz" if self.split == "train" else "val.jsonl.gz"
        return os.path.join(self.data_dir, filename)

    def _is_valid(self, img: Image.Image) -> bool:
        return _image_is_valid(img, self.min_size, self.max_aspect_ratio)

    def _hf_stream(self, skip_after_shuffle: int = 0):
        # Lets a resumed download pick back up roughly where a prior attempt left
        # off instead of re-fetching from the very start of the (seeded, so
        # reproducible) shuffled stream.
        return _build_hf_stream(self.split, self.hf_token, self.val_size, self.seed,
                                 self.shuffle_buffer, skip_after_shuffle)

    def _process_sample(self, sample: dict):
        return _fetch_and_process_sample(sample, self.text_processor, self.min_size,
                                          self.max_aspect_ratio, self.sample_timeout,
                                          self.max_retries)

    def _download_all(self) -> list:
        """Streams and processes the configured split using a single continuously-
        advancing iterator over the shuffled stream, appending each successfully-
        fetched record to self.local_path (gzip JSON-lines) as soon as it's ready.
        This is deliberately a single sequential pass, not many independent skip-to-
        arbitrary-position reads: jumping into a shuffled, shard-backed streaming
        dataset from many places at once (as an earlier multi-node chunked version
        of this did) forces repeated re-reads of the same underlying parquet shards
        and was enough load on its own to make HuggingFace's CDN start timing out
        and returning 503s. One steady forward-moving reader avoids that.

        Because every record is flushed to disk the moment it's fetched (not
        buffered and written once at the end), a crash, preemption, or timeout
        partway through a multi-hour download loses at most the single record that
        was in flight -- the next call resumes from exactly the on-disk state, using
        a small sidecar to remember how many stream items were consumed to produce
        the records already on disk.
        """
        os.makedirs(self.data_dir, exist_ok=True)
        target = self.val_size if self.split == "val" else self.total_samples
        progress_path = self.local_path + ".consumed"

        records = read_jsonl_gz(self.local_path) if os.path.exists(self.local_path) else []
        consumed = 0
        if os.path.exists(progress_path):
            try:
                with open(progress_path) as f:
                    consumed = int(f.read().strip())
            except (OSError, ValueError):
                consumed = 0

        print(f"[LAION:{self.split}] {'Resuming' if records else 'Starting'} download at "
              f"{self.local_path}: {len(records)}/{target} samples already collected "
              f"({consumed} stream items consumed so far, {self.download_workers} "
              f"concurrent fetches).", flush=True)

        failures = 0
        last_logged = len(records)
        t0 = time.time()
        sample_iter = iter(self._hf_stream(skip_after_shuffle=consumed))

        with gzip.open(self.local_path, "at", encoding="utf-8") as out_f, \
             ThreadPoolExecutor(max_workers=self.download_workers) as executor:
            while len(records) < target:
                batch = list(itertools.islice(sample_iter, self.download_workers))
                if not batch:
                    break
                consumed += len(batch)
                for sample, (record, reason) in zip(batch, executor.map(self._process_sample, batch)):
                    if record is not None:
                        out_f.write(json.dumps(record) + "\n")
                        out_f.flush()
                        records.append(record)
                        print(f"[LAION:{self.split}] OK  {len(records)}/{target} "
                              f"(consumed {consumed}, {failures} failed so far) — {sample.get('url', '?')}",
                              flush=True)
                    else:
                        failures += 1
                        print(f"[LAION:{self.split}] FAIL {len(records)}/{target} ({reason}) "
                              f"(consumed {consumed}, {failures} failed so far) — {sample.get('url', '?')}",
                              flush=True)
                if len(records) - last_logged >= 1000:
                    last_logged = len(records)
                    elapsed = time.time() - t0
                    print(f"[LAION:{self.split}] {len(records)}/{target} "
                          f"({failures} failed) in {elapsed/60:.1f}m", flush=True)
                with open(progress_path, "w") as f:
                    f.write(str(consumed))

        if os.path.exists(progress_path):
            os.remove(progress_path)
        # Cheap completion marker: lets other DDP ranks poll for "is this split
        # ready" via a plain file-existence check instead of having to decompress
        # and parse the (potentially 200k-line) dataset on every poll.
        open(self.local_path + ".done", "w").close()
        print(f"[LAION:{self.split}] Done: {len(records)} samples -> {self.local_path}")
        return records[:target]

    # ------------------------------------------------------------------ packed mode
    _PACK_LEN = struct.Struct("<I")

    def _init_packed(self, pack_dir: str, total_samples):
        with open(os.path.join(pack_dir, "manifest.json")) as f:
            man = json.load(f)
        self._packed = True
        self.records = None
        self._pack_dir = pack_dir
        self._pack_shards = man["shards"]                      # [{name,bin,idx,count}]
        self._pack_base = np.asarray(man["base"], dtype=np.int64)  # len S+1, cumulative
        self._pack_tokens = int(man.get("tokens_per_record", 77))
        total_avail = int(man["total"])
        n = total_avail if not total_samples or total_samples <= 0 else min(int(total_samples), total_avail)
        self._pack_n = n
        perm_path = os.path.join(pack_dir, man.get("perm", "train.perm"))
        self._pack_perm = (np.memmap(perm_path, dtype="<u8", mode="r")
                           if os.path.exists(perm_path) else None)
        # mmaps are opened lazily and re-opened after a fork (DataLoader workers) --
        # sharing an mmap/fd across processes is unsafe.
        self._pack_pid = None
        self._pack_fh = [None] * len(self._pack_shards)   # keep file objs alive
        self._pack_bin = [None] * len(self._pack_shards)
        self._pack_idx = [None] * len(self._pack_shards)
        if os.environ.get("RANK", "0") == "0":
            print(f"[LAION:train] packed mode: {n:,}/{total_avail:,} records across "
                  f"{len(self._pack_shards)} shards at {pack_dir}", flush=True)

    def _pack_reset_if_forked(self):
        if self._pack_pid != os.getpid():
            self._pack_pid = os.getpid()
            self._pack_fh = [None] * len(self._pack_shards)
            self._pack_bin = [None] * len(self._pack_shards)
            self._pack_idx = [None] * len(self._pack_shards)

    def _pack_shard_handles(self, s: int):
        self._pack_reset_if_forked()
        if self._pack_bin[s] is None:
            sh = self._pack_shards[s]
            fb = open(os.path.join(self._pack_dir, sh["bin"]), "rb")
            mm = mmap.mmap(fb.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                mm.madvise(mmap.MADV_RANDOM)
            except (AttributeError, OSError):
                pass
            self._pack_fh[s] = fb
            self._pack_bin[s] = mm
            self._pack_idx[s] = np.memmap(os.path.join(self._pack_dir, sh["idx"]),
                                          dtype="<u8", mode="r")
        return self._pack_bin[s], self._pack_idx[s]

    def _pack_getitem(self, idx: int):
        phys = int(self._pack_perm[idx]) if self._pack_perm is not None else idx
        s = int(np.searchsorted(self._pack_base, phys, side="right") - 1)
        local = phys - int(self._pack_base[s])
        mm, off = self._pack_shard_handles(s)
        a = int(off[local]); b = int(off[local + 1])
        raw = mm[a:b]
        jlen = self._PACK_LEN.unpack_from(raw, 0)[0]
        img = Image.open(io.BytesIO(raw[4:4 + jlen])).convert("RGB")
        img_tensor = transforms.PILToTensor()(img)
        tokens = torch.from_numpy(
            np.frombuffer(raw[4 + jlen:], dtype="<u2").astype(np.int64))
        return img_tensor, tokens

    def __len__(self):
        return self._pack_n if self._packed else len(self.records)

    def __getitem__(self, idx):
        if self._packed:
            img, tokens = self._pack_getitem(idx)
        else:
            img, tokens = decode_record(self.records[idx])
        img = _CLIP_NORMALIZE(img.float().div(255.0))
        return img, tokens


def get_laion_dataset(split="train", data_dir=LAION_LOCAL_DEFAULT_DIR, hf_token=None, **kwargs) -> LAIONDataset:
    """
    Single factory for the LAION dataset: loads the local split at data_dir if it's
    already there, otherwise downloads it in full using hf_token before returning.
    """
    return LAIONDataset(split=split, data_dir=data_dir, hf_token=hf_token, **kwargs)


def adaptive_collate(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None

    images, texts = zip(*batch)
    if images[0].dtype == torch.uint8:
        images = [_CLIP_NORMALIZE(img.float().div(255.0)) for img in images]
    images = torch.stack(images)

    if len(texts) > 0 and isinstance(texts[0], torch.Tensor):
        texts = torch.stack(texts).squeeze(1)

    return images, texts
