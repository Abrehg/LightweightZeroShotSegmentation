"""Disk-backed segmentation records, so no training rank has to hold the dataset in memory.

SegmentationDataset only ever needs len(records) and records[idx]. A JSON array forces every rank to parse the whole split
into Python objects (roughly 30 GB per rank for 500,000 SA-1B images, and SA-V is five times bigger). This module stores each
record as its own zlib-compressed JSON blob in one file, with an offset index, and reads a record on demand through a
memory map. Same idea as the packed LAION dataset.

    <data_dir>/pack/train.bin   concatenated blobs
    <data_dir>/pack/train.idx   little-endian uint64 offsets, count + 1 entries
    <data_dir>/pack/manifest.json

PackedRecords behaves like a read-only list (len, indexing, iteration). It is safe with DataLoader workers: the map is opened
lazily, once per process, and dropped when pickled.
"""
import json
import mmap
import os
import time
import zlib

import numpy as np

COMPRESS_LEVEL = 1          # fast to write and to read; base64 JPEG/PNG text compresses only ~25% anyway


def pack_paths(data_dir, split):
    d = os.path.join(data_dir, "pack")
    return os.path.join(d, f"{split}.bin"), os.path.join(d, f"{split}.idx")


def pack_exists(data_dir, split):
    b, i = pack_paths(data_dir, split)
    return os.path.exists(b) and os.path.exists(i)


class PackedWriter:
    """Appends records and writes <split>.bin / <split>.idx atomically on close()."""

    def __init__(self, data_dir, split):
        self.bin_path, self.idx_path = pack_paths(data_dir, split)
        os.makedirs(os.path.dirname(self.bin_path), exist_ok=True)
        self._tmp_bin = self.bin_path + f".part{os.getpid()}"
        self._f = open(self._tmp_bin, "wb")
        self.offsets = [0]
        self.split = split

    def add(self, record):
        blob = zlib.compress(json.dumps(record, separators=(",", ":")).encode("utf-8"), COMPRESS_LEVEL)
        self._f.write(blob)
        self.offsets.append(self.offsets[-1] + len(blob))

    def __len__(self):
        return len(self.offsets) - 1

    def close(self):
        self._f.flush()
        os.fsync(self._f.fileno())
        self._f.close()
        tmp_idx = self.idx_path + f".part{os.getpid()}"
        np.asarray(self.offsets, dtype="<u8").tofile(tmp_idx)
        os.replace(self._tmp_bin, self.bin_path)
        os.replace(tmp_idx, self.idx_path)
        return len(self)


def write_manifest(data_dir, splits_info, extra=None):
    path = os.path.join(data_dir, "pack", "manifest.json")
    manifest = {}
    if os.path.exists(path):
        with open(path) as f:
            manifest = json.load(f)
    manifest.setdefault("splits", {}).update(splits_info)
    manifest["version"] = 1
    manifest["written_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest.update(extra or {})
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)


class PackedRecords:
    def __init__(self, data_dir, split):
        self.bin_path, self.idx_path = pack_paths(data_dir, split)
        if not pack_exists(data_dir, split):
            raise FileNotFoundError(f"no packed '{split}' split under {os.path.join(data_dir, 'pack')}")
        self._offsets = np.fromfile(self.idx_path, dtype="<u8")           # (count + 1) x 8 bytes: small
        self._n = len(self._offsets) - 1
        self._pid = None
        self._fh = None
        self._mm = None

    def _open(self):
        if self._pid != os.getpid():                                         # first use in this process, or after a fork
            self._fh = open(self.bin_path, "rb")
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                self._mm.madvise(mmap.MADV_RANDOM)
            except (AttributeError, OSError):
                pass
            self._pid = os.getpid()

    def __len__(self):
        return self._n

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(self._n))]
        if idx < 0:
            idx += self._n
        if not 0 <= idx < self._n:
            raise IndexError(idx)
        self._open()
        a, b = int(self._offsets[idx]), int(self._offsets[idx + 1])
        return json.loads(zlib.decompress(self._mm[a:b]))

    def read_once(self, idx):
        """Record idx with its own open and close: nothing stays open afterwards. For packs that exist in great numbers (the SAM 3 labels: 2,243 shards): a kept handle and memory map for each
        exhaust the process's open-file limit (jobs 4970910 and 4970911 died so, at start-up)."""
        if not 0 <= idx < self._n:
            raise IndexError(idx)
        a, b = int(self._offsets[idx]), int(self._offsets[idx + 1])
        with open(self.bin_path, "rb") as f:
            f.seek(a)
            return json.loads(zlib.decompress(f.read(b - a)))

    def __iter__(self):
        for i in range(self._n):
            yield self[i]

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_pid"], state["_fh"], state["_mm"] = None, None, None          # never pickle an open map
        return state


def pack_part_dirs(root):
    """The folders <root>/shard_NN that hold a finished train pack, in order: the parts of a pack that was built shard by shard and not merged."""
    import glob
    return [d for d in sorted(glob.glob(os.path.join(root, "shard_*"))) if pack_exists(d, "train")]


class ChainedRecords:
    """Several read-only record lists, one after another, as one read-only list (len, indexing, iteration): the main pack followed by the distillation-only parts (CHANGES.md 7zzn),
    so the 30 parts of the rejected entries need no merge copy of 220 GB. `strides[i] = k` takes every k-th record of part i (a uniform thinning of that part, for a fraction of it).
    Picklable like PackedRecords (each part opens its own memory map lazily, once per process)."""

    def __init__(self, parts, strides=None):
        self.parts = list(parts)
        self.strides = list(strides) if strides is not None else [1] * len(self.parts)
        if len(self.strides) != len(self.parts) or any(k < 1 for k in self.strides):
            raise ValueError("strides must be one integer >= 1 per part")
        self._sizes = [-(-len(p) // k) for p, k in zip(self.parts, self.strides)]
        self._starts = np.concatenate([[0], np.cumsum(self._sizes)]).astype(np.int64)

    def __len__(self):
        return int(self._starts[-1])

    def __getitem__(self, idx):
        n = len(self)
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(n))]
        if idx < 0:
            idx += n
        if not 0 <= idx < n:
            raise IndexError(idx)
        k = int(np.searchsorted(self._starts, idx, side="right")) - 1
        return self.parts[k][(idx - int(self._starts[k])) * self.strides[k]]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def part_of(self, idx):
        """Which part record idx belongs to (0 = the first, e.g. the main pack)."""
        return int(np.searchsorted(self._starts, idx, side="right")) - 1


class Sam3Overlay:
    """The records of `base` (a ChainedRecords or PackedRecords) with SAM 3's mask added, looked up by KEY (CHANGES.md 7zzy). The labels are the output of data/sam3_labels.py (`label`): per finished
    shard a pack of {key: [part, local index], mask: base64 PNG or None, score, n, iou_gt} and keys.npy; a key names the entry of the training chain it was made for (part 0 the main pack, 1 to 30 the
    parts of the rejected entries; local = the index inside that part, before any thinning). The record is returned as the dataset expects SAM 3 masks: `sam3_masks = [[{"mask", "iou"}]]` for slot 0, or
    [None] when the entry has no label, SAM 3 found nothing, or its score is below `min_score` (the SAM3 student then gets no SAM 3 term for it and trains on the truth alone, like the ablation).
    Only shards with a DONE marker are read (a PARTIAL shard is ignored). Picklable. A label is read with its own open and close (PackedRecords.read_once): there are thousands of shards, so none is kept open."""

    def __init__(self, base, label_root, min_score=0.0):
        import glob
        self.base, self.min_score = base, float(min_score)
        dirs = [d for d in sorted(glob.glob(os.path.join(label_root, "shard_*"))) if os.path.exists(os.path.join(d, "DONE")) and pack_exists(d, "train")]
        self.shards, keys, shard_ids, rows = [], [], [], []
        for si, d in enumerate(dirs):
            k = np.load(os.path.join(d, "keys.npy")).astype(np.int64)
            pr = PackedRecords(d, "train")
            n = min(len(pr), len(k))
            keys.append((k[:n, 0] << 32) | k[:n, 1])
            shard_ids.append(np.full(n, si, dtype=np.int32))
            rows.append(np.arange(n, dtype=np.int32))
            self.shards.append(pr)
        if keys:
            keys, shard_ids, rows = np.concatenate(keys), np.concatenate(shard_ids), np.concatenate(rows)
            order = np.argsort(keys, kind="stable")
            self.keys, self.shard_ids, self.rows = keys[order], shard_ids[order], rows[order]
        else:
            self.keys = np.zeros(0, dtype=np.int64)
            self.shard_ids = np.zeros(0, dtype=np.int32)
            self.rows = np.zeros(0, dtype=np.int32)
        self.n_label_shards = len(dirs)

    def __len__(self):
        return len(self.base)

    def _key(self, idx):
        base = self.base
        if hasattr(base, "part_of"):
            part = base.part_of(idx)
            local = (idx - int(base._starts[part])) * int(base.strides[part])
        else:
            part, local = 0, idx
        return (int(part) << 32) | int(local)

    def label(self, idx):
        """The label record of entry idx, or None."""
        key = self._key(idx)
        pos = int(np.searchsorted(self.keys, key))
        if pos < len(self.keys) and int(self.keys[pos]) == key:
            return self.shards[int(self.shard_ids[pos])].read_once(int(self.rows[pos]))
        return None

    def __getitem__(self, idx):
        if idx < 0:
            idx += len(self)
        rec = self.base[idx]
        lab = self.label(idx)
        slots = [None] * max(1, len(rec.get("masks") or []))
        if lab is not None and lab.get("mask") is not None and (lab.get("score") or 0.0) >= self.min_score:
            slots[0] = [{"mask": lab["mask"], "iou": lab["score"]}]
        rec["sam3_masks"] = slots
        return rec

    def coverage(self, sample=2000, seed=0):
        """(share of entries with a label record, share with a usable mask above min_score), on a random sample of entries."""
        rng = np.random.RandomState(seed)
        idxs = rng.choice(len(self), size=min(sample, len(self)), replace=False)
        has = usable = 0
        for i in idxs:
            lab = self.label(int(i))
            if lab is not None:
                has += 1
                usable += int(lab.get("mask") is not None and (lab.get("score") or 0.0) >= self.min_score)
        return has / len(idxs), usable / len(idxs)

