"""Builds a tiny, fake but correctly shaped segmentation dataset and matching tiny CLIP/Prior weights, for testing the decoder and student phases
of train.py in minutes on a laptop CPU or one GPU, before spending cluster time on them.

    python data/make_tiny_fixture.py --out /tmp/seg_fixture

writes
    <out>/seg/pack/{train,val}.bin + .idx     image and video records in the packed format the loader reads, tokenized captions
    <out>/weights/clip_text_best_epoch_1_complete_0.1000   random 2-layer text encoder   (run with CLIP_TEXT_LAYERS=2)
    <out>/weights/prior_best_epoch_1_complete_0.1000        random 2-layer prior          (run with PRIOR_LAYERS=2)
and prints the environment to run train.py with. The images are noise with one bright rectangle, and the mask is that rectangle, so the
decoder has something real to learn. Videos have different numbers of frames on purpose (the frame cap and the equal-collective-count logic
are what the video records exist to test).
"""
import argparse
import base64
import io
import json
import os
import random
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)


def _png(arr):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _jpg(arr):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _scene(rng, h, w):
    import numpy as np
    img = (np.random.RandomState(rng.randrange(10 ** 6)).rand(h, w, 3) * 90).astype("uint8")
    y0, x0 = rng.randrange(0, h // 2), rng.randrange(0, w // 2)
    y1, x1 = y0 + rng.randrange(h // 4, h // 2), x0 + rng.randrange(w // 4, w // 2)
    img[y0:y1, x0:x1] += 120
    mask = np.zeros((h, w), dtype="uint8")
    mask[y0:y1, x0:x1] = 255
    return img, mask


WORDS = ["red", "blue", "wooden", "small", "large", "old", "cup", "chair", "table", "dog", "cat", "car", "shoe", "lamp", "book", "bag"]


def _caption_ids(rng):
    from models.clip_model import CLIPTokenize
    text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(2, 4)))
    return CLIPTokenize(text).squeeze(0).tolist()


def make_records(n_images, n_videos, rng):
    recs = []
    for _ in range(n_images):
        h, w = rng.choice([(48, 64), (64, 48), (56, 72), (80, 60)])
        img, mask = _scene(rng, h, w)
        recs.append({"type": "image", "image": _jpg(img), "masks": [_png(mask)], "captions": [[_caption_ids(rng)]]})
    for _ in range(n_videos):
        h, w = 48, 64
        n_frames = rng.choice([3, 5, 12, 33, 40])           # more than SEG_MAX_FRAMES (16) for some: the clip cap is exercised
        frames = []
        for _f in range(n_frames):
            img, mask = _scene(rng, h, w)
            frames.append({"image": _jpg(img), "masks": [{"object_id": 0, "mask": _png(mask)}]})
        recs.append({"type": "video", "frames": frames, "objects": [{"object_id": 0, "rep_frame_idx": 0, "captions": [_caption_ids(rng)]}]})
    rng.shuffle(recs)
    return recs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--train-images", type=int, default=24)
    p.add_argument("--train-videos", type=int, default=8)
    p.add_argument("--val-images", type=int, default=6)
    p.add_argument("--val-videos", type=int, default=2)
    p.add_argument("--text-layers", type=int, default=2)
    p.add_argument("--prior-layers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import torch
    from data.segmentation_pack import PackedWriter, write_manifest
    from models.clip_model import create_text_encoder
    from models.prior_model import create_prior

    rng = random.Random(args.seed)
    seg = os.path.join(args.out, "seg")
    for split, ni, nv in (("val", args.val_images, args.val_videos), ("train", args.train_images, args.train_videos)):
        w = PackedWriter(seg, split)
        for rec in make_records(ni, nv, rng):
            w.add(rec)
        w.close()
        print(f"{split}: {ni} image + {nv} video records")
    write_manifest(seg, {"train": {"count": args.train_images + args.train_videos}, "val": {"count": args.val_images + args.val_videos}},
                   extra={"built_by": "data/make_tiny_fixture.py"})

    wdir = os.path.join(args.out, "weights")
    os.makedirs(wdir, exist_ok=True)
    torch.manual_seed(args.seed)
    create_text_encoder(num_layers=args.text_layers).store_weights(wdir, "clip_text_best_epoch_1_complete_0.1000")
    create_prior(num_layers=args.prior_layers).store_weights(wdir, "prior_best_epoch_1_complete_0.1000")
    print(f"weights: {sorted(os.listdir(wdir))}")
    print("\nRun the phases with:\n"
          f"  SEG_LOCAL_DIR={seg} TEACHER_DIR={wdir} CHECKPOINT_DIR={args.out}/ckpt ENABLE_SEGMENTATION=1 TRAIN_STAGES=decoder,student \\\n"
          f"  CLIP_TEXT_LAYERS={args.text_layers} PRIOR_LAYERS={args.prior_layers} SEG_MAX_STEPS_PER_EPOCH=12 SAVE_FREQ=5 SEG_LOG_EVERY=1 SEG_NUM_WORKERS=0 \\\n"
          "  torchrun --nproc_per_node=2 train.py --token x --wandb_key 0123456789012345678901234567890123456789")


if __name__ == "__main__":
    main()
