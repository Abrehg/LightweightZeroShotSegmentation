"""Caption a mask from the WHOLE picture instead of from a cut-out.

Why: the first captioner (InstructBLIP flan-t5-xl, data/caption_segmentation.py) is given the object cut out on black. For sky, floor, wall or ground the
cut-out has holes where the other objects are, and the model describes what is in the holes ("a silhouette of a building"); for an object it cannot say what
it stands on or next to. 300 captions labeled by hand (CHANGES.md 7zp) showed that only about 15% of the bad ones could be repaired by deleting words, about
half had to be renamed to the region the mask covers (sky, floor, wall, ocean) and most of the rest named the wrong object: the fix needs the picture.

This model is given the whole image with the object marked (everything else darkened, the object's edge outlined), and, for small objects, a second
picture: a close-up of the same area. It is asked for a short noun phrase that names the marked thing. It is Qwen2-VL-7B-Instruct, the newest Qwen vision
model transformers 4.46 (what segEnv has, with torch 2.0.1) can load; Qwen2.5-VL needs transformers 4.49.

    python data/fetch_vlm.py            # one-time local copy, checked and self-tested (data/fetch_vlm.sh)
    ContextCaptioner("cuda").caption_pairs([(image, mask), ...])     # -> one caption (or None) per pair

Memory note: transformers 4.46 runs the vision tower over ALL images of a batch at once with a dense attention mask, so the memory of that step grows with
the square of (images in the batch x patches per image). Hence the small default batch (8) and picture size (336 px on the long side); a batch that still
runs out of memory is split in half and retried instead of failing.
"""
import os
import re
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.blip_local import MARKER, _dtype_kwarg, default_model_dir, local_model_ready  # noqa: E402

PRESET = {"repo": "Qwen/Qwen2-VL-7B-Instruct", "revision": "eed13092ef92e448dd6875b2a00151bd3f7db0ac", "name": "qwen2-vl-7b"}
DEFAULT_DIR = os.environ.get("VLM_LOCAL_DIR") or default_model_dir("qwen2-vl-7b")
PROMPT_VERSION = 3             # bump when the prompt or the cleaning changes: a recaptioned folder records it. 2: "darkened area" named in the do-not-mention list, rule "no_content".
                               # 3: no example captions (the model copied them into 24% of the pilot answers), views "cut" / "cutwhole", styles, fills
DEFAULT_DIM = 0.35             # brightness kept outside the marked object (0 = black, 1 = untouched)
MARK_COLORS = {"red": (255, 0, 0), "yellow": (255, 214, 0)}
VIEW_MODES = ("auto", "whole", "zoom", "both", "cut", "cutwhole")
DEFAULT_VIEWS = "cutwhole"     # not measured yet: chosen from the first pilot (CHANGES.md 7zs); `recaption_pilot.sh SWEEP=1` compares it with the other settings
STYLES = ("dim", "blur")       # how the outside of the marked object is treated in the marked pictures: darkened, or blurred and darkened
FILLS = {"magenta": (255, 0, 255), "black": (0, 0, 0), "gray": (128, 128, 128)}     # what replaces everything outside the object in the cut-out picture
DEFAULT_SIDE = 336             # long side in pixels of each picture the model sees (24 x 24 patches at most; see the memory note above)
DEFAULT_BATCH = 8
DEFAULT_MAX_NEW_TOKENS = 24
AUTO_ZOOM_BELOW = 0.25         # in "auto" mode the close-up is added when the object's bounding box covers less than this share of the picture
DEFAULT_EXAMPLES = []          # none: with six example captions in the prompt the model repeated them ("a large tree" 38 times, "a brick wall" 31 of 300 pilot answers)

# What the pipeline's own rules do not know about this model: phrases that show it described the marking instead of the thing.
MARKING = re.compile(r"\b(outlin\w*|darken\w*|marked|masked|magenta|highlight\w*|shaded)\b|\b(the|this|that)\s+(region|area)\b|\b(picture|image|photo)\s+(1|2|one|two)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------------------------------------------- pictures
def marked_view(image, mask, side, color=(255, 0, 0), dim=0.35, width=2, max_scale=1.0, style="dim"):
    """The picture with everything outside the mask darkened to `dim` (style "blur": blurred first, so the objects outside cannot be recognised) and the mask's edge
    outlined (`width` px each side). The long side is brought to `side` pixels (never enlarged by more than max_scale). image: PIL RGB, mask: PIL 'L' of the same size.
    Returns a PIL RGB image."""
    import numpy as np
    from PIL import Image, ImageFilter
    w, h = image.size
    scale = min(max_scale, side / max(w, h))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    img = image.convert("RGB")
    m = mask.convert("L")
    if size != img.size:
        img = img.resize(size, Image.BICUBIC)
        m = m.resize(size, Image.BILINEAR)
    m = m.point(lambda v: 255 if v > 127 else 0)
    arr = np.asarray(img).astype(np.float32)
    inside = np.asarray(m) > 127
    outside = np.asarray(img.filter(ImageFilter.GaussianBlur(max(2.0, max(size) / 28.0)))).astype(np.float32) if style == "blur" else arr
    out = np.where(inside[..., None], arr, outside * dim)
    k = 2 * width + 1
    band = (np.asarray(m.filter(ImageFilter.MaxFilter(k))) > 127) & ~(np.asarray(m.filter(ImageFilter.MinFilter(k))) > 127)
    out[band] = color
    return Image.fromarray(out.clip(0, 255).astype("uint8"))


def zoom_view(image, mask, side, color=(255, 0, 0), margin=0.3, min_context=24, dim=DEFAULT_DIM, style="dim"):
    """A close-up: the mask's bounding box plus `margin` of its size on every side (at least `min_context` px), marked like marked_view and enlarged up to 3x."""
    bbox = mask.getbbox()
    if not bbox:
        return None
    x0, y0, x1, y1 = bbox
    mx = max(min_context, int(margin * (x1 - x0)))
    my = max(min_context, int(margin * (y1 - y0)))
    box = (max(0, x0 - mx), max(0, y0 - my), min(image.size[0], x1 + mx), min(image.size[1], y1 + my))
    return marked_view(image.crop(box), mask.crop(box), side, color=color, dim=dim, max_scale=3.0, style=style)


def cut_view(image, mask, side, fill=(255, 0, 255), margin=0.08, min_context=6, max_scale=3.0):
    """ONLY the region: the mask's bounding box (plus a small margin), everything outside the mask replaced by the flat colour `fill`. Nothing outside the mask can be
    captioned because it is not in the picture; for scenery with holes (sky between buildings) the holes are flat colour, which the prompt calls masked out."""
    import numpy as np
    from PIL import Image
    bbox = mask.getbbox()
    if not bbox:
        return None
    x0, y0, x1, y1 = bbox
    mx, my = max(min_context, int(margin * (x1 - x0))), max(min_context, int(margin * (y1 - y0)))
    box = (max(0, x0 - mx), max(0, y0 - my), min(image.size[0], x1 + mx), min(image.size[1], y1 + my))
    img, m = image.convert("RGB").crop(box), mask.convert("L").crop(box)
    w, h = img.size
    scale = min(max_scale, side / max(w, h))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    if size != img.size:
        img, m = img.resize(size, Image.BICUBIC), m.resize(size, Image.BILINEAR)
    inside = np.asarray(m.point(lambda v: 255 if v > 127 else 0)) > 127
    out = np.where(inside[..., None], np.asarray(img), np.array(fill, dtype="uint8"))
    return Image.fromarray(out.astype("uint8"))


def canvas_size(side):
    """(width, height) of a landscape canvas for a picture whose long side is `side`: multiples of 28 (the model's patch grid after merging), 3:2."""
    cw = max(28, (side // 28) * 28)
    return cw, max(28, int(round(cw * 2 / 3 / 28)) * 28)


def to_canvas(img, side, bg=(0, 0, 0)):
    """The picture centred on a black canvas of FIXED size (landscape 3:2 for a landscape picture, portrait for a portrait one). Landscape and portrait canvases have the
    same number of patches, so every picture costs the same number of tokens and every batch has prompts of exactly the same length: nothing is ever padded. (The first
    self-check, job 4913290, gave different words for a padded and an unpadded run of the same picture, and one answer was just 'The'.)"""
    from PIL import Image
    cw, ch = canvas_size(side)
    w, h = img.size
    if w < h:
        cw, ch = ch, cw
    s = min(cw / w, ch / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (cw, ch), bg)
    canvas.paste(img, ((cw - nw) // 2, (ch - nh) // 2))
    return canvas


def views_for(image, mask, mode=DEFAULT_VIEWS, side=DEFAULT_SIDE, color="red", dim=DEFAULT_DIM, style="dim", fill="magenta"):
    """(pictures, kind) for one mask, or None if the mask is empty. pictures: a list of 1 or 2 PIL images of the fixed canvas size. kind says which prompt goes with them:
    "mark" (the whole image with the object outlined and the rest darkened or blurred, plus a close-up in "both" and, for small objects, in "auto"),
    "cut" (only the region, the rest a flat colour), "cutwhole" (the region first, then the whole image with the region outlined, for context only)."""
    bbox = mask.getbbox()
    if not bbox:
        return None
    rgb, frgb = MARK_COLORS[color], FILLS[fill]
    if mode == "cut":
        return [to_canvas(cut_view(image, mask, side, frgb), side, frgb)], "cut"
    if mode == "cutwhole":
        return [to_canvas(cut_view(image, mask, side, frgb), side, frgb), to_canvas(marked_view(image, mask, side, rgb, dim=dim, style=style), side)], "cutwhole"
    frac = ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / float(image.size[0] * image.size[1])
    if mode == "zoom":
        return [to_canvas(zoom_view(image, mask, side, rgb, dim=dim, style=style), side)], "mark"
    whole = to_canvas(marked_view(image, mask, side, rgb, dim=dim, style=style), side)
    if mode == "whole" or (mode == "auto" and frac >= AUTO_ZOOM_BELOW):
        return [whole], "mark"
    return [whole, to_canvas(zoom_view(image, mask, side, rgb, dim=dim, style=style), side)], "mark"


# ------------------------------------------------------------------------------------------------------------------ prompt
SHAPES = {"normal": "a noun phrase of 2 to 6 words: what it is, with its most obvious colour, material or kind (not a sentence)",
          # "short": the 'cut' pilot (job 4913334) wrote 6.1 words against your 4.2 and added details that were wrong ('blue sky with clouds' for a clear sky)
          "short": "a noun phrase of 2 to 4 words that names only the main thing or surface itself; add no details about what is on, in or around it"}
SHAPE = SHAPES["normal"]
TYPE_QUESTION = ("Is the visible region mainly (A) an object or several objects of one kind (a person, an animal, a vehicle, a sign, a building, a single tree), or (B) scenery or "
                 "a surface (sky, ground, floor, wall, ceiling, water, grass, road, a far-away tree line or mountain range)? Answer with the single letter A or B.")
SCENERY = ("If the region is scenery or a surface rather than an object (sky, ground, floor, wall, ceiling, water, grass, road, trees, mountains), name that scenery or "
           "surface itself, not the things next to it or in front of it. ")


def build_prompt(kind, n_views, color="red", examples=None, fill="magenta", shape="normal"):
    """The question that goes with the pictures of views_for. `examples` (default none) are shown as 'do not copy' style hints. `shape` picks the length of the
    caption asked for. The kinds cut_obj, cut_surf and type are the two-step variant: first ask whether the visible region is an object or scenery, then ask for a
    caption of that sort."""
    shown = (" Style examples (do NOT copy them, describe what you see): " + ", ".join('"%s"' % e for e in examples) + ".") if examples else ""
    form = SHAPES[shape]
    masked = (f"This picture shows ONE region cut out of a photo. The flat {fill} parts are masked out: they are not part of the region and must be ignored completely "
              f"(they only show where other things were).")
    if kind == "type":
        return f"{masked} {TYPE_QUESTION}"
    if kind == "cut_obj":
        return (f"{masked} Write a short caption for the object or objects shown: a noun phrase of 2 to 5 words with the object's most obvious colour, material or kind."
                f"{shown} Do not mention {fill}, masking, cut-outs, silhouettes, backgrounds or the picture. Answer with the caption only.")
    if kind == "cut_surf":
        return (f"{masked} Write a short caption for the scenery or surface itself: a noun phrase of 2 to 4 words with its most obvious colour or look. Name the surface "
                f"itself and not the things in front of it or next to it.{shown} Do not mention {fill}, masking, cut-outs, silhouettes, backgrounds or the picture. "
                f"Answer with the caption only.")
    if kind == "cut":
        return (f"{masked} Write a short caption for what the visible region itself is: {form}.{shown} {SCENERY}"
                f"Do not mention {fill}, masking, cut-outs, silhouettes, backgrounds or the picture. Answer with the caption only.")
    if kind == "cutwhole":
        return (f"Picture 1 shows ONE region cut out of a photo: the flat {fill} parts are masked out, are not part of the region and must be ignored completely. "
                f"Picture 2 is the whole photo with that same region outlined in {color}; it is only there so that you can see where the region is and what it belongs to. "
                f"Write a short caption for the region shown in picture 1 and nothing else: {form}.{shown} {SCENERY}"
                f"Do not describe the other parts of picture 2. Do not mention {fill}, masking, outlines, silhouettes, backgrounds or the pictures. Answer with the caption only.")
    if n_views == 2:
        intro = (f"Picture 1 is a whole image and picture 2 is a close-up of the same area. In both, one region is marked: everything outside it is darkened and "
                 f"its edge is outlined in {color}.")
    else:
        intro = f"In this picture one region is marked: everything outside it is darkened and its edge is outlined in {color}."
    return (f"{intro} Write a short caption for ONLY the marked region: {form}.{shown} {SCENERY}"
            "Do not mention the outline, the darkened area, a silhouette, a background or the picture. Answer with the caption only.")


def build_verify_prompt(kind, caption, fill="magenta", color="red"):
    """The yes/no question that checks a caption against the region (option 3): the same pictures as the captioner, then the caption, then 'Yes or No'."""
    cap = caption.replace('"', "'")
    if kind == "cutwhole":
        return (f"Picture 1 shows ONE region cut out of a photo: the flat {fill} parts are masked out and must be ignored completely. Picture 2 is the whole photo with that "
                f"region outlined in {color}, for context only. Proposed caption for the region in picture 1: \"{cap}\". Does this caption correctly say what the region in "
                f"picture 1 is, without naming something else? Answer with only Yes or No.")
    return (f"This picture shows ONE region cut out of a photo. The flat {fill} parts are masked out and must be ignored completely. Proposed caption for the visible region: "
            f"\"{cap}\". Does this caption correctly say what the visible region itself is (its main object or surface), without naming something else? "
            f"Answer with only Yes or No.")


def chat_text(user_text, n_images):
    """Qwen2-VL's chat format written out (the processor then expands each <|image_pad|> to the right number of tokens). Written here instead of taken
    from a chat_template file so that it does not depend on which transformers version reads which file; tests compare it with the shipped template."""
    vis = "".join((f"Picture {k + 1}: " if n_images > 1 else "") + "<|vision_start|><|image_pad|><|vision_end|>" for k in range(n_images))
    return f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{vis}{user_text}<|im_end|>\n<|im_start|>assistant\n"


_PREFIX = re.compile(r"^(caption|answer|label)\s*:\s*", re.IGNORECASE)


def tidy(raw):
    """The model's answer as a caption: first line, no quotes or final full stop, lower case, the pipeline's own boilerplate cleaning (data/caption_segmentation.py)."""
    from data.caption_segmentation import clean_caption_short
    t = (raw or "").strip().splitlines()[0].strip() if (raw or "").strip() else ""
    t = _PREFIX.sub("", t).strip().strip("\"'`").strip()
    t = clean_caption_short(t)
    return re.sub(r"\s+", " ", t).strip(" .,").lower()


def judge_text(text):
    """Reasons this caption is not usable: the pipeline's rules (data/caption_rules.py) plus talk about the marking. Empty list = usable."""
    from data.caption_rules import rule_reasons
    from data.caption_rules import FUNCTION_WORDS
    reasons = list(rule_reasons(text))
    if text and MARKING.search(text):
        reasons.append("marking")
    if text and not any(w not in FUNCTION_WORDS for w in re.findall(r"[a-z][a-z'-]*", text.lower())):
        reasons.append("no_content")                       # "the", "an", "of the": words but nothing named (the first self-check answered "The" for a sky)
    return reasons


def selfcheck_cases():
    """Three synthetic pictures whose marked region has an obvious name: [(label, image, mask, words that name it)]."""
    from PIL import Image, ImageDraw
    cases = []
    im = Image.new("RGB", (640, 480), (120, 120, 120)); ImageDraw.Draw(im).rectangle((200, 150, 440, 330), fill=(220, 20, 20))
    m = Image.new("L", im.size, 0); ImageDraw.Draw(m).rectangle((200, 150, 440, 330), fill=255)
    cases.append(("a red square on grey", im, m, ("red", "square", "rectangle", "box", "block")))
    im = Image.new("RGB", (640, 480), (90, 170, 90)); d = ImageDraw.Draw(im)
    for y in range(290):
        d.line((0, y, 640, y), fill=(110 + y // 6, 170 + y // 9, 235))
    d.ellipse((120, 60, 300, 130), fill=(250, 250, 250)); d.ellipse((380, 100, 560, 160), fill=(245, 245, 245))
    sky = Image.new("L", im.size, 0); ImageDraw.Draw(sky).rectangle((0, 0, 640, 289), fill=255)
    grass = Image.new("L", im.size, 0); ImageDraw.Draw(grass).rectangle((0, 290, 640, 480), fill=255)
    cases.append(("the sky above a green field", im, sky, ("sky", "blue", "cloud")))
    cases.append(("the green field under a sky", im, grass, ("grass", "green", "field", "lawn", "ground", "meadow")))
    return cases


# ------------------------------------------------------------------------------------------------------------------- model
def attn_choices(device, torch_version):
    """Attention implementations to try, best first. torch's fused attention ("sdpa") is asked for only on a GPU AND with torch >= 2.1.1: transformers 4.46 raises
    ImportError("PyTorch SDPA requirements in Transformers are not met. Please install torch>=2.1.1") for it on the cluster's torch 2.0.1 (the fetch job 4913289 failed
    this way for both dtypes). "eager" is the plain implementation and always works; it is what the vision tower of this model effectively uses anyway (it builds a dense mask)."""
    try:
        parts = tuple(int("".join(ch for ch in piece if ch.isdigit()) or 0) for piece in str(torch_version).split("+")[0].split(".")[:3])
    except ValueError:
        parts = (0,)
    return ["sdpa", "eager"] if (device == "cuda" and parts >= (2, 1, 1)) else ["eager"]


class ContextCaptioner:
    def __init__(self, device, local_dir=DEFAULT_DIR, dtype=None, side=DEFAULT_SIDE, views=DEFAULT_VIEWS, color="red", batch_size=DEFAULT_BATCH,
                 max_new_tokens=DEFAULT_MAX_NEW_TOKENS, examples=None, dim=DEFAULT_DIM, style="dim", fill="magenta", shape="normal", typed=False):
        import json
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        if views not in VIEW_MODES or color not in MARK_COLORS or style not in STYLES or fill not in FILLS or shape not in SHAPES:
            raise ValueError(f"views must be one of {VIEW_MODES}, color one of {sorted(MARK_COLORS)}, style one of {STYLES}, fill one of {sorted(FILLS)}, "
                             f"shape one of {sorted(SHAPES)}")
        if typed and views != "cut":
            raise ValueError("typed (the two-step object-or-scenery variant) works with views='cut' only")
        ready, reason = local_model_ready(local_dir)
        if not ready:
            raise FileNotFoundError(f"Local {PRESET['repo']} is not ready: {reason}.\nRun data/fetch_vlm.sh once (about 16 GB; it verifies the files, self-tests the model "
                                    f"and writes {MARKER}). Not falling back to the network on purpose.")
        with open(os.path.join(local_dir, MARKER)) as f:
            info = json.load(f)
        if not info.get("smoke_tested") and not os.environ.get("VLM_ALLOW_UNCHECKED"):
            raise RuntimeError(f"{local_dir}: files are verified but the self-check never passed (smoke_tested=false). Re-run data/fetch_vlm.sh "
                               "(or set VLM_ALLOW_UNCHECKED=1 for a test).")
        self.device, self.side, self.views, self.color, self.dim, self.style, self.fill = device, side, views, color, dim, style, fill
        self.shape, self.typed, self.last_types, self._yn = shape, bool(typed), [], None
        self.padded_batches = 0                                      # batches that needed padding: 0 by design (fixed-size pictures, one picture count per batch)
        self.batch_size, self.max_new_tokens, self.examples = max(1, batch_size), max_new_tokens, examples or DEFAULT_EXAMPLES
        name = os.environ.get("VLM_DTYPE") or info.get("dtype")
        if dtype is None:
            if name:
                dtype = getattr(torch, name)
            else:                                                    # same default as the judge: fp16 below compute capability 8 (V100), else bf16
                dtype = torch.float16 if (device == "cuda" and torch.cuda.get_device_capability()[0] < 8) else torch.bfloat16
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(local_dir, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"               # generation continues from the last real token, so pad on the left
        kwargs = {_dtype_kwarg(transformers.__version__): dtype, "low_cpu_mem_usage": True, "local_files_only": True}
        model, failures = None, []
        for impl in attn_choices(device, torch.__version__):
            try:
                model = Qwen2VLForConditionalGeneration.from_pretrained(local_dir, attn_implementation=impl, **kwargs)
                break
            except (ValueError, NotImplementedError, ImportError) as e:      # ImportError: transformers 4.46 refuses sdpa on torch < 2.1.1 (job 4913289)
                failures.append(f"{impl}: {type(e).__name__}: {str(e)[:120]}")
        if model is None:
            raise RuntimeError("Qwen2-VL could not be loaded with any attention implementation: " + "; ".join(failures))
        self.attn_implementation = model.config._attn_implementation
        print(f"[vlm] {PRESET['name']} loaded with {self.attn_implementation} attention in {str(dtype).replace('torch.', '')} on {device}", flush=True)
        self.model = model.to(device).eval()
        self.name = f"{PRESET['name']}@{PRESET['revision'][:8]}"
        self.profile = {"plan": 0.0, "model": 0.0}          # read by the progress line of data/caption_segmentation.stream_split

    # one forward/generate pass for a chunk of (index, views)
    def _generate(self, chunk, max_new_tokens=None):
        import torch
        texts = [chat_text(build_prompt(kind, len(imgs), self.color, self.examples, self.fill, self.shape), len(imgs)) for _, (imgs, kind) in chunk]
        flat = [im for _, (imgs, _) in chunk for im in imgs]
        inputs = self.processor(text=texts, images=flat, padding=True, return_tensors="pt").to(self.device)
        if not bool(inputs["attention_mask"].all()):
            self.padded_batches += 1
            if self.padded_batches == 1:
                print(f"[vlm] WARNING: a batch of {len(chunk)} needed padding although every picture has the same size (token counts: "
                      f"{sorted(set(inputs['attention_mask'].sum(dim=1).tolist()))}); padded batches are counted in .padded_batches", flush=True)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens or self.max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                                   pad_token_id=self.processor.tokenizer.pad_token_id)
        gen = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def _generate_safe(self, chunk, max_new_tokens=None):
        """_generate, but a batch that runs out of GPU memory is split in half and retried (down to one item) instead of ending the job."""
        import torch
        try:
            return self._generate(chunk, max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(chunk) == 1:
                raise
            mid = len(chunk) // 2
            print(f"[vlm] out of memory on a batch of {len(chunk)}; retrying as {mid} + {len(chunk) - mid}", flush=True)
            return self._generate_safe(chunk[:mid], max_new_tokens) + self._generate_safe(chunk[mid:], max_new_tokens)

    def raw_pairs(self, pairs):
        """Raw model answers, one per (image, mask) pair in order; None for an empty mask."""
        t0 = time.perf_counter()
        prepared = [views_for(image, mask, self.views, self.side, self.color, self.dim, self.style, self.fill) for image, mask in pairs]
        self.profile["plan"] += time.perf_counter() - t0
        t1 = time.perf_counter()
        self.last_types = [None] * len(pairs)
        if self.typed:                                           # two steps: is the visible region an object or scenery? then ask for that sort of caption
            letters = self._run([(v[0], "type") if v else None for v in prepared], max_new_tokens=2)
            kinds = []
            for i, (v, t) in enumerate(zip(prepared, letters)):
                if not v:
                    kinds.append(None)
                    continue
                surface = (t or "").strip().upper().startswith("B")
                self.last_types[i] = "scenery" if surface else "object"
                kinds.append((v[0], "cut_surf" if surface else "cut_obj"))
            prepared = kinds
        out = self._run(prepared)
        self.profile["model"] += time.perf_counter() - t1
        return out

    def _run(self, prepared, max_new_tokens=None):
        """Answers for a list of (pictures, prompt kind) or None. A batch holds only the same prompt kind and picture count: equal length, no padding."""
        groups = {}
        for i, v in enumerate(prepared):
            if v:
                groups.setdefault((v[1], len(v[0])), []).append((i, v))
        out = [None] * len(prepared)
        for key in sorted(groups):
            todo = groups[key]
            for k in range(0, len(todo), self.batch_size):
                chunk = todo[k:k + self.batch_size]
                for (i, _), text in zip(chunk, self._generate_safe(chunk, max_new_tokens)):
                    out[i] = text
        if self.device == "cuda":
            import torch
            torch.cuda.synchronize()
        return out

    # ------------------------------------------------------------------------------------------------------- the verifier (option 3)
    def _yes_no_ids(self):
        if self._yn is None:
            tok = self.processor.tokenizer

            def ids(words):
                found = []
                for w in words:
                    t = tok.encode(w, add_special_tokens=False)
                    if len(t) == 1 and t[0] not in found:
                        found.append(t[0])
                return found

            self._yn = (ids(["Yes", "yes", "YES"]), ids(["No", "no", "NO"]))
            if not self._yn[0] or not self._yn[1]:
                raise RuntimeError(f"cannot find single-token Yes/No ids in this tokenizer: {self._yn}")
        return self._yn

    def _verify_chunk(self, chunk):
        """P(yes) for a chunk of (index, pictures, kind, prompt text) whose prompts all have the same length: one forward pass, only the last position's scores are computed."""
        import torch
        flat = [im for it in chunk for im in it[1]]
        inputs = self.processor(text=[it[3] for it in chunk], images=flat, padding=True, return_tensors="pt").to(self.device)
        if not bool(inputs["attention_mask"].all()):
            self.padded_batches += 1
        head = self.model.lm_head

        class LastToken(torch.nn.Module):                         # the full vocabulary scores of every position would be gigabytes; only the last one is read
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, hidden):
                return self.inner(hidden[:, -1:, :])

        self.model.lm_head = LastToken(head)
        try:
            with torch.no_grad():
                logits = self.model(**inputs, use_cache=False).logits[:, -1, :].float()
        finally:
            self.model.lm_head = head
        lp = torch.log_softmax(logits, dim=-1)
        yes_ids, no_ids = self._yes_no_ids()
        return torch.sigmoid(torch.logsumexp(lp[:, yes_ids], dim=-1) - torch.logsumexp(lp[:, no_ids], dim=-1)).tolist()

    def _verify_safe(self, chunk):
        import torch
        try:
            return self._verify_chunk(chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(chunk) == 1:
                raise
            mid = len(chunk) // 2
            return self._verify_safe(chunk[:mid]) + self._verify_safe(chunk[mid:])

    def verify_pairs(self, triples, views="cut"):
        """P(yes) in [0, 1] per (image, mask, caption): does the caption correctly say what the region is, judged by the model looking at the region. None for an empty mask or
        an empty caption. Prompts are grouped by exact length so that nothing is padded."""
        tok = self.processor.tokenizer
        groups, out = {}, [None] * len(triples)
        for i, (image, mask, caption) in enumerate(triples):
            v = views_for(image, mask, views, self.side, self.color, self.dim, self.style, self.fill)
            if v is None or not caption or not caption.strip():
                continue
            imgs, kind = v
            text = chat_text(build_verify_prompt(kind, caption.strip(), self.fill, self.color), len(imgs))
            groups.setdefault((kind, len(imgs), len(tok(text)["input_ids"])), []).append((i, imgs, kind, text))
        for key in sorted(groups):
            todo = groups[key]
            for k in range(0, len(todo), self.batch_size):
                chunk = todo[k:k + self.batch_size]
                for it, p in zip(chunk, self._verify_safe(chunk)):
                    out[it[0]] = p
        return out

    def caption_pairs(self, pairs):
        """[(caption or None, reasons, raw)] per pair: the cleaned caption, why the rules reject it (empty = usable), and the model's own words."""
        results = []
        for raw in self.raw_pairs(pairs):
            if raw is None:
                results.append((None, ["empty_mask"], None))
                continue
            text = tidy(raw)
            results.append((text, judge_text(text), raw))
        return results

    # ------------------------------------------------------------------------------------------------------- self-check
    def selfcheck(self):
        """(ok, report): three synthetic pictures whose marked region has an obvious name. Passes when at least two of three are named right. Also reports whether a
        batch of two gives the same words as one at a time (padding must not change a greedy answer); that one is a warning, not a failure."""
        cases = selfcheck_cases()
        pairs = [(c[1], c[2]) for c in cases]
        results = self.caption_pairs(pairs)                                 # one batch (the first two share a picture count, the third has two pictures)
        singles = [self.caption_pairs([p])[0] for p in pairs]               # the same pictures one at a time
        passed, lines = 0, []
        for (label, _, _, words), (text, reasons, raw), (text1, _, raw1) in zip(cases, results, singles):
            hit = bool(text) and any(w in text for w in words)          # names the thing; whether the rules would keep it is printed beside it
            passed += hit
            lines.append(f"  {'ok  ' if hit else 'MISS'} {label}: batch {raw!r} -> {text!r} {reasons or ''} | alone {raw1!r}")
        same = [r[0] for r in results] == [r[0] for r in singles]
        lines.append(f"  batch vs one at a time: {'same words' if same else 'DIFFERENT words (a warning: fp16 rounding differs with the batch size; padding is excluded by design, padded batches this run: ' + str(self.padded_batches) + ')'}")
        ok = passed >= 2
        return ok, f"self-check: {passed}/3 pictures named correctly\n" + "\n".join(lines)

    def throughput(self, n=16):
        """Captions per second on synthetic pictures of the usual size, after a warm-up call."""
        import torch
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (1000, 750), (90, 90, 90)); ImageDraw.Draw(im).ellipse((300, 200, 520, 380), fill=(200, 60, 60))
        m = Image.new("L", im.size, 0); ImageDraw.Draw(m).ellipse((300, 200, 520, 380), fill=255)
        pairs = [(im, m)] * n
        self.raw_pairs(pairs[:self.batch_size])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.time()
        self.raw_pairs(pairs)
        return n / (time.time() - t)
