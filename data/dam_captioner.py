"""DAM-3B (NVIDIA's "Describe Anything" model) as a region captioner (CHANGES.md 7zzzl). Unlike the captioners tried before, it is given the image AND the mask, not a redrawn picture of
the region. A candidate to replace the first captioner (InstructBLIP on the cut-out). Same interface as context_captioner.ContextCaptioner (caption_pairs, selfcheck, throughput), so
`data/recaption_rejected.py pilot --backend dam` compares it on the reviewed masks.

The model's code comes with its weights (trust_remote_code): data/fetch_dam.py pins one commit, checks every file, and rewrites the one statement Python 3.9 (segEnv) cannot parse in the
LOCAL copy (the downloaded file stays beside it as llava_llama.py.orig). License of the weights: NVIDIA Noncommercial (research use).
"""
import json
import os
import shutil
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.blip_local import MARKER, default_model_dir, local_model_ready  # noqa: E402
from data.context_captioner import ContextCaptioner, selfcheck_cases  # noqa: E402

PRESET = {"repo": "nvidia/DAM-3B-Self-Contained", "revision": "503eff61db0f489c606b204d6f05cb6c5dbf5486", "name": "dam-3b"}
DEFAULT_DIR = os.environ.get("DAM_LOCAL_DIR") or default_model_dir("dam-3b")

# The model was trained to write long descriptions; whether it keeps to a short answer when asked is what the pilot shows. Three ways of asking:
PROMPTS = {
    "name": "<image>\nName the object or surface in the masked region with a short noun phrase of at most five words.",
    "what": "<image>\nWhat is in the masked region? Answer in a few words.",
    "sentence": "<image>\nDescribe the masked region in one short sentence.",
}
MAX_NEW_TOKENS = {"name": 16, "what": 16, "sentence": 40}

# ------------------------------------------------------------------------------------------------------------------- the Python 3.9 patch
CODE_FILE = "llava_llama.py"
PATCH_MARK = "# PATCHED for Python 3.9 by data/dam_captioner.py; the downloaded file is beside this one as llava_llama.py.orig\n"
PATCHES = [('        match interpolate_mode:\n            case "linear":\n', '        if interpolate_mode == "linear":\n            if True:\n'),
           ('            case _:\n', '        else:\n')]


def patched_source(source):
    for old, new in PATCHES:
        if source.count(old) != 1:
            raise RuntimeError(f"{CODE_FILE}: expected exactly one {old.strip()!r}: this is not the pinned revision")
        source = source.replace(old, new)
    return PATCH_MARK + source


def keep_original(dest):
    """llava_llama.py.orig = the file as downloaded (the one the Hub's checksum is of). Refreshed whenever llava_llama.py is unpatched, i.e. newly downloaded."""
    path = os.path.join(dest, CODE_FILE)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            head = f.read(len(PATCH_MARK))
        if head != PATCH_MARK:
            shutil.copyfile(path, path + ".orig")


def apply_patch(dest):
    path = os.path.join(dest, CODE_FILE)
    with open(path + ".orig", encoding="utf-8") as f:
        source = f.read()
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(patched_source(source))
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------------------------------------------------------- model
class DamCaptioner:
    name = f"{PRESET['name']}@{PRESET['revision'][:8]}"
    typed, padded_batches, batch_size = False, 0, 1          # one mask per call (the model's own helper takes one picture per prompt)

    def __init__(self, device, local_dir=DEFAULT_DIR, prompt="name", max_new_tokens=None):
        if prompt not in PROMPTS:
            raise ValueError(f"prompt must be one of {sorted(PROMPTS)}")
        ready, reason = local_model_ready(local_dir)
        if not ready:
            raise FileNotFoundError(f"Local {PRESET['repo']} is not ready: {reason}.\nRun data/fetch_dam.py (data/dam_pilot.sh does) on a node with network access. "
                                    "Not falling back to the network on purpose.")
        with open(os.path.join(local_dir, MARKER)) as f:
            info = json.load(f)
        if not info.get("smoke_tested") and not os.environ.get("DAM_ALLOW_UNCHECKED"):
            raise RuntimeError(f"{local_dir}: files are verified but the self-check never passed. Re-run data/fetch_dam.py (or set DAM_ALLOW_UNCHECKED=1 for a test).")
        import torch
        from transformers import AutoModel
        model = AutoModel.from_pretrained(local_dir, trust_remote_code=True, torch_dtype=torch.float16, local_files_only=True)
        model = model.to(device).eval()          # BEFORE init_dam: init_dam makes the model a child of its own child, and moving or .eval() afterwards would recurse for ever
        self.dam = model.init_dam(conv_mode="v1", prompt_mode="full+focal_crop")
        self.device, self.prompt, self.max_new_tokens = device, prompt, max_new_tokens
        print(f"[dam] {PRESET['name']} loaded on {device} (float16)", flush=True)

    def describe(self):
        return f"prompt {self.prompt!r}: {PROMPTS[self.prompt].splitlines()[-1]!r}"

    def raw_pairs(self, pairs):
        """The model's own words for each (RGB image, 'L' mask) pair, None for an empty mask."""
        out = []
        tokens = self.max_new_tokens or MAX_NEW_TOKENS[self.prompt]
        for image, mask in pairs:
            if mask.getbbox() is None:
                out.append(None)
                continue
            # temperature 0 = greedy (the model's helper turns sampling off); it returns a generator even without streaming
            out.append("".join(self.dam.get_description(image, mask, PROMPTS[self.prompt], temperature=0, top_p=1.0, num_beams=1, max_new_tokens=tokens)))
        return out

    caption_pairs = ContextCaptioner.caption_pairs          # the same cleaning and rules as every other captioner
    throughput = ContextCaptioner.throughput

    def selfcheck(self):
        """(ok, report): the three synthetic pictures of the other captioner. Passes when every picture gets words and at least one is named right: the job of this check is to
        show that the patched model loads, sees the mask and writes text. Quality is what the pilot measures."""
        cases = selfcheck_cases()
        results = self.caption_pairs([(c[1], c[2]) for c in cases])
        hits, worded, lines = 0, 0, []
        for (label, _, _, words), (text, reasons, raw) in zip(cases, results):
            hit = bool(text) and any(w in text for w in words)
            hits, worded = hits + hit, worded + bool(text)
            lines.append(f"  {'ok  ' if hit else 'MISS'} {label}: {raw!r} -> {text!r} {reasons or ''}")
        ok = worded == len(cases) and hits >= 1
        return ok, f"self-check: {hits}/{len(cases)} pictures named right, {worded}/{len(cases)} answered\n" + "\n".join(lines)
