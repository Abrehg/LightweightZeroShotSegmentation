"""Local copy of the captioning model (InstructBLIP flan-t5-xl): where it lives, whether it is ready, how to load it.

Same idea as the CLIP tokenizer under assets/clip_tokenizer: download once, then every later load reads from disk and
never touches the network. The difference is the single-writer rule is enforced harder here. The model is 16 GB and
captioning runs as a 30-task array, so a task that found the directory missing and quietly downloaded would be 30
simultaneous 16 GB downloads. load_blip() therefore never falls back to the network: if the local copy is not ready it
stops and says which command to run (data/fetch_blip.sh).

"Ready" means data/fetch_blip.py finished and wrote LOCAL_MODEL.json after verifying every file's size and checksum.
"""
import json
import os
SCRATCH_ROOT = os.environ.get("SCRATCH") or os.path.join(os.environ.get("CLUSTER_HOME", ""), "scratch")   # the cluster home comes from .secrets.env (see README)

MODEL_ID = "Salesforce/instructblip-flan-t5-xl"
# A specific commit, so the local copy is reproducible. Override with --revision on fetch_blip.py.
PINNED_REVISION = "bf9bd58cb3bb06e88c03b80f9cc346b90094bc6d"
MARKER = "LOCAL_MODEL.json"

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The model copies are about 16 GB (captioner) and 15 GB (judge); the home area's quota is about 10 GB, so on the cluster they live on scratch. That folder is
# used whenever it exists (MODELS_DIR overrides it); on a laptop or in a test the copy goes under <repo>/assets as before. BLIP_LOCAL_DIR / JUDGE_LOCAL_DIR
# still name an exact directory.
SCRATCH_MODELS_DIR = os.environ.get("MODELS_DIR") or os.path.join(SCRATCH_ROOT, "models")


def default_model_dir(name):
    base = SCRATCH_MODELS_DIR if os.path.isdir(SCRATCH_MODELS_DIR) else os.path.join(REPO_ROOT, "assets")
    return os.path.join(base, name)


DEFAULT_LOCAL_DIR = os.environ.get("BLIP_LOCAL_DIR") or default_model_dir("instructblip-flan-t5-xl")


def local_model_ready(local_dir=DEFAULT_LOCAL_DIR):
    """(ready, reason). Ready only if the verified marker exists and the weight shards it lists are still there."""
    marker = os.path.join(local_dir, MARKER)
    if not os.path.exists(marker):
        return False, f"{marker} not found (the local copy was never fetched, or the fetch did not finish verifying)"
    try:
        with open(marker) as f:
            info = json.load(f)
    except (OSError, ValueError) as e:
        return False, f"{marker} unreadable ({e})"
    if not info.get("verified"):
        return False, f"{marker} says the copy is not verified"
    for rel, size in info.get("files", {}).items():
        path = os.path.join(local_dir, rel)
        if not os.path.exists(path) or os.path.getsize(path) != size:
            return False, f"{rel} is missing or its size changed since verification"
    return True, "ok"


def _dtype_kwarg(transformers_version):
    """transformers renamed torch_dtype to dtype in 4.56; pass whichever this install understands."""
    parts = []
    for piece in transformers_version.split(".")[:2]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return "dtype" if tuple(parts) >= (4, 56) else "torch_dtype"


def load_blip(device, local_dir=DEFAULT_LOCAL_DIR):
    """Returns (processor, model, compute_dtype), all loaded offline from local_dir."""
    import torch
    import transformers
    from transformers import InstructBlipForConditionalGeneration, InstructBlipProcessor

    ready, reason = local_model_ready(local_dir)
    if not ready:
        raise FileNotFoundError(
            f"Local {MODEL_ID} is not ready: {reason}.\n"
            f"Run data/fetch_blip.sh once (it downloads about 16 GB, verifies it, and writes {MARKER}) "
            f"and then resubmit. Not falling back to the network on purpose."
        )

    # fp16 on pre-Ampere GPUs (V100 has no bf16 tensor cores), bf16 everywhere else.
    if device == "cuda" and torch.cuda.get_device_capability()[0] < 8:
        compute_dtype = torch.float16
    else:
        compute_dtype = torch.bfloat16

    kwargs = {_dtype_kwarg(transformers.__version__): compute_dtype, "low_cpu_mem_usage": True, "local_files_only": True}
    processor = InstructBlipProcessor.from_pretrained(local_dir, use_fast=False, local_files_only=True)
    try:
        # sdpa is only a hint; some transformers versions reject it for the T5 half of this model.
        model = InstructBlipForConditionalGeneration.from_pretrained(
            local_dir, attn_implementation="sdpa" if device == "cuda" else "eager", **kwargs)
    except (ValueError, NotImplementedError):
        model = InstructBlipForConditionalGeneration.from_pretrained(local_dir, attn_implementation="eager", **kwargs)
    return processor, model.to(device).eval(), compute_dtype
