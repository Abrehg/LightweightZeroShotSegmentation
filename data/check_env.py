"""List everything the segmentation stages need from the current Python environment, all at once.

A preflight that imports packages one by one stops at the first missing one, and a version that is too old fails later and
more obscurely (after a 16 GB download). This prints every package with its installed version and what is required,
then exits 1 if anything is missing or too old.

    python data/check_env.py --need blip          # captioning: data/fetch_blip.sh, data/caption_segmentation.sh
    python data/check_env.py --need judge         # caption judge (Qwen backend): data/fetch_judge.sh, data/judge_captions.sh
    python data/check_env.py --need vlm           # Qwen2-VL captioner: data/fetch_vlm.sh, data/recaption_rejected.sh (the recaption stage)
    python data/check_env.py --need florence      # Florence-2 region captioner (option 6, a trial): needs timm and einops besides transformers
    python data/check_env.py --need jev           # JEV-9B backend (needs a newer environment than the Qwen backend)
    python data/check_env.py --need tokenize      # the tokenize step (works on the old visEnv)
    python data/check_env.py --need pack          # finalize / verify / training loader

transformers 4.46 is the floor because InstructBLIP is loaded with attn_implementation= (added in 4.36) and the Qwen2.5 judge
needs the `qwen2` architecture (added in 4.37). transformers 4.33 (the version in visEnv) has neither. Needs only the standard
library; nothing is installed or changed.
"""
import argparse
import importlib
import importlib.metadata as md
import sys

# need -> list of (distribution name, import name, minimum, below, why)
COMMON = [
    ("torch", "torch", "2.0", None, "model inference"),
    ("numpy", "numpy", "1.23", None, "arrays"),
    ("Pillow", "PIL", "9.0", None, "image decoding"),
    ("huggingface_hub", "huggingface_hub", "0.23", None, "offline model files"),
    ("safetensors", "safetensors", "0.4", None, "weights"),
]
NEEDS = {
    "blip": COMMON + [
        ("transformers", "transformers", "4.46", "5", "InstructBLIP with attn_implementation= (visEnv's 4.33 raises TypeError)"),
        ("tokenizers", "tokenizers", "0.20", None, "required by transformers 4.46"),
        ("accelerate", "accelerate", "0.26", None, "low_cpu_mem_usage=True (loads 16 GB without a 2x memory spike)"),
        ("sentencepiece", "sentencepiece", "0.1.97", None, "T5 tokenizer"),
        ("protobuf", "google.protobuf", "3.20", None, "sentencepiece/T5 conversion"),
    ],
    "judge": COMMON + [
        ("transformers", "transformers", "4.46", "5", "Qwen2.5 needs the qwen2 architecture (4.37+); visEnv's 4.33 raises KeyError 'qwen2'"),
        ("tokenizers", "tokenizers", "0.20", None, "required by transformers 4.46"),
        ("accelerate", "accelerate", "0.26", None, "low_cpu_mem_usage=True"),
    ],
    "vlm": COMMON + [
        ("transformers", "transformers", "4.45", "5", "Qwen2-VL needs the qwen2_vl architecture (4.45+); Qwen2.5-VL would need 4.49"),
        ("tokenizers", "tokenizers", "0.20", None, "required by transformers 4.46"),
        ("accelerate", "accelerate", "0.26", None, "low_cpu_mem_usage=True"),
    ],
    "florence": COMMON + [
        ("transformers", "transformers", "4.41", "5", "Florence-2 ships its own modeling code (trust_remote_code) written for transformers 4.3x/4.4x"),
        ("timm", "timm", "0.9", None, "its image encoder (DaViT) is built with timm"),
        ("einops", "einops", "0.6", None, "imported by its modeling code"),
    ],
    "jev": COMMON + [
        ("transformers", "transformers", "5.16", None, "JEV-9B model card: Qwen3.5 architecture"),
        ("peft", "peft", "0.13", None, "merges the JEV LoRA adapter"),
        ("accelerate", "accelerate", "0.26", None, "low_cpu_mem_usage=True"),
    ],
    # tokenize only needs the CLIP tokenizer, which gives identical ids on transformers 4.33 and 4.46 (checked on 3,019 strings)
    "tokenize": [("torch", "torch", "2.0", None, "models/clip_model.py"), ("numpy", "numpy", "1.23", None, "arrays"),
                 ("transformers", "transformers", "4.33", "5", "CLIPTokenizer"), ("Pillow", "PIL", "9.0", None, "imported by the shard reader")],
    "pack": [("torch", "torch", "2.0", None, "loader"), ("numpy", "numpy", "1.23", None, "pack index"),
             ("Pillow", "PIL", "9.0", None, "image decoding"), ("datasets", "datasets", "2.0", None, "imported by data/custom400m.py")],
}


# Version numbers do not prove the packages work together: accelerate 1.10.0 declares torch>=2.0 but imports torch.distributed.device_mesh
# (torch 2.2+), so with torch 2.0.1 it passed the version table and then failed when transformers imported it. These statements are run for real.
IMPORT_PROBES = {
    "blip": [("accelerate", "import accelerate"),
             ("InstructBLIP", "from transformers import InstructBlipForConditionalGeneration, InstructBlipProcessor")],
    "judge": [("accelerate", "import accelerate"),
              ("causal LM loader", "from transformers import AutoModelForCausalLM, AutoTokenizer")],
    "florence": [("timm", "import timm"), ("einops", "import einops")],
    "vlm": [("accelerate", "import accelerate"),
            ("Qwen2-VL", "from transformers import AutoProcessor, Qwen2VLForConditionalGeneration")],
}


def probe(statement):
    """None if the statement runs, otherwise the deepest underlying error as 'Type: message'."""
    try:
        exec(statement, {})
        return None
    except Exception as e:  # noqa: BLE001
        while (e.__cause__ or e.__context__) is not None:
            e = e.__cause__ or e.__context__
        return f"{type(e).__name__}: {e}"


def installed_version(dist, module):
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        pass
    try:
        return str(importlib.import_module(module).__version__)      # conda builds without a dist-info (e.g. some torch builds)
    except ImportError:
        return None
    except AttributeError:
        return "unknown"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--need", required=True, choices=sorted(NEEDS))
    args = p.parse_args()
    try:
        from packaging.version import Version
    except ImportError:
        Version = None

    print(f"python {sys.version.split()[0]} at {sys.executable}")
    if args.need == "jev" and sys.version_info < (3, 10):
        print("  PROBLEM  JEV-9B needs Python 3.10 or newer")
    bad = []
    for dist, module, lo, hi, why in NEEDS[args.need]:
        v = installed_version(dist, module)
        need = f">={lo}" + (f",<{hi}" if hi else "")
        if v is None:
            status = "MISSING"
        elif v == "unknown" or Version is None:
            status = "ok (version unreadable)"
        else:
            try:
                ok = Version(v) >= Version(lo) and (hi is None or Version(v) < Version(hi))
            except Exception:  # noqa: BLE001
                ok = True
            status = "ok" if ok else "TOO OLD" if Version(v) < Version(lo) else "TOO NEW"
        if not status.startswith("ok"):
            bad.append((dist, v, need, why, status))
        print(f"  {dist:16s} {v or '-':12s} needs {need:10s} {status:8s} {'' if status.startswith('ok') else why}")
    for label, statement in IMPORT_PROBES.get(args.need, []):
        err = probe(statement)
        print(f"  import test: {label:17s} " + ("ok" if err is None else f"FAILS  {err}"))
        if err is not None:
            bad.append((label, None, "imports", "the packages are installed but do not work together; see the error above", "import fails"))
    try:
        import torch
        print(f"  torch.cuda.is_available() = {torch.cuda.is_available()}  (False is normal on a login node)")
    except Exception:  # noqa: BLE001
        pass
    if bad:
        print(f"\n{len(bad)} problem(s): " + ", ".join(f"{d} ({s.lower()})" for d, _, _, _, s in bad))
        print("See CHANGES.md 7g for the install commands; do not upgrade the training environment in place.")
        sys.exit(1)
    print("\nenvironment OK for --need " + args.need)


if __name__ == "__main__":
    main()
