"""Model judges for generated captions: a "System 1" check, one forward pass and a probability, no text generation.

Each caption gets two yes/no questions (see QUESTIONS). A judge returns P(yes) for each (question, caption) pair:
  coherent    is it a coherent phrase naming or describing a physical object?   must be HIGH
  background  does it mention a background/surface/silhouette instead?          must be LOW
A caption is usable if the deterministic rules (data/caption_rules.py) pass AND the judge agrees at the thresholds.
Rules run first, so an obviously bad caption never costs a model call.

Two interchangeable backends, because the first may not run on every machine:

  JevSystem1   autotrust/JEV-9B, written to its model card: Qwen3.5-9B + LoRA adapter + a 24-slot head that outputs a
               calibrated distribution for typed decisions (here the "noul" yes/no type). It was trained and saved
               with transformers 5.16 / torch 2.13 and needs a recent stack (Python 3.10+); it will not load under
               transformers<5.
  LogitJudge   any instruction-tuned causal LM (Qwen2.5-*-Instruct presets): the prompt asks the question, and
               P(yes) is read from the next-token logits of "Yes" versus "No". Same single-forward-pass idea, runs on
               the existing transformers 4.x environment.

Both share the batching below: prompts are right-padded and the hidden state of each prompt's last REAL token is used, so
the answer does not depend on the padding. selfcheck() verifies that and that the judge separates obvious good captions
from obvious bad ones; the fetch step runs it before a model is declared ready.

Zero-shot caveat: neither model was trained for this exact task. Treat the thresholds as provisional until
data/judge_review.py has measured them against a human-labelled sample.
"""
import json
import math
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from data.caption_rules import RULE_VERSION, rule_reasons  # noqa: E402

QUESTIONS = {
    "coherent": "Is this caption a coherent English phrase that names or describes a physical object, "
                "such as 'a red coffee mug' or 'brown leather boots'?",
    "background": "Does this caption mention a background, backdrop, surface, silhouette, or empty space "
                  "instead of describing only the object?",
}
DEFAULT_THRESHOLDS = {"coherent_min": 0.5, "background_max": 0.5}
MAX_CAPTION_CHARS = 300

# Obvious cases for selfcheck(): (caption, should_be_coherent, mentions_background)
SELFCHECK_CASES = [
    ("a red coffee mug", True, False),
    ("brown leather boots", True, False),
    ("a wooden dining table", True, False),
    ("a cat on a black background", True, True),
    ("a dog against a dark backdrop", True, True),
    ("xq zzv the of 12 blorp yolk prote", False, False),
    ("companii Mooreierten Level terrorism yolk prote", False, False),
]


class LastTokenJudge:
    """Shared batching. Subclasses set .tok .backbone .device and implement _prompt() and _p_true()."""
    name = "judge"
    batch_size = 32
    max_tokens = 256

    def _prompt(self, question_id, caption):
        raise NotImplementedError

    def _p_true(self, hidden):
        raise NotImplementedError

    def _hidden_last(self, prompts):
        import torch
        enc = self.tok(prompts, return_tensors="pt", padding=True, truncation=True,
                       max_length=self.max_tokens, add_special_tokens=False)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            states = self.backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        last = enc["attention_mask"].sum(dim=1) - 1            # index of each prompt's last real token (right padding)
        return states[torch.arange(states.size(0), device=states.device), last].float()

    def p_true(self, pairs):
        """pairs: [(question_id, caption)] -> [P(yes)] in the same order."""
        prompts = [self._prompt(q, c[:MAX_CAPTION_CHARS]) for q, c in pairs]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))      # similar lengths together = less padding
        out = [0.0] * len(prompts)
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            probs = self._p_true(self._hidden_last([prompts[i] for i in idx]))
            for i, p in zip(idx, probs):
                out[i] = float(p)
        return out

    def selfcheck(self):
        """(ok, report). Batch-vs-single agreement, and separation of obvious good from obvious bad captions."""
        pairs = [(q, c) for c, _, _ in SELFCHECK_CASES for q in ("coherent", "background")]
        batched = self.p_true(pairs)
        singles = [self.p_true([p])[0] for p in pairs]
        bad = [x for x in batched + singles if not (math.isfinite(float(x)) and 0.0 <= float(x) <= 1.0)]
        if bad:      # comparisons with NaN are all False, which would read as "no problem"; fail explicitly (fp16 overflow is the usual cause)
            return False, (f"  PROBLEM: {len(bad)} of {len(batched) + len(singles)} probabilities are not numbers between 0 and 1 (e.g. {bad[0]}). "
                           f"The usual cause is fp16 overflow on a V100. bfloat16 does not overflow (but a V100 has no bf16 tensor cores, so it is slower); float32 needs 4 bytes per "
                           f"parameter, about 30 GB for a 7B model, which does not fit a 32 GB card. data/fetch_judge.py tries float16 then bfloat16 by itself.")
        worst = max(abs(a - b) for a, b in zip(batched, singles))
        res = {c: (batched[2 * i], batched[2 * i + 1]) for i, (c, _, _) in enumerate(SELFCHECK_CASES)}
        problems = []
        if worst > 0.05:
            problems.append(f"batched and single-prompt probabilities differ by {worst:.3f} (padding is leaking in)")
        good = [res[c][0] for c, coh, bg in SELFCHECK_CASES if coh and not bg]
        junk = [res[c][0] for c, coh, bg in SELFCHECK_CASES if not coh]
        if min(good) - max(junk) < 0.2:
            problems.append(f"'coherent' does not separate clean captions (min {min(good):.2f}) from nonsense (max {max(junk):.2f})")
        clean_bg = [res[c][1] for c, coh, bg in SELFCHECK_CASES if coh and not bg]
        with_bg = [res[c][1] for c, coh, bg in SELFCHECK_CASES if bg]
        if min(with_bg) - max(clean_bg) < 0.2:
            problems.append(f"'background' does not separate background captions (min {min(with_bg):.2f}) from clean ones (max {max(clean_bg):.2f})")
        lines = [f"  batch-vs-single max difference: {worst:.4f}"]
        for c, _, _ in SELFCHECK_CASES:
            lines.append(f"  p_coherent={res[c][0]:.2f} p_background={res[c][1]:.2f}  {c!r}")
        return (not problems), "\n".join(lines + [f"  PROBLEM: {p}" for p in problems])


class LogitJudge(LastTokenJudge):
    """Any local instruction-tuned causal LM; P(yes) from the next-token logits of 'Yes' vs 'No'."""
    SYSTEM = "You are a strict data-quality checker for image captions. Answer with a single word."

    def __init__(self, device, local_dir, dtype=None, batch_size=32):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from data.blip_local import _dtype_kwarg, local_model_ready
        ready, reason = local_model_ready(local_dir)
        if not ready:
            raise FileNotFoundError(f"Local judge model is not ready: {reason}. Run data/fetch_judge.sh first.")
        self.device, self.batch_size = device, batch_size
        self.name = "logit:" + os.path.basename(os.path.normpath(local_dir))
        self.tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
        self.tok.padding_side = "right"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if dtype is None:
            dtype = torch.float16 if device == "cuda" and torch.cuda.get_device_capability()[0] < 8 else (
                torch.bfloat16 if device == "cuda" else torch.float32)
        self.model = AutoModelForCausalLM.from_pretrained(
            local_dir, local_files_only=True, low_cpu_mem_usage=True, **{_dtype_kwarg(transformers.__version__): dtype}
        ).to(device).eval()
        self.backbone = self.model.model
        self.yes_id = self._single_token("Yes")
        self.no_id = self._single_token("No")

    def _single_token(self, word):
        ids = self.tok.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{word!r} is not a single token for this tokenizer ({ids}); pick another judge model")
        return ids[0]

    def _prompt(self, question_id, caption):
        messages = [{"role": "system", "content": self.SYSTEM},
                    {"role": "user", "content": f'Caption: "{caption}"\n\n{QUESTIONS[question_id]}\nAnswer with only Yes or No.'}]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _p_true(self, hidden):
        import torch
        logits = self.model.lm_head(hidden.to(self.model.lm_head.weight.dtype)).float()
        pair = torch.stack([logits[:, self.no_id], logits[:, self.yes_id]], dim=1)
        return torch.softmax(pair, dim=1)[:, 1].tolist()


class JevSystem1(LastTokenJudge):
    """autotrust/JEV-9B, following its model card ('Plain transformers + peft'): the adapter is merged into the base, the
    last real token's hidden state goes through the 24-slot head, the 'noul' slots (false, true) are temperature-scaled with
    the published calibration and soft-maxed."""

    def __init__(self, device, local_dir, dtype=None, batch_size=16):
        import torch
        import transformers
        from peft import PeftModel
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from data.blip_local import _dtype_kwarg, local_model_ready
        ready, reason = local_model_ready(local_dir)
        if not ready:
            raise FileNotFoundError(f"Local JEV copy is not ready: {reason}. Run data/fetch_judge.sh first.")
        self.device, self.batch_size, self.name = device, batch_size, "jev-9b"
        self.tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
        self.tok.padding_side = "right"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if dtype is None:
            dtype = torch.float16 if device == "cuda" and torch.cuda.get_device_capability()[0] < 8 else torch.bfloat16
        base = AutoModelForCausalLM.from_pretrained(
            local_dir, local_files_only=True, low_cpu_mem_usage=True, **{_dtype_kwarg(transformers.__version__): dtype}
        ).to(device)
        model = PeftModel.from_pretrained(base, local_dir, subfolder="adapter").merge_and_unload().eval()
        self.backbone = model.model
        head = load_file(os.path.join(local_dir, "head.safetensors"))
        with open(os.path.join(local_dir, "judge_config.json")) as f:
            start, stop = json.load(f)["slots"]["ranges"]["noul"]
        with open(os.path.join(local_dir, "calibration.json")) as f:
            self.temperature = json.load(f)["per_kind"]["noul"]
        self.W = head["proj.weight"][start:stop].to(device).float()      # (2, hidden): rows are false, true
        self.b = head["proj.bias"][start:stop].to(device).float()

    def _prompt(self, question_id, caption):
        return (f"[kind] noul\n[state] Caption: \"{caption}\"\n[question] {QUESTIONS[question_id]}\n"
                f"[options]\nfalse\ntrue\n[decision]:")

    def _p_true(self, hidden):
        import torch
        z = (hidden @ self.W.T + self.b) / self.temperature
        return torch.softmax(z, dim=1)[:, 1].tolist()

    def selfcheck(self):
        """Adds the model card's published example to the generic checks: 'a customer wants a refund' must come out ~0.99."""
        ok, report = super().selfcheck()
        prompt = ("[kind] noul\n[state] Customer says the parcel arrived damaged and wants their money back.\n"
                  "[question] Is the customer asking for a refund?\n[options]\nfalse\ntrue\n[decision]:")
        p = self._p_true(self._hidden_last([prompt]))[0]
        line = f"  model card example (published P(true)=0.991): {p:.3f}"
        if p < 0.9:
            return False, report + "\n" + line + "\n  PROBLEM: does not reproduce the model card example, so the load, dtype, or head is wrong"
        return ok, report + "\n" + line


def _keep_jev(name):
    top = name.split("/")[0]
    if "/" not in name:
        return name not in (".gitattributes", "README.md")
    return top == "adapter" and name != "adapter/README.md"       # skip vl/, adapter_vllm/, reports/, videos/, assets/


def _keep_plain(name):
    return name not in (".gitattributes", "README.md")


# Pinned revisions, so a local copy is reproducible. All Apache-2.0.
PRESETS = {
    "jev-9b": {"repo": "autotrust/JEV-9B", "revision": "7ac669b8fb476ba926491e3d1c39f9330d68dbed", "backend": "jev", "keep": _keep_jev},
    "qwen2.5-7b": {"repo": "Qwen/Qwen2.5-7B-Instruct", "revision": "a09a35458c702b33eeacc393d103063234e8bc28", "backend": "logit", "keep": _keep_plain},
    "qwen2.5-1.5b": {"repo": "Qwen/Qwen2.5-1.5B-Instruct", "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "backend": "logit", "keep": _keep_plain},
    "qwen2.5-0.5b": {"repo": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "7ae557604adf67be50417f59c2c2f167def9a775", "backend": "logit", "keep": _keep_plain},
}


def default_dir(preset):
    """scratch/models/judge-<preset> on the cluster, <repo>/assets/judge-<preset> elsewhere (see blip_local.default_model_dir); JUDGE_LOCAL_DIR overrides."""
    from data.blip_local import default_model_dir
    return os.environ.get("JUDGE_LOCAL_DIR") or default_model_dir("judge-" + preset)


def load_judge(backend, local_dir, device, dtype=None, batch_size=None):
    kw = {} if batch_size is None else {"batch_size": batch_size}
    forced = os.environ.get("JUDGE_DTYPE")          # float16 | bfloat16 | float32; the default is fp16 below sm_80 (V100), bf16 above
    if dtype is None and forced:
        import torch
        if forced not in ("float16", "bfloat16", "float32"):
            raise ValueError(f"JUDGE_DTYPE must be float16, bfloat16 or float32 (got {forced!r})")
        dtype = getattr(torch, forced)
    if backend == "jev":
        return JevSystem1(device, local_dir, dtype, **kw)
    if backend == "logit":
        return LogitJudge(device, local_dir, dtype, **kw)
    raise ValueError(f"unknown backend {backend!r}")


def judge_captions(judge, texts, thresholds=None):
    """One verdict per caption: {ok, reasons, p_coherent, p_background}. Rules first; the judge sees only what passes them."""
    thr = dict(DEFAULT_THRESHOLDS, **(thresholds or {}))
    verdicts = [None] * len(texts)
    todo = []
    for i, t in enumerate(texts):
        reasons = rule_reasons(t)
        if reasons:
            verdicts[i] = {"ok": False, "reasons": reasons, "p_coherent": None, "p_background": None}
        else:
            todo.append(i)
    if todo:
        probs = judge.p_true([(q, texts[i]) for i in todo for q in ("coherent", "background")])
        for k, i in enumerate(todo):
            pc, pb = probs[2 * k], probs[2 * k + 1]
            if not (math.isfinite(pc) and math.isfinite(pb)):
                verdicts[i] = {"ok": False, "reasons": ["judge_error"], "p_coherent": None, "p_background": None}      # never keep what could not be scored
                continue
            reasons = []
            if not pc >= thr["coherent_min"]:
                reasons.append("judge_incoherent")
            if not pb <= thr["background_max"]:
                reasons.append("judge_background")
            verdicts[i] = {"ok": not reasons, "reasons": reasons, "p_coherent": round(pc, 4), "p_background": round(pb, 4)}
    return verdicts
