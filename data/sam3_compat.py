"""Lets `import sam3` find what it expects on a PyTorch that is older than SAM 3 was written for (CHANGES.md 7zzs).

The AiMOS cluster (ppc64le) has IBM's rocketce PyTorch, 2.1.2 at best, and no Triton. SAM 3 asks for PyTorch 2.7 and imports things that do not exist there:
  1. `torch.nn.attention` (`sdpa_kernel`, `SDPBackend`; torch 2.3 and later): used to choose the attention kernel. Replaced by the older flag switches of `torch.backends.cuda`.
     A V100 (compute capability 7.0) cannot run the flash kernel, so a request for the flash kernel alone also enables the memory-efficient and math kernels.
  2. `torch.compiler.is_dynamo_compiling`: used while tracing for torch.compile, which is never used here: it answers False.
  3. `torch.utils._pytree.register_pytree_node` (torch 2.2 and later; 2.1 calls it `_register_pytree_node`, same three positional arguments): sam3/model/data_misc.py registers its NestedTensor
     with it at import (job 4938220). Aliased to the old name; any newer keyword arguments are dropped.
  4. `pycocotools` and `psutil`: imported at module level by sam3/train/masks_ops.py (mask run-length encoding) and sam3/model/sam3_video_predictor.py (a parent-process check), both
     reached by `import sam3` although only video code calls them (job 4938223: 'No module named pycocotools'; the script data/sam3_env.sh installs the real ones when it can). If one is
     still missing, a stub stands in whose every attribute raises a clear error when USED.
  5. `bf16_import_guard()`: sam3/model/sam3_video_inference.py (and the multiplex modules) build `torch.autocast(device_type="cuda", dtype=torch.bfloat16)` as method DECORATORS, i.e. when the
     class is defined at import; torch 2.1.2 raises 'Current CUDA Device does not support bfloat16' there on a V100 (job 4938226). Inside the guard `torch.cuda.is_bf16_supported()` answers
     True, only while `import sam3` runs; those decorated methods are video code that image prompting never calls (and a V100 still cannot run bf16: the generator's dtype is fp32 or fp16).
  6. `patch_fused_mlp()` (AFTER `import sam3`): the vision transformer's MLP (sam3/model/vitdet.py `Mlp.forward`) calls `sam3.perflib.fused.addmm_act`, which casts the activations, weight and bias
     to bfloat16 UNCONDITIONALLY and returns bf16; the next layer, fc2, has fp32 weights, so the model only runs under bf16 autocast (where fc2 is cast too), and fails in fp32 or on a V100 with
     'mat1 and mat2 must have the same dtype, but got BFloat16 and Float' (job 4938227). The replacement computes `activation(F.linear(x, W, b))` in the dtype of the input (so fp32 stays fp32,
     autocast gives the autocast dtype). The fused CUDA op applies GELU in its own kernel (cuBLASLt's epilogue); the replacement uses the module's exact GELU, the activation the model declares:
     a difference far below bf16 rounding.
  7. `triton`: imported at the top of sam3/model/edt.py for the video tracker's distance transform. A stub that lets the module load; calling a kernel raises a clear error. Image prompting
     never calls it. The stub has a proper module spec (torch 2.1.2's own CUDA start-up calls importlib.util.find_spec("triton"), which raises 'triton.__spec__ is None' for a module without
     one: job 4938207), CUDA is initialised BEFORE the stub is added (so torch's start-up sees a machine without Triton, as it is), and drop_triton_stub() removes it from sys.modules once
     `import sam3` is done (edt.py keeps its own references), so torch never sees a Triton it cannot use.
Nothing is patched when the real thing exists (a modern torch: this module then changes nothing), and only these names are touched: no model code, no weights, no numerics.
That makes `import sam3` possible; it does NOT prove the model computes the same numbers as on PyTorch 2.7 (the pilot's agreement with the dataset's masks is the check, see data/sam3_labels.py).

    import sam3_compat; applied = sam3_compat.install()          # before `import sam3`
"""
import contextlib
import enum
import sys
import types


def _missing(name):
    try:
        __import__(name)
        return False
    except Exception:                                                    # noqa: BLE001  any failure to import means 'not usable here'
        return True


class _SDPBackend(enum.IntEnum):
    ERROR = -1
    MATH = 0
    FLASH_ATTENTION = 1
    EFFICIENT_ATTENTION = 2
    CUDNN_ATTENTION = 3


def _make_sdpa_kernel(torch, SDPBackend):
    cuda = torch.backends.cuda

    @contextlib.contextmanager
    def sdpa_kernel(backends, set_priority=False):                       # noqa: ARG001  (priority is a newer feature; ignored)
        wanted = set(backends) if isinstance(backends, (list, tuple, set, frozenset)) else {backends}
        flash, eff, math = SDPBackend.FLASH_ATTENTION in wanted, SDPBackend.EFFICIENT_ATTENTION in wanted, SDPBackend.MATH in wanted
        try:
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8 and flash and not (eff or math):
                eff = math = True                                       # no flash kernel on this GPU (V100): 'flash only' would fail with 'no available kernel'
        except Exception:                                               # noqa: BLE001
            pass
        before = (cuda.flash_sdp_enabled(), cuda.mem_efficient_sdp_enabled(), cuda.math_sdp_enabled())
        cuda.enable_flash_sdp(flash)
        cuda.enable_mem_efficient_sdp(eff)
        cuda.enable_math_sdp(math)
        try:
            yield
        finally:
            cuda.enable_flash_sdp(before[0])
            cuda.enable_mem_efficient_sdp(before[1])
            cuda.enable_math_sdp(before[2])
    return sdpa_kernel


class _StubKernel:
    """What `@triton.jit` returns in the stub: it can be indexed like `kernel[grid]`, but never run."""

    def __init__(self, fn):
        self.fn = fn
        self.__name__ = getattr(fn, "__name__", "kernel")

    def __getitem__(self, grid):
        def _launch(*args, **kwargs):
            raise RuntimeError(f"Triton is not available on this platform, so the kernel '{self.__name__}' (SAM 3's video tracker) cannot run. Image prompting does not use it.")
        return _launch

    def __call__(self, *args, **kwargs):
        return self.__getitem__(None)(*args, **kwargs)


class _Dummy:
    """An attribute of the stubbed `triton.language`: usable as an annotation (`x: tl.constexpr`) or a name inside a kernel body, never executed."""

    def __init__(self, name="dummy"):
        self._name = name

    def __getattr__(self, item):
        if item.startswith("__"):
            raise AttributeError(item)
        return _Dummy(f"{self._name}.{item}")

    def __call__(self, *a, **k):
        return _Dummy(self._name)


def _stub_triton():
    import importlib.machinery
    triton = types.ModuleType("triton")
    lang = types.ModuleType("triton.language")
    triton.__spec__ = importlib.machinery.ModuleSpec("triton", None, is_package=True)
    triton.__path__ = []
    lang.__spec__ = importlib.machinery.ModuleSpec("triton.language", None)

    def jit(fn=None, **kw):                                              # noqa: ARG001
        return _StubKernel(fn) if fn is not None else (lambda f: _StubKernel(f))
    triton.jit = jit
    triton.autotune = lambda *a, **k: (lambda f: f)
    triton.heuristics = lambda *a, **k: (lambda f: f)
    triton.cdiv = lambda a, b: -(-a // b)
    triton.next_power_of_2 = lambda n: 1 << max(0, int(n) - 1).bit_length()
    triton.language = lang
    triton.__sam3_compat_stub__ = True
    lang.constexpr = _Dummy("constexpr")
    lang.__getattr__ = lambda item: _Dummy(f"tl.{item}")                 # PEP 562 module attribute hook
    lang.__sam3_compat_stub__ = True
    sys.modules["triton"] = triton
    sys.modules["triton.language"] = lang


def _optional_stub(name, children=()):
    """A stand-in for a library that SAM 3 imports but only its video code uses: importing it works, USING any attribute raises. Children are set as attributes of the parent (so that
    `from parent import child` finds them without going through the raising __getattr__)."""
    import importlib.machinery

    def make(n, is_package):
        mod = types.ModuleType(n)
        mod.__spec__ = importlib.machinery.ModuleSpec(n, None, is_package=is_package)
        if is_package:
            mod.__path__ = []
        mod.__sam3_compat_stub__ = True

        def __getattr__(item, _n=n):
            if item.startswith("__"):
                raise AttributeError(item)
            raise RuntimeError(f"'{_n}' is not installed here, so '{_n}.{item}' cannot be used (SAM 3 needs it only for video / mask encoding, not for image prompting).")
        mod.__getattr__ = __getattr__
        sys.modules[n] = mod
        return mod
    parent = make(name, bool(children))
    for c in children:
        setattr(parent, c, make(f"{name}.{c}", False))


def patch_fused_mlp():
    """Replaces `addmm_act` in the modules that hold it (call after `import sam3`); returns the module names patched."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def addmm_act(activation, linear, mat1):
        y = F.linear(mat1, linear.weight, linear.bias)
        if activation in (F.relu, nn.ReLU):
            return F.relu(y)
        if activation in (F.gelu, nn.GELU):
            return F.gelu(y)
        raise ValueError(f"Unexpected activation {activation}")
    patched = []
    for name in ("sam3.perflib.fused", "sam3.model.vitdet"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "addmm_act"):
            mod.addmm_act = addmm_act
            patched.append(name)
    return patched


@contextlib.contextmanager
def bf16_import_guard():
    """Use around `import sam3...`: lets torch.autocast(..., dtype=bfloat16) objects be CREATED on a GPU without bf16 (a V100); entering one still behaves as torch does."""
    import torch
    original = torch.cuda.is_bf16_supported
    torch.cuda.is_bf16_supported = lambda *a, **k: True
    try:
        yield
    finally:
        torch.cuda.is_bf16_supported = original


def install():
    """Applies the shims that are needed; returns a list of what it did (empty on a modern torch with Triton)."""
    import torch
    applied = []
    if _missing("torch.nn.attention"):
        mod = types.ModuleType("torch.nn.attention")
        mod.SDPBackend = _SDPBackend
        mod.sdpa_kernel = _make_sdpa_kernel(torch, _SDPBackend)
        mod.__sam3_compat_stub__ = True
        sys.modules["torch.nn.attention"] = mod
        torch.nn.attention = mod
        applied.append("torch.nn.attention (sdpa_kernel, SDPBackend)")
    from torch.utils import _pytree
    if not hasattr(_pytree, "register_pytree_node") and hasattr(_pytree, "_register_pytree_node"):
        def register_pytree_node(cls, flatten_fn, unflatten_fn, **_newer_keywords):
            return _pytree._register_pytree_node(cls, flatten_fn, unflatten_fn)
        _pytree.register_pytree_node = register_pytree_node
        applied.append("torch.utils._pytree.register_pytree_node")
    comp = getattr(torch, "compiler", None)
    if comp is None or not hasattr(comp, "is_dynamo_compiling"):
        if comp is None:
            comp = types.ModuleType("torch.compiler")
            sys.modules["torch.compiler"] = comp
            torch.compiler = comp
        comp.is_dynamo_compiling = lambda: False
        applied.append("torch.compiler.is_dynamo_compiling")
    if _missing("triton"):
        try:
            if torch.cuda.is_available():
                torch.cuda.init()                                        # torch's lazy CUDA start-up must run while no triton module exists (see the header)
        except Exception:                                                # noqa: BLE001  a real CUDA problem will show at the first use, with its own message
            pass
        _stub_triton()
        applied.append("triton (stub)")
    for name, children in (("pycocotools", ("mask",)), ("psutil", ())):
        if _missing(name):
            _optional_stub(name, children)
            applied.append(f"{name} (stub)")
    return applied


def drop_stubs():
    """Removes every stub of this module from sys.modules (call after `import sam3` has finished): the sam3 modules keep the references they took, and torch and other libraries no longer see
    a Triton, pycocotools or psutil that cannot run (they test for them with try/except ImportError, and a stub would answer differently)."""
    dropped = False
    for name in [n for n, m in list(sys.modules.items()) if getattr(m, "__sam3_compat_stub__", False) and n.split(".")[0] in ("triton", "pycocotools", "psutil")]:
        del sys.modules[name]
        dropped = True
    return dropped


drop_triton_stub = drop_stubs                                            # the old name (7zzt)

if __name__ == "__main__":
    print("applied:", install() or "nothing (this torch has all three)")
