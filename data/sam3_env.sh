#!/bin/bash
#SBATCH --job-name=sam3-env
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/sam3-env-slurm-%j.out
#SBATCH --error=logs/sam3-env-slurm-%j.err
#SBATCH --mail-type=end,fail

# Can SAM 3 run on AiMOS at all? (CHANGES.md 7zzs.)  SAM 3 asks for Python 3.12, PyTorch 2.7 and CUDA 12.6; this machine (ppc64le) has IBM's rocketce PyTorch, 2.1.2 at the very best, and no Triton.
# This job BUILDS a separate environment (sam3Env: Python 3.11 + rocketce PyTorch 2.1.2 / CUDA 11.8; segEnv and visEnv are not touched), installs the SAM 3 package into it WITHOUT letting pip touch
# torch, applies the compatibility layer data/sam3_compat.py (three missing names, nothing numerical), and then climbs a ladder of stages, each logged PASS / FAIL, so one job shows how far it gets:
#   facts      machine, GPU driver, which sites the node can reach through the proxy
#   env        conda environment sam3Env (skipped when it exists and works; this script never deletes an environment: to start over, remove the folder yourself or choose another VENV_NAME)
#   pip        SAM 3's other dependencies, then the sam3 package (git clone into <scratch>/sam3_src) without dependencies
#   gpu        torch sees the V100 and multiplies on it
#   random     `data/sam3_labels.py check --random-weights --compare-dtypes`: builds SAM 3 WITHOUT its checkpoint (no Hugging Face access needed), runs three prompts in fp32 and fp16: proves that the code
#              imports and runs on this torch (a failure here is the real answer to 'can it run on this machine', and names the missing piece), and measures memory and speed
#   weights    downloads facebook/sam3 (gated: your Hugging Face account needs approved access, and a token saved on this machine, see below) to <scratch>/models/sam3
#   real       the same `check` with the real weights
#   pilot      300 entries of one main shard and 300 of one distillation-only shard of the transfer pack, then `report`: do the masks look like the dataset's, how fast is one V100
# After this job the question 'does SAM 3 work here, and how fast' has a measured answer. 'It imports and runs' is NOT 'it computes what it computes on PyTorch 2.7': the pilot's agreement with the
# dataset's masks (median IoU, share above 0.5) is the check; a large gap there, on the ordinary main-pack entries, would mean the old PyTorch changes the model's answers.
#
#   Once, on a login node (needs a Hugging Face token of an account with access to facebook/sam3; it is stored in ~/.cache/huggingface/token, never in these scripts):
#       $CLUSTER_HOME/barn/miniconda3/envs/segEnv/bin/python -c "from huggingface_hub import login; login()"
#   sbatch data/sam3_env.sh
#
# Tunables (env): VENV_NAME (default sam3Env), SAM3_INPUT (default <scratch>/sam3_input_pilot), SAM3_MODEL_DIR (default <scratch>/models/sam3), SAM3_SRC (default <scratch>/sam3_src),
# PROBE_OUT (default <scratch>/sam3_labels_probe), PROBE_SHARDS (default 0,4), LIMIT (default 300), PROJECT_DIR.

set -uo pipefail
[ -f "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" ] && . "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/load_secrets.sh" && load_secrets   # CLUSTER_HOME etc. from .secrets.env
: "${CLUSTER_HOME:?CLUSTER_HOME is not set: put it in .secrets.env (see the README) and submit from the project folder, or with ./submit.sh}"
SCRATCH=${SCRATCH:-$CLUSTER_HOME/scratch}
PROJECT_DIR=${PROJECT_DIR:-$CLUSTER_HOME/barn/img_research}
CONDA_ROOT=${CONDA_ROOT:-$CLUSTER_HOME/barn/miniconda3}
VENV_NAME=${VENV_NAME:-sam3Env}
ENV_DIR=$CONDA_ROOT/envs/$VENV_NAME
SAM3_INPUT=${SAM3_INPUT:-$SCRATCH/sam3_input_pilot}
MODEL_DIR=${SAM3_MODEL_DIR:-$SCRATCH/models/sam3}
SRC=${SAM3_SRC:-$SCRATCH/sam3_src}
PROBE_OUT=${PROBE_OUT:-$SCRATCH/sam3_labels_probe}
PROBE_SHARDS=${PROBE_SHARDS:-0,4}
LIMIT=${LIMIT:-300}
export http_proxy=http://proxy:8888 https_proxy=http://proxy:8888 HTTP_PROXY=http://proxy:8888 HTTPS_PROXY=http://proxy:8888
export HF_HUB_HTTP_TIMEOUT=300 HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=4
cd "$PROJECT_DIR" || exit 1
# a Hugging Face token in $PROJECT_DIR/.secrets.env (git-ignored) is used by the weights stage, in place of the token saved by `hf auth login`
[ -f "$PROJECT_DIR/load_secrets.sh" ] && . "$PROJECT_DIR/load_secrets.sh" && load_secrets
mkdir -p logs "$MODEL_DIR"

STATUS=()
summary() { echo; echo "=== summary ==="; printf '%s\n' "${STATUS[@]}"; }
trap summary EXIT
stage() {                                   # stage <name> <function>: runs it, records PASS/FAIL, stops the job at the first failure
    local name=$1; shift
    echo; echo "=== [$name] $(date +%T) ==="
    "$@"; local rc=$?
    if [ $rc -eq 0 ]; then STATUS+=("PASS  $name"); else STATUS+=("FAIL  $name (exit $rc)"); echo "=== stage $name failed (exit $rc): the stages after it were not run ==="; exit $rc; fi
}
PY() { "$ENV_DIR/bin/python" "$@"; }

st_facts() {
    echo "host $(hostname), $(uname -m), $(date)"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>&1 | head -3
    echo "conda: $("$CONDA_ROOT/bin/conda" --version 2>&1)"
    for u in https://huggingface.co https://pypi.org https://github.com https://conda.anaconda.org/rocketce/linux-ppc64le/repodata.json; do
        printf '  %-70s HTTP %s\n' "$u" "$(curl -sS -m 25 -o /dev/null -w '%{http_code}' -I "$u" 2>&1 | tail -1)"
    done
    [ -d "$SAM3_INPUT" ] && echo "transfer pack: $SAM3_INPUT ($(ls -d "$SAM3_INPUT"/shard_* | wc -l) shards)" || { echo "Error: $SAM3_INPUT not found (run data/sam3_export.sh first)"; return 1; }
    if [ -n "${HF_TOKEN:-}" ]; then echo "a Hugging Face token comes from .secrets.env or the environment"
    elif [ -s "$HOME/.cache/huggingface/token" ]; then echo "a Hugging Face token is saved for this user"
    else echo "no Hugging Face token (the weights stage will fail): fill HF_TOKEN in .secrets.env, or see the header of this script"; fi
    return 0
}

st_env() {
    if [ -x "$ENV_DIR/bin/python" ]; then echo "$ENV_DIR exists: skipped"; return 0; fi
    [ -e "$ENV_DIR" ] && { echo "Error: $ENV_DIR exists but is incomplete; remove it yourself (rm -rf) and resubmit, or choose another VENV_NAME."; return 1; }
    "$CONDA_ROOT/bin/conda" create -y -n "$VENV_NAME" --override-channels -c rocketce -c defaults python=3.11 "pytorch=2.1.2=cuda11.8_py311*" "torchvision=0.16.2=cuda11.8_py311*"
}

st_pip() {
    PY -m pip install --upgrade pip >/dev/null 2>&1
    # torch is NOT installed or changed by pip here: timm goes in without dependencies, the rest are small
    PY -m pip install --no-deps "timm==1.0.17" || return 1
    PY -m pip install pyyaml huggingface_hub "setuptools<81" tqdm "ftfy==6.1.1" regex "iopath>=0.1.10" einops "numpy>=1.26,<2" || return 1
    PY -c "import safetensors" 2>/dev/null || PY -m pip install safetensors || "$CONDA_ROOT/bin/conda" install -y -n "$VENV_NAME" --override-channels -c defaults safetensors || return 1
    # `import sam3` needs these two at import time (sam3/model/sam3_video_predictor.py, sam3/train/masks_ops.py; job 4938223), although only video code uses them. Best effort: a compiled package may
    # fail to build, and then data/sam3_compat.py stands in for it (any use of it raises a clear error).
    PY -c "import psutil" 2>/dev/null || "$CONDA_ROOT/bin/conda" install -y -n "$VENV_NAME" --override-channels -c defaults psutil || PY -m pip install psutil || echo "psutil could not be installed: the compat layer will stand in"
    if ! PY -c "import pycocotools.mask" 2>/dev/null; then
        # built from source on ppc64le: WITHOUT build isolation, so that it uses the numpy 1.26 already here (isolation fetched numpy 2.4 and tried to compile it: 'NumPy requires GCC >= 9.3', the
        # node's gcc is 8.4.1; job 4938226)
        PY -m pip install cython && PY -m pip install --no-build-isolation --no-deps pycocotools || echo "pycocotools could not be installed: the compat layer will stand in"
    fi
    PY -c "
for m in ('psutil', 'pycocotools.mask'):
    try:
        __import__(m); print(m, 'installed')
    except Exception as e:
        print(m, 'NOT installed (', type(e).__name__, ')')"
    if [ ! -d "$SRC/.git" ]; then git clone --depth 1 https://github.com/facebookresearch/sam3 "$SRC" || return 1; fi
    echo "sam3 source: $SRC at commit $(git -C "$SRC" rev-parse HEAD)"
    PY -m pip install --no-deps -e "$SRC" || return 1
    PY -c "import torch, torchvision, numpy, timm; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'numpy', numpy.__version__, 'timm', timm.__version__)"
}

st_gpu() {
    PY - <<'EOF'
import sys, torch
assert torch.cuda.is_available(), "torch does not see a GPU"
d = torch.cuda.get_device_properties(0)
x = torch.randn(2048, 2048, device="cuda"); y = (x @ x).sum().item()
print("torch", torch.__version__, "| cuda", torch.version.cuda, "|", d.name, f"capability {d.major}.{d.minor}", f"{d.total_memory / 2**30:.0f} GB", "| matmul ok", y == y)
print("bf16 supported:", torch.cuda.is_bf16_supported())
EOF
}

st_random() { PY data/sam3_labels.py check --random-weights --compare-dtypes --device cuda; }

st_weights() {
    if [ -s "$MODEL_DIR/sam3.pt" ]; then echo "$MODEL_DIR/sam3.pt exists ($(du -h "$MODEL_DIR/sam3.pt" | cut -f1)): skipped"; return 0; fi
    PY - "$MODEL_DIR" <<'EOF'
import sys
from huggingface_hub import hf_hub_download
d = sys.argv[1]
try:
    for f in ("config.json", "sam3.pt"):
        print("downloading", f, flush=True)
        print(hf_hub_download("facebook/sam3", f, local_dir=d), flush=True)
except Exception as e:
    print(f"\nDownload failed: {type(e).__name__}: {str(e)[:300]}")
    print("If this is 401/403 or 'gated': request access at https://huggingface.co/facebook/sam3 (it is approved by the authors), wait for the approval, then save your token on this machine "
          "(see the header of data/sam3_env.sh) and resubmit; the stages before this one are skipped or repeat quickly.")
    sys.exit(3)
EOF
}

st_real() { HF_HUB_OFFLINE=1 PY data/sam3_labels.py check --checkpoint "$MODEL_DIR/sam3.pt" --compare-dtypes --device cuda; }

st_pilot() {
    HF_HUB_OFFLINE=1 PY data/sam3_labels.py label --input "$SAM3_INPUT" --out "$PROBE_OUT" --shards "$PROBE_SHARDS" --limit "$LIMIT" --checkpoint "$MODEL_DIR/sam3.pt" --device cuda || return 1
    PY data/sam3_labels.py report --out "$PROBE_OUT"
}

stage facts st_facts
stage env st_env
stage pip st_pip
stage gpu st_gpu
stage random st_random
stage weights st_weights
stage real st_real
stage pilot st_pilot
echo; echo "=== all stages passed. Next: sbatch data/sam3_label.sh (the pilot labels: $SAM3_INPUT -> $SCRATCH/sam3_labels_pilot) ==="
