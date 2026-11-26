#!/usr/bin/env bash
# Set up a Prime Intellect (or any root-access Ubuntu + NVIDIA) instance for SparseSpec
# benchmarking. Run ON the instance, from the repo root:
#
#     SSRL_INSTANCE_TYPE="<what you rented, e.g. 1x H100 SXM5 80GB @ provider>" bash scripts/prime/setup.sh
#
# Safe to re-run: every step is skipped or redone in place.
#
# Follows SparseSpec's README install order (github.com/sspec-project/SparseSpec):
# Python 3.12, tested on H100-SXM5 with CUDA 12.9 / PyTorch 2.8.0. Plus:
#   * torch is pinned via a pip constraint, so no later step can silently swap it out;
#   * the GPU and toolchain are checked *before* the long builds;
#   * the resolved SparseSpec commit and environment are recorded for result metadata.
#
# Knobs (env vars): DATA_DIR, SPARSESPEC_REF, TORCH_VERSION, TORCH_INDEX, MODEL,
# INSTALL_VLLM_FORK (1), INSTALL_EVAL_SUITE (0), ALLOW_ANY_GPU (0), MAX_JOBS.
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
pick_data_dir() { for d in /workspace /ephemeral "$HOME"; do [ -d "$d" ] && [ -w "$d" ] && { echo "$d"; return; }; done; }
DATA_DIR=${DATA_DIR:-$(pick_data_dir)}
SPARSESPEC_REPO=${SPARSESPEC_REPO:-https://github.com/sspec-project/SparseSpec.git}
SPARSESPEC_REF=${SPARSESPEC_REF:-5c9616c}  # pinned: the commit our analysis of the scheduler/cache code is based on
SPARSESPEC_DIR=${SPARSESPEC_DIR:-$DATA_DIR/SparseSpec}
VENV=${VENV:-$DATA_DIR/venv-ssrl}
PYTHON_VERSION=3.12
TORCH_VERSION=${TORCH_VERSION:-2.8.0}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
INSTALL_VLLM_FORK=${INSTALL_VLLM_FORK:-1}
INSTALL_EVAL_SUITE=${INSTALL_EVAL_SUITE:-0}  # pulls flash_attn unpinned: can mean a 30+ min source build
ALLOW_ANY_GPU=${ALLOW_ANY_GPU:-0}
MIN_FREE_GB=${MIN_FREE_GB:-60}

mkdir -p "$REPO_DIR/logs"
LOG="$REPO_DIR/logs/setup-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

step() { echo; echo "==== [$(date +%H:%M:%S)] $*"; }
warn() { echo "WARNING: $*" >&2; }
die() { echo "ERROR: $*" >&2; echo "(full log: $LOG)" >&2; exit 1; }
SUDO=""; [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null && SUDO="sudo"

# ---------------------------------------------------------------------------------
step "1/8 GPU and toolchain checks (fail fast, before any long build)"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: is this a GPU instance?"
nvidia-smi --query-gpu=index,name,driver_version,memory.total,clocks.max.sm --format=csv
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$GPU_NAME" in
  *"H100 80GB HBM3"*|*"H100 SXM"*) echo "GPU ok: $GPU_NAME (SXM)";;
  *) if [ "$ALLOW_ANY_GPU" = 1 ]; then
       warn "GPU is '$GPU_NAME', not H100 SXM. Fine for bring-up; don't mix its numbers with SXM results."
     else
       die "GPU is '$GPU_NAME', not H100 SXM. PCIe/NVL parts have different memory bandwidth, which shifts the best budget. Rent an SXM instance, or set ALLOW_ANY_GPU=1 for bring-up only."
     fi;;
esac
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
[ "${DRIVER%%.*}" -ge 570 ] || die "NVIDIA driver $DRIVER is too old for CUDA 12.8 wheels (need >= 570)."
OTHERS=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader || true)
[ -z "$OTHERS" ] || warn "other processes are using the GPU (they will skew timings):
$OTHERS"

if ! command -v nvcc >/dev/null; then
  for d in /usr/local/cuda/bin /usr/local/cuda-12*/bin; do [ -x "$d/nvcc" ] && export PATH="$d:$PATH" && break; done
fi
command -v nvcc >/dev/null || die "nvcc not found. FlashInfer JIT-compiles kernels and RAFT builds from source, so you need a CUDA *devel* image (CUDA >= 12.8), not a runtime-only one."
nvcc --version | tail -2
export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}

[ -n "$DATA_DIR" ] || die "no writable data dir found; set DATA_DIR"
FREE_GB=$(df -Pk "$DATA_DIR" | awk 'NR==2 {print int($4/1024/1024)}')
echo "data dir: $DATA_DIR (${FREE_GB} GB free)"
[ "$FREE_GB" -ge "$MIN_FREE_GB" ] || warn "only ${FREE_GB} GB free on $DATA_DIR (want >= ${MIN_FREE_GB} GB for builds, caches and weights)"

missing=()
for c in git gcc g++ make curl rsync; do command -v "$c" >/dev/null || missing+=("$c"); done
if [ ${#missing[@]} -gt 0 ]; then
  echo "installing missing system packages: ${missing[*]}"
  $SUDO apt-get update -qq && $SUDO apt-get install -y -qq git build-essential curl rsync
fi

# ---------------------------------------------------------------------------------
step "2/8 Python $PYTHON_VERSION virtualenv at $VENV"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
[ -x "$VENV/bin/python" ] || uv venv --python "$PYTHON_VERSION" --seed "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install -q -U pip wheel setuptools packaging ninja "cmake>=3.30.4"
python --version

# ---------------------------------------------------------------------------------
step "3/8 PyTorch $TORCH_VERSION from $TORCH_INDEX (pinned for every later step)"
python -m pip install -q "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
CONSTRAINTS="$DATA_DIR/ssrl-constraints.txt"
echo "torch==$TORCH_VERSION" > "$CONSTRAINTS"
export PIP_CONSTRAINT="$CONSTRAINTS"  # a dependency that wants another torch now fails loudly instead of swapping it
python - <<'PY'
import torch
assert torch.cuda.is_available(), "torch cannot see the GPU"
print("torch", torch.__version__, "cuda", torch.version.cuda, "device", torch.cuda.get_device_name(0),
      "capability", torch.cuda.get_device_capability(0))
PY

# ---------------------------------------------------------------------------------
step "4/8 SparseSpec source @ $SPARSESPEC_REF -> $SPARSESPEC_DIR"
[ -d "$SPARSESPEC_DIR/.git" ] || git clone "$SPARSESPEC_REPO" "$SPARSESPEC_DIR"
git -C "$SPARSESPEC_DIR" fetch --quiet origin
git -C "$SPARSESPEC_DIR" checkout --quiet "$SPARSESPEC_REF"
git -C "$SPARSESPEC_DIR" submodule update --init --recursive
SPARSESPEC_COMMIT=$(git -C "$SPARSESPEC_DIR" rev-parse HEAD)
echo "SparseSpec commit: $SPARSESPEC_COMMIT  (pin it for the team: SPARSESPEC_REF=$SPARSESPEC_COMMIT)"

# ---------------------------------------------------------------------------------
step "5/8 SparseSpec and vendored deps (README order)"
export TORCH_CUDA_ARCH_LIST="9.0a"
export MAX_JOBS=${MAX_JOBS:-$(nproc)}
cd "$SPARSESPEC_DIR"
if [ "$INSTALL_EVAL_SUITE" = 1 ]; then
  (cd eval/benchmarks/latex2sympy && python -m pip install -e .)
  (cd eval/benchmarks && python -m pip install -r requirements.txt)
else
  echo "skipping eval/benchmarks suite (INSTALL_EVAL_SUITE=0); serve/run.py doesn't need its flash_attn build"
fi
if [ "$INSTALL_VLLM_FORK" = 1 ]; then
  # Without an explicit wheel, vLLM's setup.py falls back to today's nightly (wrong torch ABI:
  # `import vllm._C` aborts with std::bad_alloc). Pin the torch-2.8.0 release instead.
  # See scripts/engaging/setup.sh for details.
  mkdir -p "$DATA_DIR/wheels"
  PIP_CONSTRAINT= python -m pip download -q --no-deps "vllm==${VLLM_PRECOMPILED_VERSION:-0.11.0}" -d "$DATA_DIR/wheels"
  VLLM_WHL=$(ls "$DATA_DIR"/wheels/vllm-"${VLLM_PRECOMPILED_VERSION:-0.11.0}"-*.whl | head -1)
  (cd 3rdparty/vllm && VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION="$VLLM_WHL" python -m pip install -e .)
fi
python -m pip install -e .
# README: FlashInfer must be their customised fork, so remove any copy a dependency pulled in.
python -m pip uninstall -y -q flashinfer flashinfer-python 2>/dev/null || true
(cd 3rdparty/flashinfer && python -m pip install --no-build-isolation --verbose --editable .)
(cd 3rdparty/raft && ./build.sh libraft)
cd "$REPO_DIR"

# ---------------------------------------------------------------------------------
step "6/8 this repo (sparsespec_rl)"
python -m pip install -q -e "$REPO_DIR[dev]"
python -m pytest -q "$REPO_DIR/tests"

# ---------------------------------------------------------------------------------
step "7/8 model weights: $MODEL"
export HF_HOME="$DATA_DIR/hf"
python - "$MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1]))
PY

# ---------------------------------------------------------------------------------
step "8/8 env file + preflight"
cat > "$REPO_DIR/env.sh" <<ENV
# Generated by scripts/prime/setup.sh on $(date -u +%Y-%m-%dT%H:%M:%SZ). Source before every session.
source "$VENV/bin/activate"
export PATH="$(dirname "$(command -v nvcc)"):\$PATH"
export CUDA_HOME="$CUDA_HOME"
export HF_HOME="$HF_HOME"
export TORCH_CUDA_ARCH_LIST="9.0a"
export PIP_CONSTRAINT="$CONSTRAINTS"
export SSRL_PROVIDER="prime-intellect"
export SSRL_INSTANCE_TYPE="${SSRL_INSTANCE_TYPE:-UNSET: export SSRL_INSTANCE_TYPE before benchmarking}"
export SSRL_SPARSESPEC_DIR="$SPARSESPEC_DIR"
export SSRL_SPARSESPEC_COMMIT="$SPARSESPEC_COMMIT"
export SSRL_MODEL="$MODEL"
ENV
# shellcheck disable=SC1091
source "$REPO_DIR/env.sh"
python -c "import flashinfer; print('flashinfer', getattr(flashinfer, '__version__', '?'), flashinfer.__file__)"
PREFLIGHT_ARGS=()
[ "$ALLOW_ANY_GPU" = 1 ] || PREFLIGHT_ARGS+=(--require-sxm)
python "$REPO_DIR/scripts/preflight.py" "${PREFLIGHT_ARGS[@]}"

[ -n "${SSRL_INSTANCE_TYPE:-}" ] || warn "SSRL_INSTANCE_TYPE is unset; edit env.sh so results record what you rented."
step "done. Next: source env.sh && bash scripts/prime/smoke.sh   (log: $LOG)"
