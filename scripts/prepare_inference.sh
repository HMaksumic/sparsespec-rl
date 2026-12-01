#!/usr/bin/env bash
# Login node: prepare/download once. GPU job: build missing native headers once.
set -eo pipefail
# Module/Conda hooks read optional unset variables, including NVCC_PREPEND_FLAGS.
set +u
cd "$(dirname "$0")/.."
repo=$PWD
case "${1:-setup}" in
  setup|build) mode=${1:-setup} ;;
  *) echo "Usage: bash scripts/prepare_inference.sh [setup|build]" >&2; exit 2 ;;
esac
base=${SSRL_BASE:-$repo}
mkdir -p "$base"
base=$(cd "$base" && pwd)
env_path="$base/.conda-sparsespec"
ss_dir="$base/third_party/SparseSpec"
revision=5c9616c9af109ecec0fdf193221d3f5be6f05922
# This fork branches from v0.11.0 without changing csrc/. Never use its nightly fallback.
wheel_name=vllm-0.11.0-cp38-abi3-manylinux1_x86_64.whl
wheel_sha=3861c75ff2b12e24f6d179ff5c084d791b42ded8675d76c8706697c79f68cd62
wheel_url=https://files.pythonhosted.org/packages/47/33/d19e0763c34392ec956534536fa837c060495bfff31ed83452135ea7608d/$wheel_name
exec 9>"$base/.inference-setup.lock"
flock 9
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"

if [[ "$mode" == setup ]]; then
  if [[ ! -x "$env_path/bin/python" || ! -x "$env_path/bin/nvcc" || ! -f "$env_path/lib/librmm.so" ]] ||
     ! "$env_path/bin/python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
    action=create
    [[ ! -x "$env_path/bin/python" ]] || action=install
    echo "Preparing inference environment: $env_path"
    conda "$action" --yes --override-channels -c rapidsai -c conda-forge -c nvidia \
      --prefix "$env_path" python=3.12 pip git 'cmake>=3.30.4,<4' ninja \
      gcc_linux-64=13 gxx_linux-64=13 cuda-toolkit=12.8 cuda-version=12.8 librmm=25.10
  fi
  if [[ ! -d "$ss_dir/.git" ]]; then
    mkdir -p "$base/third_party"
    git clone --filter=blob:none --no-checkout https://github.com/sspec-project/SparseSpec.git "$ss_dir"
    git -C "$ss_dir" checkout "$revision"
  fi
fi
[[ -x "$env_path/bin/python" && -d "$ss_dir/.git" ]] || {
  echo "Run bash scripts/prepare_inference.sh on the login node first." >&2; exit 1;
}
[[ "$(git -C "$ss_dir" rev-parse HEAD)" == "$revision" ]] || {
  echo "Expected SparseSpec $revision; refusing to alter another revision." >&2; exit 1;
}
if [[ "$mode" == setup ]]; then
  git -C "$ss_dir" submodule update --init --recursive
fi
[[ -f "$ss_dir/3rdparty/raft/build.sh" ]] || {
  echo "SparseSpec submodules are incomplete; run setup on the login node first." >&2; exit 1;
}
conda activate "$env_path"
export HF_HOME="${HF_HOME:-$base/.cache/huggingface}"
export CUDA_HOME="$CONDA_PREFIX" INSTALL_PREFIX="$CONDA_PREFIX"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PIP_CONSTRAINT="$repo/requirements-inference.txt"
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-4}" PARALLEL_LEVEL="${SLURM_CPUS_PER_TASK:-4}"
for name in sparsespec-lazy-allreduce sparsespec-persistent; do
  patch_file="$repo/patches/$name.patch"
  if ! git -C "$ss_dir" apply --reverse --check "$patch_file" 2>/dev/null; then
    git -C "$ss_dir" apply --check "$patch_file"
    git -C "$ss_dir" apply "$patch_file"
  fi
done

if [[ "$mode" == setup ]]; then
  # Metadata/path checks do not import CUDA extensions on the login node.
  if ! python - "$ss_dir" "$repo/requirements-inference.txt" <<'PY'
import importlib.metadata
import importlib.util
import sys
from pathlib import Path

try:
    from packaging.requirements import Requirement
    for line in Path(sys.argv[2]).read_text().splitlines():
        if line and not line.startswith("#"):
            req = Requirement(line)
            if importlib.metadata.version(req.name) not in req.specifier:
                raise ValueError(f"{req.name} does not match {req.specifier}")
    source = Path(sys.argv[1]).resolve()
    for name, folder in [("serve", source), ("vllm", source / "3rdparty/vllm"),
                         ("flashinfer", source / "3rdparty/flashinfer")]:
        spec = importlib.util.find_spec(name)
        locations = ([spec.origin] if spec and spec.origin else list(spec.submodule_search_locations or []) if spec else [])
        if not any(Path(path).resolve().is_relative_to(folder) for path in locations):
            raise ValueError(f"{name} is not installed from {folder}")
except (ImportError, ValueError) as error:
    print(f"Dependency setup needed: {error}", flush=True)
    sys.exit(1)
print("Inference dependencies already installed.", flush=True)
PY
  then
    python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
      torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
    python -m pip install -r "$repo/requirements-inference.txt" -e "$ss_dir"
    dependencies_changed=1
  fi
  if [[ "${dependencies_changed:-0}" == 1 || "$(cat "$ss_dir/.ssrl-vllm-wheel" 2>/dev/null)" != "$wheel_sha" ]]; then
    python -m pip download --no-deps --dest "$base/.cache/vllm" "$wheel_url#sha256=$wheel_sha"
    VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION="$base/.cache/vllm/$wheel_name" \
      python -m pip install --no-build-isolation -e "$ss_dir/3rdparty/vllm"
    printf '%s\n' "$wheel_sha" > "$ss_dir/.ssrl-vllm-wheel"
  fi
  if [[ "${dependencies_changed:-0}" == 1 ]]; then
    python -m pip install --no-build-isolation -e "$ss_dir/3rdparty/flashinfer"
  fi
  python -m pip check
  if ! python - "$repo/src/sparsespec_rl/__init__.py" <<'PY'
import importlib.util
import sys
from pathlib import Path
spec = importlib.util.find_spec("sparsespec_rl")
sys.exit(0 if spec and spec.origin and Path(spec.origin).resolve() == Path(sys.argv[1]).resolve() else 1)
PY
  then
    python -m pip install --no-deps --no-build-isolation -e "$repo"
  fi
  python scripts/download_model.py "$base/models/Qwen3-1.7B"
else
  python scripts/download_model.py "$base/models/Qwen3-1.7B" --check-only
  export TORCH_CUDA_ARCH_LIST
  TORCH_CUDA_ARCH_LIST=$(python -c 'import torch; assert torch.cuda.is_available(), "GPU build requires a Slurm GPU allocation"; print(".".join(map(str, torch.cuda.get_device_capability())))')
  if [[ ! -f "$CONDA_PREFIX/include/raft/matrix/detail/select_k.cuh" ]]; then
    echo "Building/installing RAFT for CUDA architecture $TORCH_CUDA_ARCH_LIST"
    (cd "$ss_dir/3rdparty/raft" && bash build.sh libraft)
  fi
  test -f "$CONDA_PREFIX/include/raft/matrix/detail/select_k.cuh"
  test -f "$CONDA_PREFIX/lib/librmm.so"
fi
echo "Inference $mode ready: $base"
