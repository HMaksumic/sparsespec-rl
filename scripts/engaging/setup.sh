#!/usr/bin/env bash
# Set up SparseSpec (pinned) + this repo on MIT Engaging (ORCD). No root needed.
# Run on a LOGIN node (it needs the internet), from the repo root:
#
#     bash scripts/engaging/setup.sh            # = download + build
#     bash scripts/engaging/setup.sh download   # env, pip packages, sources, model, datasets
#     bash scripts/engaging/setup.sh build      # compiled pieces (RAFT); see build.sbatch
#     bash scripts/engaging/setup.sh vllm       # (re)install only the vLLM fork
#     bash scripts/engaging/setup.sh pins       # re-apply version pins (torch, transformers)
#     bash scripts/engaging/setup.sh lock       # freeze the env into scripts/engaging/requirements.lock
#                                                 (a rebuild then installs exactly these versions)
#
# Re-runnable. Install order follows SparseSpec's README (as scripts/prime/setup.sh does):
# eval suite (optional) -> vLLM fork (precompiled) -> SparseSpec -> custom FlashInfer -> RAFT.
# FlashInfer JIT-compiles its kernels on first GPU use, i.e. inside the smoke job.
#
# Layout:  $HOME/envs/ssrl (conda, py3.12)   $HOME/src/SparseSpec (pinned source)
#          ~/orcd/scratch/ssrl/{hf,pip-cache,tmp,conda-pkgs,results}   (not backed up)
set -euo pipefail
STAGE=${1:-all}

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SCRATCH=$(readlink -f "${SCRATCH_DIR:-$HOME/orcd/scratch}")
SSRL_SCRATCH=${SSRL_SCRATCH:-$SCRATCH/ssrl}
ENV_PREFIX=${ENV_PREFIX:-$HOME/envs/ssrl}
SPARSESPEC_REPO=${SPARSESPEC_REPO:-https://github.com/sspec-project/SparseSpec.git}
SPARSESPEC_REF=${SPARSESPEC_REF:-5c9616c}  # pinned: the commit our scheduler/cache analysis is based on
SPARSESPEC_DIR=${SPARSESPEC_DIR:-$HOME/src/SparseSpec}
TORCH_VERSION=${TORCH_VERSION:-2.8.0}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
DATASETS=${DATASETS:-"AI-MO/aimo-validation-aime HuggingFaceH4/MATH-500"}  # run.py loads these at runtime
INSTALL_VLLM_FORK=${INSTALL_VLLM_FORK:-1}
# The vLLM fork has no C++/CUDA changes on top of upstream b8b302cde (2025-10-10). Its
# setup.py would pick a precompiled wheel via `git merge-base`, which fails on a submodule's
# detached HEAD and silently falls back to today's *nightly* wheel, built for a newer torch:
# `import vllm._C` then aborts with std::bad_alloc. The b8b302cde wheel is no longer
# served, so we pin the 0.11.0 release (same week, torch==2.8.0) and check that pin.
VLLM_PRECOMPILED_VERSION=${VLLM_PRECOMPILED_VERSION:-0.11.0}
# Unpinned deps resolve to today's releases, but SparseSpec 5c9616c is from Dec 2025.
# transformers 5.x moved rope_theta into config.rope_parameters, so SparseSpec's
# ModelArgs fails with "Missing required HF config fields: ['rope_theta']". Pin to
# the Oct 2025 release (within vLLM 0.11's transformers>=4.55.2).
TRANSFORMERS_VERSION=${TRANSFORMERS_VERSION:-4.57.1}
INSTALL_EVAL_SUITE=${INSTALL_EVAL_SUITE:-0}  # pulls an unpinned flash_attn source build
MODULES="gcc/12.2.0 cuda/12.9.1 miniforge/26.7.2-0"

mkdir -p "$REPO_DIR/logs" "$SSRL_SCRATCH"/{hf,pip-cache,tmp,conda-pkgs,results}
LOG="$REPO_DIR/logs/setup-$STAGE-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

step() { echo; echo "==== [$(date +%H:%M:%S)] $*"; }
warn() { echo "WARNING: $*" >&2; }
die() { echo "ERROR: $*" >&2; echo "(full log: $LOG)" >&2; exit 1; }

export HF_HOME="$SSRL_SCRATCH/hf" PIP_CACHE_DIR="$SSRL_SCRATCH/pip-cache" TMPDIR="$SSRL_SCRATCH/tmp"
export CONDA_PKGS_DIRS="$SSRL_SCRATCH/conda-pkgs" TORCH_CUDA_ARCH_LIST="9.0"
export MAX_JOBS=${MAX_JOBS:-8}  # be gentle on shared login nodes
CONSTRAINTS="$ENV_PREFIX/ssrl-constraints.txt"

load_modules() {
  set +u
  if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
      [ -f "$f" ] && . "$f" && break
    done
  fi
  type module >/dev/null 2>&1 || die "environment modules (lmod) not available"
  # shellcheck disable=SC2086
  module load $MODULES || die "module load $MODULES failed"
  set -u
  command -v nvcc >/dev/null || die "nvcc not found after loading cuda/12.9.1"
  export CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
}

activate_env() {
  set +u
  eval "$(conda shell.bash hook)"
  conda activate "$ENV_PREFIX" || die "cannot activate $ENV_PREFIX"
  set -u
}

stage_download() {
  step "download 1/7: toolchain + login-node checks"
  [ -z "${SLURM_JOB_ID:-}" ] || warn "running inside a Slurm job; downloads need internet, which login nodes have"
  curl -sfI --max-time 15 https://pypi.org/simple/ >/dev/null || die "no internet here; run the download stage on a login node"
  nvcc --version | tail -1
  gcc --version | head -1
  df -h "$HOME" | tail -1

  step "download 2/7: conda env (python 3.12) at $ENV_PREFIX"
  if [ ! -x "$ENV_PREFIX/bin/python" ]; then
    conda create -y -q -p "$ENV_PREFIX" python=3.12
  fi
  activate_env
  python --version
  python -m pip install -q -U pip wheel setuptools packaging ninja "cmake>=3.30.4"

  step "download 3/7: torch $TORCH_VERSION from $TORCH_INDEX (pinned via constraint)"
  python -m pip install -q "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
  write_constraints
  export PIP_CONSTRAINT="$CONSTRAINTS"
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

  step "download 4/7: SparseSpec @ $SPARSESPEC_REF"
  mkdir -p "$(dirname "$SPARSESPEC_DIR")"
  [ -d "$SPARSESPEC_DIR/.git" ] || git clone -q "$SPARSESPEC_REPO" "$SPARSESPEC_DIR"
  git -C "$SPARSESPEC_DIR" fetch -q origin
  git -C "$SPARSESPEC_DIR" checkout -q "$SPARSESPEC_REF"
  git -C "$SPARSESPEC_DIR" submodule update --init --recursive
  local head; head=$(git -C "$SPARSESPEC_DIR" rev-parse HEAD)
  case "$head" in "$SPARSESPEC_REF"*) echo "SparseSpec commit: $head";; *) die "checked out $head, expected $SPARSESPEC_REF";; esac

  step "download 5/7: SparseSpec python packages (README order)"
  cd "$SPARSESPEC_DIR"
  if [ "$INSTALL_EVAL_SUITE" = 1 ]; then
    (cd eval/benchmarks/latex2sympy && python -m pip install -e .)
    (cd eval/benchmarks && python -m pip install -r requirements.txt)
  else
    echo "skipping eval/benchmarks suite (INSTALL_EVAL_SUITE=0)"
  fi
  if [ "$INSTALL_VLLM_FORK" = 1 ]; then
    install_vllm_fork
  fi
  python -m pip install -e .
  # README: FlashInfer must be their customised fork; drop any copy a dependency pulled in.
  python -m pip uninstall -y -q flashinfer flashinfer-python 2>/dev/null || true
  (cd 3rdparty/flashinfer && python -m pip install --no-build-isolation --verbose --editable .)
  cd "$REPO_DIR"

  step "download 6/7: this repo + CPU tests"
  python -m pip install -q -e "$REPO_DIR[dev]"
  python -m pytest -q "$REPO_DIR/tests"

  step "download 7/7: model + datasets -> $HF_HOME"
  python - "$MODEL" $DATASETS <<'PY'
import sys
from huggingface_hub import snapshot_download
print("model:", snapshot_download(sys.argv[1]))
import datasets
for name in sys.argv[2:]:
    ds = datasets.load_dataset(name)
    print("dataset:", name, {k: len(v) for k, v in ds.items()})
PY
}

LOCKFILE="$REPO_DIR/scripts/engaging/requirements.lock"

write_constraints() {  # torch/transformers pins, plus every version in requirements.lock if it exists
  printf 'torch==%s\ntransformers==%s\n' "$TORCH_VERSION" "$TRANSFORMERS_VERSION" > "$CONSTRAINTS"
  if [ -f "$LOCKFILE" ]; then  # constraints can't hold direct URLs or editables: name==version lines only
    grep -E '^[A-Za-z0-9_.-]+==' "$LOCKFILE" | grep -viE '^(torch|transformers)==' >> "$CONSTRAINTS" || true
  fi
}

stage_lock() {  # freeze the working environment (after a passing smoke) so it can't drift
  activate_env
  python -m pip check || die "pip check reports conflicts; fix them before locking"
  { echo "# pip freeze --exclude-editable of $ENV_PREFIX on $(hostname), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# SparseSpec $(git -C "$SPARSESPEC_DIR" rev-parse HEAD); editables: SparseSpec, its vllm + flashinfer forks, this repo"
    python -m pip freeze --exclude-editable | grep -v '^#'
  } > "$LOCKFILE"
  write_constraints
  echo "wrote $LOCKFILE ($(grep -vc '^#' "$LOCKFILE") packages); $CONSTRAINTS now pins all of them"
}

install_vllm_fork() {
  local wheels="$SSRL_SCRATCH/wheels" whl
  mkdir -p "$wheels"
  PIP_CONSTRAINT= python -m pip download -q --no-deps "vllm==$VLLM_PRECOMPILED_VERSION" -d "$wheels"
  whl=$(ls "$wheels"/vllm-"$VLLM_PRECOMPILED_VERSION"-*.whl | head -1)
  python - "$whl" "$TORCH_VERSION" <<'PY' || die "precompiled vLLM wheel does not match torch $TORCH_VERSION"
import sys, zipfile
whl, torch_version = sys.argv[1:]
z = zipfile.ZipFile(whl)
meta = z.read(next(n for n in z.namelist() if n.endswith("METADATA"))).decode()
reqs = [l for l in meta.splitlines() if l.startswith("Requires-Dist: torch==")]
print("precompiled vLLM wheel:", whl, reqs)
sys.exit(0 if reqs == [f"Requires-Dist: torch=={torch_version}"] else 1)
PY
  (cd "$SPARSESPEC_DIR/3rdparty/vllm" && VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION="$whl" python -m pip install -e .)
}

stage_build() {
  step "build 1/1: RAFT (header-only libraft, needs nvcc + cmake >= 3.30.4)"
  activate_env
  export PIP_CONSTRAINT="$CONSTRAINTS"
  (cd "$SPARSESPEC_DIR/3rdparty/raft" && ./build.sh libraft) || die "RAFT build failed on $(hostname). If this node can't compile, run: sbatch scripts/engaging/build.sbatch"
}

write_env() {
  step "env.sh + results link"
  local commit; commit=$(git -C "$SPARSESPEC_DIR" rev-parse HEAD)
  cat > "$REPO_DIR/env.sh" <<ENV
# Generated by scripts/engaging/setup.sh on $(date -u +%Y-%m-%dT%H:%M:%SZ). Source before every session/job.
if ! type module >/dev/null 2>&1; then
  for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do [ -f "\$f" ] && . "\$f" && break; done
fi
module load $MODULES
eval "\$(conda shell.bash hook)"
conda activate "$ENV_PREFIX"
export CUDA_HOME="\$(dirname "\$(dirname "\$(command -v nvcc)")")"
export HF_HOME="$HF_HOME"
export PIP_CACHE_DIR="$PIP_CACHE_DIR"
export PIP_CONSTRAINT="$CONSTRAINTS"
export TORCH_CUDA_ARCH_LIST="9.0"
export SSRL_PROVIDER="mit-engaging"
export SSRL_SCRATCH="$SSRL_SCRATCH"
export SSRL_SPARSESPEC_DIR="$SPARSESPEC_DIR"
export SSRL_SPARSESPEC_COMMIT="$commit"
export SSRL_MODEL="$MODEL"
ENV
  # Raw results live on scratch (not backed up); the repo sees them as results/.
  if [ -L "$REPO_DIR/results" ]; then
    echo "results -> $(readlink "$REPO_DIR/results")"
  elif [ ! -e "$REPO_DIR/results" ]; then
    ln -s "$SSRL_SCRATCH/results" "$REPO_DIR/results"
    echo "linked results -> $SSRL_SCRATCH/results"
  else
    warn "$REPO_DIR/results is a real directory; leaving it (raw results will go to \$HOME, not scratch)"
  fi
}

load_modules
case "$STAGE" in
  download) stage_download; write_env;;
  build) stage_build; write_env;;
  pins) activate_env; write_constraints; export PIP_CONSTRAINT="$CONSTRAINTS"
        python -m pip install "transformers==$TRANSFORMERS_VERSION"
        python -m pip check || warn "pip check reports conflicts (see above)";;
  vllm) activate_env; export PIP_CONSTRAINT="$CONSTRAINTS"; install_vllm_fork
        # pip may have pulled stock flashinfer as a vLLM dependency; SparseSpec needs its fork.
        if python -c "import flashinfer, sys; sys.exit('3rdparty/flashinfer' not in flashinfer.__file__)" 2>/dev/null; then
          echo "flashinfer still points at the SparseSpec fork"
        else
          python -m pip uninstall -y -q flashinfer flashinfer-python 2>/dev/null || true
          (cd "$SPARSESPEC_DIR/3rdparty/flashinfer" && python -m pip install --no-build-isolation --editable .)
        fi;;
  lock) stage_lock;;
  all) stage_download; stage_build; write_env;;
  *) die "unknown stage '$STAGE' (all|download|build|vllm|pins|lock)";;
esac
step "done ($STAGE). Next: bash scripts/engaging/submit.sh smoke   (log: $LOG)"
