#!/usr/bin/env bash
# Prefer scripts/run_inference.sh, which prepares missing assets before submission.
# This file runs inside the allocation: activate assets, verify GPU readiness, then
# launch one Python experiment. Resource directives below are the allocation request.
#SBATCH --job-name=inference
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=h200:1
# -c1 nodes lack the /orcd/scratch mount that results/ links to (job 31279380); node3101 (driver 620)
# fails CUDA init with error 919 (job 31277661). scripts/engaging/lib.sh keeps the full list.
#SBATCH --exclude=node3401-c1,node4100-c1,node3101
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/inference-%j.out
#SBATCH --error=logs/inference-%j.err
set -euo pipefail
stage=launcher
trap 'exit_status=$?; echo "Job ${SLURM_JOB_ID:-unknown}: stage=$stage exit=$exit_status" >&2' EXIT
case "${1:-}" in
  sparsespec_fixed|sparsespec_dense|sparsespec_adaptive|vllm|diagnose_vllm|profile|benchmark|validate|example|grpo|grpo_smoke|grpo_probe|rollouts) ;;
  *) echo "Unknown inference mode" >&2; exit 2 ;;
esac
cd "${SLURM_SUBMIT_DIR:?}"
export SSRL_BASE="${SSRL_BASE:-$PWD}"
echo "job=${SLURM_JOB_ID:-unknown} host=$(hostname) mode=$1 base=$SSRL_BASE"
[[ -x "$SSRL_BASE/.conda-sparsespec/bin/python" ]] || {
  echo "Run bash scripts/run_inference.sh ${1:-sparsespec_fixed} on the login node first." >&2; exit 1;
}
# Conda CUDA activation hooks may read unset optional variables.
stage=conda_activation
set +u
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$SSRL_BASE/.conda-sparsespec"
set -u
export CUDA_HOME="$CONDA_PREFIX" INSTALL_PREFIX="$CONDA_PREFIX"
# Give native extensions the Conda CUDA libraries; keep model access offline so
# an incomplete preparation fails instead of downloading during allocated GPU time.
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HOME="${HF_HOME:-$SSRL_BASE/.cache/huggingface}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONFAULTHANDLER=1 TORCH_SHOW_CPP_STACKTRACES=1 TORCH_DISABLE_ADDR2LINE=1
# Variable response lengths otherwise leave many differently sized cached blocks.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export SSRL_SPARSESPEC_COMMIT
SSRL_SPARSESPEC_COMMIT=$(git -C "$SSRL_BASE/third_party/SparseSpec" rev-parse HEAD)
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MAX_JOBS="$SLURM_CPUS_PER_TASK"
# Match CPU/build concurrency to the scheduler allocation and print GPU evidence
# before engine construction, so early native failures still leave useful logs.
stage=gpu_preflight
python --version
nvidia-smi
# Use the same Slurm step/device restrictions as training. NVML/nvidia-smi alone
# can pass on a node whose CUDA fabric is not initialized (job 32257503).
arch_file="logs/cuda-arch-${SLURM_JOB_ID}.txt"
srun python -u scripts/gpu_readiness.py --arch-file "$arch_file"
# FlashInfer JIT also runs during generation, outside the build subprocess.
export TORCH_CUDA_ARCH_LIST
TORCH_CUDA_ARCH_LIST=$(cat "$arch_file")
# Preserve previous caches; never load the unpatched attention .so on this retry.
export FLASHINFER_WORKSPACE_BASE="$SSRL_BASE/.cache/flashinfer-cooperative-v1"
echo "FlashInfer patched workspace: $FLASHINFER_WORKSPACE_BASE"
python -u -c 'import torch, transformers; print("torch", torch.__version__, torch.__file__, "transformers", transformers.__version__, "CUDA", torch.version.cuda, flush=True)'
stage=assets
needs_native=1
if [[ "$1" == grpo || "$1" == grpo_smoke ]]; then
  backend=vllm
  if [[ "$1" == grpo_smoke ]]; then backend=fixed; fi
  expect_backend=0
  for argument in "${@:2}"; do
    if [[ "$expect_backend" == 1 ]]; then
      backend="$argument"; expect_backend=0
    elif [[ "$argument" == --backend ]]; then
      expect_backend=1
    elif [[ "$argument" == --backend=* ]]; then
      backend="${argument#--backend=}"
    fi
  done
  if [[ "$backend" == vllm || "$backend" == hf ]]; then needs_native=0; fi
elif [[ "$1" == vllm || "$1" == diagnose_vllm ]]; then
  needs_native=0
elif [[ "$1" == validate || "$1" == benchmark ]]; then
  # A focused vLLM run uses the same validator without SparseSpec/RAFT setup.
  selected_modes=()
  collecting_modes=0
  for argument in "${@:2}"; do
    case "$argument" in
      --modes) collecting_modes=1; selected_modes=() ;;
      --*) collecting_modes=0 ;;
      *) if [[ "$collecting_modes" == 1 ]]; then selected_modes+=("$argument"); fi ;;
    esac
  done
  if [[ "${#selected_modes[@]}" -gt 0 ]]; then
    needs_native=0
    for mode in "${selected_modes[@]}"; do
      if [[ "$mode" != vllm ]]; then needs_native=1; fi
    done
  fi
fi
if [[ "$needs_native" == 1 ]]; then
  # SparseSpec's missing RAFT headers require the allocated GPU architecture.
  # vLLM-only validation checks local weights and avoids this unrelated build.
  srun bash scripts/prepare_inference.sh build
else
  python scripts/download_model.py "$SSRL_BASE/models/Qwen3-1.7B" --check-only
fi
if [[ "$1" == rollouts ]]; then
  stage=rollouts
  srun python -u scripts/rollout_experiment.py --model "$SSRL_BASE/models/Qwen3-1.7B" \
    --out results/scratch/rollouts-paper "${@:2}"
elif [[ "$1" == grpo_probe ]]; then
  stage=grpo_probe
  srun python -u scripts/grpo_memory_probe.py --model "$SSRL_BASE/models/Qwen3-1.7B" \
    --out "results/scratch/grpo-memory-probe-${SLURM_JOB_ID}" "${@:2}"
elif [[ "$1" == grpo_smoke ]]; then
  stage=grpo_smoke
  srun python -u scripts/grpo_smoke.py --model "$SSRL_BASE/models/Qwen3-1.7B" \
    --out "results/scratch/grpo-smoke-${SLURM_JOB_ID}" "${@:2}"
elif [[ "$1" == grpo ]]; then
  stage=grpo
  source scripts/grpo_defaults.sh
  echo "GRPO defaults: ${GRPO_DEFAULT_ARGS[*]} (explicit arguments override)"
  srun python -u -m sparsespec_rl.grpo.train --model "$SSRL_BASE/models/Qwen3-1.7B" \
    --out "results/scratch/grpo-${SLURM_JOB_ID}.jsonl" "${GRPO_DEFAULT_ARGS[@]}" "${@:2}"
elif [[ "$1" == profile || "$1" == benchmark || "$1" == validate || "$1" == example ]]; then
  # All public experiments share the Python coordinator. Its child workers inherit
  # this allocation; neither the coordinator nor those workers submit more jobs.
  stage="$1"
  srun python -u scripts/inference_tools.py "$1" --model "$SSRL_BASE/models/Qwen3-1.7B" \
    --out "results/scratch/${1}-${SLURM_JOB_ID}" "${@:2}"
else
  # Legacy backend names are focused selections of the one validation suite.
  selected_mode="$1"
  if [[ "$selected_mode" == diagnose_vllm ]]; then selected_mode=vllm; fi
  stage=validate
  srun python -u scripts/inference_tools.py validate --modes "$selected_mode" \
    --model "$SSRL_BASE/models/Qwen3-1.7B" \
    --out "results/scratch/validate-${SLURM_JOB_ID}" "${@:2}"
fi
