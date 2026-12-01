#!/usr/bin/env bash
# Prefer scripts/run_inference.sh, which prepares missing assets before submission.
#SBATCH --job-name=inference-smoke
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=h200:1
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
  sparsespec_fixed|vllm|diagnose_vllm) ;;
  *) echo "Expected sparsespec_fixed, vllm, or diagnose_vllm" >&2; exit 2 ;;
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
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HOME="${HF_HOME:-$SSRL_BASE/.cache/huggingface}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONFAULTHANDLER=1 TORCH_SHOW_CPP_STACKTRACES=1
export SSRL_SPARSESPEC_COMMIT
SSRL_SPARSESPEC_COMMIT=$(git -C "$SSRL_BASE/third_party/SparseSpec" rev-parse HEAD)
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MAX_JOBS="$SLURM_CPUS_PER_TASK"
stage=gpu_preflight
python --version
nvidia-smi
stage=assets
if [[ "${1:-}" == sparsespec_fixed ]]; then
  bash scripts/prepare_inference.sh build
else
  python scripts/download_model.py "$SSRL_BASE/models/Qwen3-1.7B" --check-only
fi
if [[ "${1:-}" == diagnose_vllm ]]; then
  stage=diagnose_vllm
  srun python -u scripts/diagnose_vllm.py --model "$SSRL_BASE/models/Qwen3-1.7B" \
    --out "results/scratch/inference-diagnose_vllm-${SLURM_JOB_ID}.json"
else
  stage=smoke_test
  srun python -u scripts/smoke_inference.py --mode "${1:?sparsespec_fixed or vllm}" \
    --model "$SSRL_BASE/models/Qwen3-1.7B" \
    --out "results/scratch/inference-${1}-${SLURM_JOB_ID}.json"
fi
