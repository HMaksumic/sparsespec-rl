#!/usr/bin/env bash
# Preferred correctness command: bash scripts/run_inference.sh validate.
# Prepare missing local assets, then submit the selected validation/experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  sparsespec_fixed|sparsespec_dense|sparsespec_adaptive|vllm|diagnose_vllm|profile|benchmark|validate|example|grpo) ;;
  *) echo "Usage: bash scripts/run_inference.sh MODE [tool arguments]" >&2; exit 2 ;;
esac
export SSRL_BASE="${SSRL_BASE:-$PWD}"
mkdir -p logs
# Setup runs in a child shell; the batch job activates the same environment after
# allocation. Keep setup output on stderr so command substitution captures only ID.
# Pipefail prevents submitting when any download/install/preflight step fails.
bash scripts/prepare_inference.sh 2>&1 | tee -a logs/inference-setup.log >&2
# Forward the complete argument list, including profiles/backend selections, with
# its original quoting. GPU execution belongs to the batch script, not this wrapper.
if [[ "$1" == grpo ]]; then
  # This is a requested allocation, not an assumption about the partition limit.
  # Override for local cluster policy or a continuation of a longer training run.
  sbatch --parsable --export=ALL --time="${SSRL_GRPO_TIME:-06:00:00}" \
    --mem="${SSRL_GRPO_HOST_MEM:-128G}" slurm/inference.sbatch "$@"
else
  sbatch --parsable --export=ALL slurm/inference.sbatch "$@"
fi
