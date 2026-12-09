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
submission_options=(--parsable --export=ALL)
# Job 32257503 failed at cudaGetDeviceCount on this host, before any model load.
# Override with a different list, or an explicit empty value after admin repair.
excluded_nodes=${SSRL_EXCLUDE_NODES-node2433}
if [[ -n "$excluded_nodes" ]]; then
  submission_options+=(--exclude="$excluded_nodes")
fi
# Forward the complete argument list, including profiles/backend selections, with
# its original quoting. GPU execution belongs to the batch script, not this wrapper.
if [[ "$1" == grpo ]]; then
  source scripts/grpo_defaults.sh
  # All input/config/tokenizer checks run on the login node, with no CUDA use,
  # native imports, weight loading or output writes, before entering the queue.
  "$SSRL_BASE/.conda-sparsespec/bin/python" -u -m sparsespec_rl.grpo.train \
    --preflight-only --model "$SSRL_BASE/models/Qwen3-1.7B" \
    --out results/scratch/preflight-grpo.jsonl "${GRPO_DEFAULT_ARGS[@]}" "${@:2}" >&2
  # This is a requested allocation, not an assumption about the partition limit.
  # Override for local cluster policy or a continuation of a longer training run.
  sbatch "${submission_options[@]}" --time="${SSRL_GRPO_TIME:-06:00:00}" \
    --mem="${SSRL_GRPO_HOST_MEM:-128G}" slurm/inference.sbatch "$@"
else
  sbatch "${submission_options[@]}" slurm/inference.sbatch "$@"
fi
