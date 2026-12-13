#!/usr/bin/env bash
# Preferred correctness command: bash scripts/run_inference.sh validate.
# Prepare missing local assets, then submit the selected validation/experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  sparsespec_fixed|sparsespec_dense|sparsespec_adaptive|vllm|diagnose_vllm|profile|benchmark|validate|example|grpo|grpo_smoke|grpo_probe|rollouts) ;;
  *) echo "Usage: bash scripts/run_inference.sh MODE [tool arguments]" >&2; exit 2 ;;
esac
export SSRL_BASE="${SSRL_BASE:-$PWD}"
mkdir -p logs
# Setup runs in a child shell; the batch job activates the same environment after
# allocation. Keep setup output on stderr so command substitution captures only ID.
# Pipefail prevents submitting when any download/install/preflight step fails.
bash scripts/prepare_inference.sh 2>&1 | tee -a logs/inference-setup.log >&2
submission_options=(--parsable --export=ALL)
if [[ -n "${SSRL_GPU_TYPE:-}" ]]; then
  submission_options+=(--gpus="${SSRL_GPU_TYPE}:1")
fi
# Optional manual exclusions; a single readiness failure does not blacklist a host.
excluded_nodes=${SSRL_EXCLUDE_NODES:-}
if [[ -n "$excluded_nodes" ]]; then
  submission_options+=(--exclude="$excluded_nodes")
fi
# Forward the complete argument list, including profiles/backend selections, with
# its original quoting. GPU execution belongs to the batch script, not this wrapper.
if [[ "$1" == rollouts ]]; then
  # CPU checks include every requested checkpoint and an existing resumable plan.
  "$SSRL_BASE/.conda-sparsespec/bin/python" -u scripts/rollout_experiment.py \
    --preflight-only --model "$SSRL_BASE/models/Qwen3-1.7B" \
    --out results/scratch/rollouts-paper "${@:2}" >&2
  sbatch "${submission_options[@]}" --time="${SSRL_ROLLOUT_TIME:-06:00:00}" \
    --mem="${SSRL_ROLLOUT_HOST_MEM:-128G}" slurm/inference.sbatch "$@"
elif [[ "$1" == grpo_probe ]]; then
  # Full checkpoint/optimizer reads belong to the allocation, never the login node.
  sbatch "${submission_options[@]}" --time="${SSRL_PROBE_TIME:-00:30:00}" \
    --mem="${SSRL_PROBE_HOST_MEM:-128G}" slurm/inference.sbatch "$@"
elif [[ "$1" == grpo_smoke ]]; then
  "$SSRL_BASE/.conda-sparsespec/bin/python" -u scripts/grpo_smoke.py \
    --preflight-only --model "$SSRL_BASE/models/Qwen3-1.7B" \
    --out results/scratch/preflight-grpo-smoke "${@:2}" >&2
  sbatch "${submission_options[@]}" --time="${SSRL_SMOKE_TIME:-00:20:00}" \
    --mem="${SSRL_SMOKE_HOST_MEM:-32G}" slurm/inference.sbatch "$@"
elif [[ "$1" == grpo ]]; then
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
