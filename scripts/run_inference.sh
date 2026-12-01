#!/usr/bin/env bash
# One command: prepare missing local assets, then submit the GPU test.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  sparsespec_fixed|vllm|diagnose_vllm) ;;
  *) echo "Usage: bash scripts/run_inference.sh {sparsespec_fixed|vllm|diagnose_vllm}" >&2; exit 2 ;;
esac
export SSRL_BASE="${SSRL_BASE:-$PWD}"
mkdir -p logs
# Pipefail prevents submitting when any download/install/preflight step fails.
bash scripts/prepare_inference.sh 2>&1 | tee -a logs/inference-setup.log >&2
sbatch --parsable --export=ALL slurm/inference.sbatch "$1"
