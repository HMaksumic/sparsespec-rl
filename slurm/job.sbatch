#!/bin/bash
# Generic GPU job on MIT Engaging. Usage (from the repo root on a login node):
#   sbatch --job-name=profile-s0.05 slurm/job.sbatch python scripts/<script>.py --seed 0 ...
# Final results: mit_normal_gpu on H200 only (6 h limit, not preemptable).
# Restartable profiling only: override with  sbatch --partition=mit_preemptable --time=2-00:00:00 ...
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
set +u  # conda's activate scripts reference unset variables
# shellcheck disable=SC1091
source env.sh
set -u
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

echo "job=${SLURM_JOB_ID} partition=${SLURM_JOB_PARTITION} node=${SLURMD_NODENAME} commit=$(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv

# Results record SLURM_JOB_ID, partition, node, GPU and commits via sparsespec_rl.results.run_metadata.
srun "$@"
