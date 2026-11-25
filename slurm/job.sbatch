#!/bin/bash
# Generic GPU job for MIT Engaging. Usage:
#   sbatch --job-name=profile-s0.05 slurm/job.sbatch python scripts/<script>.py --seed 0 ...
# Fill in the partition/account for your allocation. Don't run GPU work on login nodes.
#SBATCH --partition=FILL_ME
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

# Environment: load modules / activate the env here once the SparseSpec stack is pinned.
# module load cuda/12.x
# source .venv/bin/activate

echo "job=${SLURM_JOB_ID} host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv

# Results record SLURM_JOB_ID, git commit and GPU via sparsespec_rl.results.run_metadata.
srun "$@"
