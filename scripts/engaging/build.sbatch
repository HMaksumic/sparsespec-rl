#!/bin/bash
# Fallback: run the compile stage on a compute node, if the login node can't compile.
# Downloads must already be done on a login node (compute nodes may lack internet).
#SBATCH --job-name=ssrl-build
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3401-c1,node4100-c1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
MAX_JOBS=16 bash scripts/engaging/setup.sh build
