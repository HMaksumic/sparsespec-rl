#!/bin/bash
# Generic GPU job on MIT Engaging. Usage (from the repo root on a login node):
#   sbatch --job-name=profile-s0.05 slurm/job.sbatch python scripts/<script>.py --seed 0 ...
# Final results: mit_normal_gpu on H200 only (6 h limit, not preemptable).
# Restartable profiling only: override with  sbatch --partition=mit_preemptable --time=2-00:00:00 ...
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3401-c1,node4100-c1   # see SSRL_STATIC_EXCLUDE in scripts/engaging/lib.sh
#SBATCH --cpus-per-task=16
# --mem >= kv_cap host_mem_need_gib (152 GiB): SparseSpec pins a host mirror of 1.5x the KV pool
# (125.8 GiB for 785K tokens), which PyTorch rounds up to a power of two (128 GiB). Less hangs
# the node, then OOM-kills (jobs 30626228, 30628301, 30612231, 30703499). ~257 GB RAM per H200.
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
SSRL_SELF=slurm/job.sbatch SSRL_ARGV=("$@")
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR}/scripts/engaging/lib.sh"
ssrl_job_start  # env.sh, offline HF, node check (bad node -> resubmit with the same args, SSRL_RESUBMITS_LEFT times)

# Results record SLURM_JOB_ID, partition, node, GPU and commits via sparsespec_rl.results.run_metadata.
srun "$@"
