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
# --mem >= kv_cap host_mem_need_gib (~101 GiB): SparseSpec pins ~76 GiB of host RAM for its
# KV offload mirror; less hangs the node, then OOM-kills (jobs 30626228, 30628301, 30612231)
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
SSRL_SELF=slurm/job.sbatch SSRL_ARGV=("$@")
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR}/scripts/engaging/lib.sh"
ssrl_job_start  # env.sh, offline HF, node check (bad node -> resubmit with the same args, SSRL_RESUBMITS_LEFT times)

# Results record SLURM_JOB_ID, partition, node, GPU and commits via sparsespec_rl.results.run_metadata.
srun "$@"
