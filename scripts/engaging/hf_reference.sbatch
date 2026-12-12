#!/bin/bash
# Independent HuggingFace sampling reference for plan dense_check (scripts/engaging/hf_reference.py).
#
#   sbatch --partition=mit_normal_gpu,mit_preemptable --requeue scripts/engaging/hf_reference.sbatch
#
# Writes results/hf_reference/$SSRL_HF_ID (default: the job id, which survives requeue, so it resumes from its saved batches).
# ~256 requests x up to 16K tokens with plain transformers generate: about 1-1.5 h on one H200.
# To run on whichever GPU frees first, submit one job per GPU type with the same SSRL_HF_ID (see hf_reference.py):
#   for g in h200 h100 b200; do sbatch --gres=gpu:$g:1 --export=ALL,SSRL_HF_ID=<id> ... hf_reference.sbatch; done
# Any GPU with >= 80 GB works: batch 32 x 16K tokens needs about 60 GB of KV cache.
#SBATCH --job-name=ssrl-hf-reference
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3401-c1,node4100-c1,node3101
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
SSRL_SELF=scripts/engaging/hf_reference.sbatch
export SSRL_GPU_PATTERN=${SSRL_GPU_PATTERN:-"H200|H100 80GB HBM3|H100 SXM|B200"}  # accuracy only, so any 80 GB+ GPU
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR}/scripts/engaging/lib.sh"
ssrl_job_start
OUT="results/hf_reference/${SSRL_HF_ID:-$SLURM_JOB_ID}"
mkdir -p "$OUT"
ssrl_log "out=$OUT"
python scripts/engaging/hf_reference.py --out "$OUT"
