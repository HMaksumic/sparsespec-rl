#!/bin/bash
# Score saved rollouts under the model with plain HuggingFace (scripts/engaging/hf_score.py): mean excess surprisal
# over entropy per cell, which is 0 for a correct sampler. Locates the dense path's error (by position, tail tokens).
#
#   sbatch --partition=mit_normal_gpu,mit_preemptable --requeue --gres=gpu:h100:1 scripts/engaging/hf_score.sbatch
#
# Writes results/hf_score/<job id>.json. 7 cells x 64 requests x ~9K tokens: forward passes only, ~20-40 min.
#SBATCH --job-name=ssrl-hf-score
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3401-c1,node4100-c1,node3101
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
SSRL_SELF=scripts/engaging/hf_score.sbatch
export SSRL_GPU_PATTERN=${SSRL_GPU_PATTERN:-"H200|H100|B200"}  # forward passes only: any of these will do
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR}/scripts/engaging/lib.sh"
ssrl_job_start
F=results/opt_final/20261211-1215/cells
D=results/dense_check/20261212-1124/cells
python scripts/engaging/hf_score.py --out "results/hf_score/${SLURM_JOB_ID}.json" \
  --cell hf_ref=results/hf_reference/32793709/cells/hf_ref \
  --cell base=$F/rep1_base --cell gp_s4=$F/rep1_gp_s4 --cell base_b16=$D/base_b16 \
  --cell dense=$F/rep1_dense --cell dense_rep3=$F/rep3_dense --cell dense_b16=$D/dense_b16
