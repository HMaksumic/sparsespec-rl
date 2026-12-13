#!/bin/bash
# Independent HuggingFace sampling reference for plan dense_check (scripts/engaging/hf_reference.py).
#
#   sbatch --partition=mit_normal_gpu,mit_preemptable --requeue scripts/engaging/hf_reference.sbatch
#
# Writes results/hf_reference/$SSRL_HF_ID (default: the job id, which survives requeue, so it resumes from its saved batches).
# ~256 requests x up to 16K tokens with plain transformers generate: about 1-1.5 h on one H200.
# To run on whichever GPU frees first, submit one job per GPU type with the same SSRL_HF_ID (see hf_reference.py):
#   for g in h200 h100 b200; do sbatch --gres=gpu:$g:1 --export=ALL,SSRL_HF_ID=<id> ... hf_reference.sbatch; done
# A second independent run: another SSRL_HF_ID and SSRL_HF_SAMPLE_SEED (default 1000).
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
export SSRL_GPU_PATTERN=${SSRL_GPU_PATTERN:-"H200|H100|B200"}  # accuracy only: any of these (all >= 80 GB) will do
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR}/scripts/engaging/lib.sh"
ssrl_job_start
OUT="results/hf_reference/${SSRL_HF_ID:-$SLURM_JOB_ID}"
mkdir -p "$OUT"
ssrl_log "out=$OUT"
# Stop cleanly before the time limit and continue in a new job (same GPU type, output and seed), since 256
# requests take ~5.6 h on an H100 and the limit is 4 h.
end=$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null)
deadline=$(date -d "$end" +%s 2>/dev/null || echo 0)
seed=${SSRL_HF_SAMPLE_SEED:-1000}
python scripts/engaging/hf_reference.py --out "$OUT" --sample_seed "$seed" --deadline "$deadline"
rc=$?
left=${SSRL_HF_CHAIN_LEFT:-3}
if [ "$rc" = 3 ] && [ "$left" -gt 0 ]; then
  gres=$(squeue -h -j "$SLURM_JOB_ID" -o %b 2>/dev/null | sed 's#^gres/##')
  new=$(ssrl_sbatch --parsable --job-name="$SLURM_JOB_NAME" --partition="${SSRL_HF_PARTITIONS:-mit_normal_gpu,mit_preemptable}" \
        --requeue --gres="${gres:-gpu:h200:1}" --exclude="$(ssrl_exclude_list)" \
        --export="ALL,SSRL_HF_ID=${SSRL_HF_ID:-$SLURM_JOB_ID},SSRL_HF_SAMPLE_SEED=$seed,SSRL_HF_CHAIN_LEFT=$((left - 1)),SSRL_RESUBMITS_LEFT=2" \
        "$SSRL_SELF") && ssrl_log "continuing in job $new ($((left - 1)) continuations left)" \
    || ssrl_log "ERROR: continuation submit failed"
fi
exit "$rc"
