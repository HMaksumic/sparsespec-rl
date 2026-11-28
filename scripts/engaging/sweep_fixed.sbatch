#!/bin/bash
# One chunk of the fixed-budget sweep (plan `sweep_fixed` in scripts/engaging/runner.py):
# {dense, s=0.03, 0.05, 0.10} x max_batch_size {32,128,256} x 2 reps, N=2B, clip 8192,
# AIME, k=6, num_min_budget=128, one capped KV pool for all. Stock run.py, no adapter.
#
#   bash scripts/engaging/submit.sh sweep_fixed [--after <smoke job>] [--parallel 3]
#
# Chunks share results/sweep_fixed/<id>/ and claim cells one at a time, so they can run in
# parallel, hit the time limit, or die without losing finished cells. A chunk that ends
# with cells still pending submits the next chunk itself (SSRL_CHAIN_LEFT bounds this).
# It refuses to start unless a smoke passed in this exact environment.
#SBATCH --job-name=ssrl-sweep
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3401-c1,node4100-c1
#SBATCH --cpus-per-task=16
# --mem >= kv_cap host_mem_need_gib (152 GiB): SparseSpec pins a host mirror of 1.5x the KV pool
# (125.8 GiB for 785K tokens), which PyTorch rounds up to a power of two (128 GiB). Less hangs
# the node, then OOM-kills (jobs 30626228, 30628301, 30612231, 30703499). ~257 GB RAM per H200.
#SBATCH --mem=200G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
SSRL_SELF=scripts/engaging/sweep_fixed.sbatch
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR}/scripts/engaging/lib.sh"
ssrl_job_start
export SSRL_PLAN=${SSRL_PLAN:-sweep_fixed}  # also runs adapter_smoke etc. (submit.sh sets it)
: "${SSRL_OUT:?submit with scripts/engaging/submit.sh sweep_fixed}"
mkdir -p "$SSRL_OUT/jobs/$SLURM_JOB_ID"
ssrl_log "out=$SSRL_OUT"

python scripts/engaging/runner.py smoke-ok || { echo "ABORT: no passing smoke for this environment"; exit 1; }
ssrl_step preflight "$SSRL_OUT/jobs/$SLURM_JOB_ID" python scripts/preflight.py --require-sxm --out "$SSRL_OUT/env" \
  || ssrl_bad_node "preflight failed (GPU type or bandwidth)"

ssrl_step cells "$SSRL_OUT/jobs/$SLURM_JOB_ID" python scripts/engaging/runner.py run --plan "$SSRL_PLAN" --out "$SSRL_OUT"
rc=$?
python scripts/engaging/runner.py status --plan "$SSRL_PLAN" --out "$SSRL_OUT"
case $rc in
  76) ssrl_bad_node "runner reported a node problem" ;;
  77) echo "SWEEP HALTED: $(cat "$SSRL_OUT/HALT")"; exit 1 ;;
esac
ssrl_continue
case $rc in 0|75) exit 0 ;; *) exit "$rc" ;; esac  # 75 = handed off to the next chunk
