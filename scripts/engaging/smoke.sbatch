#!/bin/bash
# Smoke test on one H200: node check, preflight, unit tests, then the `smoke` plan of
# scripts/engaging/runner.py (dense, s=0.05 and the B=256/s=0.10 draft-KV worst case, asserts on).
# A pass is recorded for this exact environment (runner.py mark-smoke-passed); sweeps need it.
#
#   bash scripts/engaging/submit.sh smoke      (login node: dry-runs first, then submits this)
#
# Bad node -> resubmits itself elsewhere. Out of time (e.g. a slow first FlashInfer JIT) ->
# a continuation job resumes in the same directory; finished cells are kept.
#SBATCH --job-name=ssrl-smoke
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3401-c1,node4100-c1
#SBATCH --cpus-per-task=16
# --mem >= kv_cap host_mem_need_gib (152 GiB): SparseSpec pins a host mirror of 1.5x the KV pool
# (125.8 GiB for 785K tokens), which PyTorch rounds up to a power of two (128 GiB). Less hangs
# the node, then OOM-kills (jobs 30626228, 30628301, 30612231, 30703499). ~257 GB RAM per H200.
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
SSRL_SELF=scripts/engaging/smoke.sbatch
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR}/scripts/engaging/lib.sh"
ssrl_job_start
export SSRL_PLAN=smoke SSRL_OUT=${SSRL_OUT:-results/smoke/${SLURM_JOB_ID}}
mkdir -p "$SSRL_OUT"
ssrl_log "out=$SSRL_OUT"

ssrl_step preflight "$SSRL_OUT" python scripts/preflight.py --require-sxm --out "$SSRL_OUT/env" \
  || ssrl_bad_node "preflight failed (GPU type or bandwidth; see $SSRL_OUT/preflight.log)"
ssrl_step tests "$SSRL_OUT" python -m pytest -q tests || { echo "ABORT: unit tests failed"; exit 1; }

ssrl_step cells "$SSRL_OUT" python scripts/engaging/runner.py run --plan smoke --out "$SSRL_OUT"
rc=$?
python scripts/engaging/runner.py status --plan smoke --out "$SSRL_OUT"
case $rc in
  0) ;;
  75) ssrl_continue; exit 75 ;;
  76) ssrl_bad_node "runner reported a node problem (see $SSRL_OUT/cells.log)" ;;
  77) echo "SMOKE HALTED: $(cat "$SSRL_OUT/HALT")"; exit 1 ;;
  *) echo "SMOKE FAILED (runner rc $rc)"; exit 1 ;;
esac
python scripts/engaging/runner.py mark-smoke-passed --out "$SSRL_OUT" || { echo "SMOKE FAILED"; exit 1; }
echo "SMOKE PASSED"
