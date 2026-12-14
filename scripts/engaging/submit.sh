#!/usr/bin/env bash
# Submit Engaging jobs. Run on a LOGIN node from the repo root. Nothing is queued unless
# the dry run (runner.py check: no GPU, ~2 min) passes for that plan.
#
#   bash scripts/engaging/submit.sh smoke
#   bash scripts/engaging/submit.sh sweep_fixed|adapter_smoke|profile_rollout|exactness [--after JOBID] [--parallel N] [--time HH:MM:SS] [--id NAME]
#
#   --after JOBID   start only after that smoke job succeeds (afterok; failed smoke cancels them)
#   --parallel N    chunks running at once (default 3); each chunk resubmits until the plan is done
#   --out PATH     override the plan directory, including for smoke
#   --id NAME       output directory results/<plan>/NAME (default: date); reuse it to resume, or to
#                   add chunks on another --partition to the same sweep (cells are claimed, not split)
#   --partition P   override the script's partition, e.g. mit_preemptable (restartable jobs only:
#                   it can be preempted and requeued; the runner resumes unfinished cells)
set -euo pipefail
trap 'echo "submit.sh: failed at line $LINENO (rc $?): nothing more submitted"' ERR
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# shellcheck disable=SC1091
source scripts/engaging/lib.sh
[ -z "${SLURM_JOB_ID:-}" ] || { echo "run submit.sh on a login node, not inside a job"; exit 2; }
PLAN=${1:?usage: submit.sh smoke|sweep_fixed [options]}; shift
AFTER="" PARALLEL=3 TIME="" ID="" CHAIN=12 PARTITION="" OUT=""
while [ $# -gt 0 ]; do
  case $1 in
    --partition) PARTITION=$2; shift 2 ;;
    --after) AFTER=$2; shift 2 ;;
    --parallel) PARALLEL=$2; shift 2 ;;
    --time) TIME=$2; shift 2 ;;
    --id) ID=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --chain) CHAIN=$2; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
ssrl_env
if [ "$PLAN" != smoke ]; then export SSRL_SXM_ONLY=1; fi  # matched throughput: SXM H200 only (no NVL)

echo "==== dry run: $PLAN"
python scripts/engaging/runner.py check --plan "$PLAN" || { echo "dry run failed: nothing submitted"; exit 1; }
EXCL=$(ssrl_exclude_list)
account=()
if [[ -n "${SSRL_SBATCH_ACCOUNT:-}" ]]; then account+=(--account="$SSRL_SBATCH_ACCOUNT"); fi
# SSRL_OUT is inherited by smoke and by any continuation jobs.
if [[ -n "$OUT" ]]; then export SSRL_OUT="$OUT"; fi
echo "excluding: $EXCL"

case $PLAN in
  smoke)
    id=$(sbatch "${account[@]}" --parsable --exclude="$EXCL" ${PARTITION:+--partition="$PARTITION"} ${PARTITION:+--requeue} \
      --export=ALL,SSRL_RESUBMITS_LEFT=3,SSRL_CHAIN_LEFT=2,SSRL_PARALLEL=1 scripts/engaging/smoke.sbatch)
    echo "submitted smoke: $id${PARTITION:+ on $PARTITION}   (log: logs/ssrl-smoke-$id.out)"
    ;;
  sweep_fixed|adapter_smoke|profile_rollout|exactness|eval_adaptive|paper_rollout|bundles|budget_sweep|controller_v2|k_sweep|opt_smoke|opt_ablation|opt_system|opt_final|exact_opt|mech_probe|exact_b1|probe_smoke|opt_8b_smoke|opt_8b|opt_overlap|opt_overlap2|dense_check|opt_confirm|opt_8b_confirm)
    if [ -z "$AFTER" ] && ! python scripts/engaging/runner.py smoke-ok; then
      echo "no passing smoke for this environment: submit one and pass --after <its job id>"; exit 1
    fi
    ID=${ID:-$(date +%Y%m%d-%H%M)}
    OUT="${OUT:-results/$PLAN/$ID}"
    export SSRL_OUT="$OUT"
    NAME="ssrl-${PLAN//_/-}-$ID"; [ "$PLAN" = sweep_fixed ] && NAME="ssrl-sweep-$ID"  # sweep keeps its old name
    mkdir -p "$OUT"
    for _ in $(seq 1 "$PARALLEL"); do
      id=$(sbatch "${account[@]}" --parsable --job-name="$NAME" --exclude="$EXCL" ${TIME:+--time="$TIME"} \
        ${PARTITION:+--partition="$PARTITION"} ${PARTITION:+--requeue} \
        ${AFTER:+--dependency=afterok:$AFTER} \
        --export=ALL,SSRL_PLAN="$PLAN",SSRL_PARALLEL="$PARALLEL",SSRL_CHAIN_LEFT="$CHAIN",SSRL_RESUBMITS_LEFT=3,SSRL_SXM_ONLY=1 \
        scripts/engaging/sweep_fixed.sbatch)
      echo "submitted $PLAN chunk: $id   (log: logs/$NAME-$id.out)"
    done
    echo "progress: python scripts/engaging/runner.py status --plan $PLAN --out $OUT"
    ;;
  *) echo "unknown plan $PLAN"; exit 2 ;;
esac
