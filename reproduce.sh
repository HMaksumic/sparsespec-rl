#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

usage() {
    cat <<'HELP'
Usage:
  bash reproduce.sh                       Regenerate archived headline results (CPU).
  bash reproduce.sh results [--out DIR]   Same, with an optional output path.
  bash reproduce.sh paper --dry-run       Show the Engaging rollout plan.
  bash reproduce.sh paper --yes [RUN_ID]  Submit the documented 1.7B and 8B comparisons.
  bash reproduce.sh paper-status RUN_ID   Check the jobs and analyze completed plans.

For GPU jobs, follow the README's Engaging setup, prepare DAPO and cache
Qwen3-8B. Use SSRL_PARTITION to override the default Slurm partitions.
HELP
}

plans=(opt_final opt_confirm opt_8b opt_8b_confirm)
command=${1:-results}
if [[ $# -gt 0 ]]; then shift; fi
case "$command" in
    results)
        exec "${PYTHON:-python3}" scripts/reproduce_headlines.py "$@"
        ;;
    -h|--help|help)
        usage
        exit 0
        ;;
    paper)
        if [[ ${1:-} == --dry-run && $# -eq 1 ]]; then
            printf 'Engaging plans:\n'
            printf '  %s\n' smoke opt_final opt_confirm opt_8b_smoke opt_8b opt_8b_confirm
            exit 0
        fi
        if [[ ${1:-} != --yes || $# -gt 2 ]]; then usage >&2; exit 2; fi
        run_id=${2:-reproduce-$(date -u +%Y%m%d-%H%M%S)}
        ;;
    paper-status)
        if [[ $# -ne 1 ]]; then usage >&2; exit 2; fi
        run_id=$1
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac

if [[ ! "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    echo "Use a run ID containing letters, numbers, dots, underscores or hyphens." >&2
    exit 2
fi
source scripts/engaging/lib.sh
ssrl_env

if [[ "$command" == paper-status ]]; then
    incomplete=0
    for plan in "${plans[@]}"; do
        out="results/$plan/$run_id"
        if [[ ! -d "$out/cells" ]]; then
            printf '%s: waiting for cell outputs in %s\n' "$plan" "$out"
            incomplete=1
            continue
        fi
        python scripts/engaging/runner.py status --plan "$plan" --out "$out"
        if python -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(not (d["done"] == d["n_cells"] > 0 and not d["halted"]))' "$out/summary.json"; then
            python scripts/analyze_opt.py "$out" --json "$out/analysis.json"
        else
            incomplete=1
        fi
    done
    exit "$incomplete"
fi

if [[ ! -s "$SSRL_SCRATCH/data/dapo_math17k_unique.jsonl" ]]; then
    echo "Prepare the DAPO dataset using the README before submitting." >&2
    exit 1
fi
python scripts/engaging/runner.py check --plan opt_8b_smoke

partition=${SSRL_PARTITION:-mit_normal_gpu,mit_preemptable}
receipts="results/scratch/one-click/$run_id"
mkdir -p "$(dirname "$receipts")"
mkdir "$receipts"

submit() {
    local plan=$1
    shift
    bash scripts/engaging/submit.sh "$plan" --partition "$partition" "$@" | tee "$receipts/$plan.log"
}

job_id() {
    awk '$1 == "submitted" {sub(/;.*/, "", $3); sub(/;.*/, "", $4); candidate=($2 == "smoke:" ? $3 : $4); if(candidate ~ /^[0-9]+$/) id=candidate} END {if(id) print id; else exit 1}' "$1"
}

submit smoke
smoke_id=$(job_id "$receipts/smoke.log")
submit opt_final --parallel 1 --after "$smoke_id" --id "$run_id"
submit opt_confirm --parallel 1 --after "$smoke_id" --id "$run_id"
submit opt_8b_smoke --parallel 1 --after "$smoke_id" --id "$run_id"
smoke_8b_id=$(job_id "$receipts/opt_8b_smoke.log")
submit opt_8b --parallel 1 --after "$smoke_8b_id" --id "$run_id"
submit opt_8b_confirm --parallel 1 --after "$smoke_8b_id" --id "$run_id"
printf '\nCheck progress and generate analysis: bash reproduce.sh paper-status %s\n' "$run_id"
