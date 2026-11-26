#!/bin/bash
# Smoke test on one H200: driver check, preflight, unit tests, SparseSpec dense + PillarAttn.
#   sbatch scripts/engaging/smoke.sbatch      (from the repo root on a login node)
# The first run also JIT-compiles FlashInfer kernels into ~/.cache/flashinfer (cached after).
#SBATCH --job-name=ssrl-smoke
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
set +u  # conda's activate scripts reference unset variables
# shellcheck disable=SC1091
source env.sh
set -u
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # everything was fetched on the login node
export MAX_JOBS=${SLURM_CPUS_PER_TASK:-16}
OUT="results/smoke/${SLURM_JOB_ID}"
mkdir -p "$OUT"

echo "job=${SLURM_JOB_ID} partition=${SLURM_JOB_PARTITION} node=${SLURMD_NODENAME} repo=$(git rev-parse HEAD) sparsespec=${SSRL_SPARSESPEC_COMMIT}"
nvidia-smi
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
if [ -z "$DRIVER" ] || [ "${DRIVER%%.*}" -lt 570 ]; then
  echo "ABORT: NVIDIA driver '${DRIVER}' < 570 (CUDA 12.8 wheels need >= 570)"
  echo "{\"driver\": \"${DRIVER}\", \"passed\": false, \"aborted\": \"driver < 570\"}" > "$OUT/status.json"
  exit 2
fi

declare -A STATUS
run_step() {  # run_step <name> <cmd...>; records pass/fail, keeps going
  local name=$1; shift
  echo; echo "==== [$(date +%H:%M:%S)] $name"
  if "$@" 2>&1 | tee "$OUT/$name.log"; then STATUS[$name]=pass; else STATUS[$name]=fail; fi
  echo "==== $name: ${STATUS[$name]}"
}
run_step preflight python scripts/preflight.py --require-sxm --out "$OUT/env"
run_step tests python -m pytest -q tests
run_step sparsespec bash scripts/engaging/smoke.sh "$OUT/sparsespec"

python - "$OUT" "${STATUS[preflight]}" "${STATUS[tests]}" "${STATUS[sparsespec]}" "$DRIVER" <<'PY'
import sys
from sparsespec_rl.results import run_metadata, write_json
out, pre, tests, ss, driver = sys.argv[1:]
steps = {"preflight": pre, "tests": tests, "sparsespec": ss}
write_json(f"{out}/status.json", {"steps": steps, "driver": driver, "passed": all(v == "pass" for v in steps.values())},
           run_metadata(seed=None, checkpoint_id="base:Qwen/Qwen3-1.7B", config={"job": "smoke"}))
print("steps:", steps)
PY
for s in preflight tests sparsespec; do [ "${STATUS[$s]}" = pass ] || exit 1; done
echo "SMOKE PASSED"
