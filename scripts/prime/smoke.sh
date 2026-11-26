#!/usr/bin/env bash
# Smallest possible end-to-end check that SparseSpec runs on this box: a few requests
# with dense (kv_cache=full) and with PillarAttn speculation (kv_cache=pillar).
# Run ON the instance after setup.sh:   source env.sh && bash scripts/prime/smoke.sh
#
# Flags come from SparseSpec's serve/run.py argparse and scripts/example-single.sh.
# This is not a benchmark: tiny batch, short clip, no warm-up discipline.
set -euo pipefail
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
: "${SSRL_SPARSESPEC_DIR:?source env.sh first}"
MODEL=${SSRL_MODEL:-Qwen/Qwen3-1.7B}
OUT="$REPO_DIR/results/scratch/smoke/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"

export PYTHONOPTIMIZE=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
cd "$SSRL_SPARSESPEC_DIR/serve"
for kv in full pillar; do
  echo "==== kv_cache=$kv"
  torchrun --standalone --nproc_per_node=1 run.py \
    --model_name "$MODEL" --tp_ranks 1 --dtype bfloat16 \
    --num_requests 16 --max_batch_size 16 --clip_length 2048 --chunk_size 2048 \
    --mem_fraction 0.85 --temperature 0.6 --admit_policy offloading \
    --kv_cache "$kv" --spec_stride 6 --budget_ratio 0.05 --num_min_budget 128 \
    --cuda_graph --result_dir "$OUT/$kv" 2>&1 | tee "$OUT/$kv.log"
done
echo "smoke outputs: $OUT"
