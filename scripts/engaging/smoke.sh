#!/usr/bin/env bash
# Smallest end-to-end SparseSpec check: 16 requests, dense (kv_cache=full) and PillarAttn.
# Called by smoke.sbatch inside a GPU job (after `source env.sh`).   Usage: smoke.sh <out_dir>
# Flags from SparseSpec serve/run.py @ 5c9616c. Every run uses the same capped KV pool
# (scripts/kv_cap.py) so that s up to 0.2 can't trip the 131,072-token draft-KV assert on H200.
set -euo pipefail
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OUT=${1:?usage: smoke.sh <out_dir>}
: "${SSRL_SPARSESPEC_DIR:?source env.sh first}"
MODEL=${SSRL_MODEL:-Qwen/Qwen3-1.7B}
mkdir -p "$OUT"
OUT=$(readlink -f "$OUT")

python "$REPO_DIR/scripts/kv_cap.py" --model "$MODEL" --field json | tee "$OUT/kv_cap.json"
MAX_MEM_GB=$(python "$REPO_DIR/scripts/kv_cap.py" --model "$MODEL" --field gb)
CAP_TOKENS=$(python "$REPO_DIR/scripts/kv_cap.py" --model "$MODEL" --field tokens)

export PYTHONOPTIMIZE=1
cd "$SSRL_SPARSESPEC_DIR/serve"
for kv in full pillar; do
  echo "==== kv_cache=$kv  (max_mem_per_rank=${MAX_MEM_GB} GB -> pool cap ${CAP_TOKENS} tokens)"
  torchrun --standalone --nproc_per_node=1 run.py \
    --model_name "$MODEL" --tp_ranks 1 --dtype bfloat16 \
    --num_requests 16 --max_batch_size 16 --clip_length 2048 --chunk_size 2048 \
    --mem_fraction 0.9 --max_mem_per_rank "$MAX_MEM_GB" --temperature 0.6 \
    --admit_policy offloading --dataset_name aime \
    --kv_cache "$kv" --spec_stride 6 --budget_ratio 0.05 --num_min_budget 128 \
    --cuda_graph --result_dir "$OUT/$kv" 2>&1 | tee "$OUT/$kv.log"
  # The pool SparseSpec actually allocated must not exceed the cap.
  pool_k=$(grep -o 'tokens per rank: [0-9]*K' "$OUT/$kv.log" | tail -1 | grep -o '[0-9]*' || true)
  [ -n "$pool_k" ] || { echo "could not find 'tokens per rank' in $kv.log"; exit 3; }
  [ $((pool_k * 1024)) -le "$CAP_TOKENS" ] || { echo "pool ${pool_k}K exceeds cap $CAP_TOKENS"; exit 3; }
  echo "kv_cache=$kv OK: pool ${pool_k}K tokens <= cap"
done
