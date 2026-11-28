#!/bin/bash
# Diagnose SparseSpec start-up crashes on a GPU node: import bisection with faulthandler,
# then one dense run.py with PYTHONFAULTHANDLER=1 (prints the Python stack on SIGABRT/SIGSEGV).
#   sbatch scripts/engaging/debug.sbatch
#SBATCH --job-name=ssrl-debug
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3401-c1,node4100-c1
#SBATCH --cpus-per-task=8
# --mem >= kv_cap host_mem_need_gib (152 GiB): SparseSpec pins a host mirror of 1.5x the KV pool
# (125.8 GiB for 785K tokens), which PyTorch rounds up to a power of two (128 GiB). Less hangs
# the node, then OOM-kills (jobs 30626228, 30628301, 30612231, 30703499). ~257 GB RAM per H200.
#SBATCH --mem=200G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
SSRL_SELF=scripts/engaging/debug.sbatch
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR}/scripts/engaging/lib.sh"
ssrl_job_start
export PYTHONFAULTHANDLER=1
cd "$SSRL_SPARSESPEC_DIR"
echo "==== imports (each in a fresh interpreter)"
for m in "torch; torch.cuda.init()" vllm vllm._C serve.distribute.tp serve.model.model flashinfer \
         serve.request.kv_cache_ptr.pillar serve.scheduler.scheduler serve.scheduler.spec_scheduler serve.run; do
  printf -- "--- import %s\n" "$m"
  python -X faulthandler -c "import $m" 2>&1 | grep -v "FutureWarning\|import pynvml" | tail -n 25 || true
done
echo "==== dense run.py with faulthandler"
MAX_MEM_GB=$(python "${SLURM_SUBMIT_DIR}/scripts/kv_cap.py" --field gb)
cd serve
torchrun --standalone --nproc_per_node=1 run.py \
  --model_name "${SSRL_MODEL}" --tp_ranks 1 --dtype bfloat16 \
  --num_requests 4 --max_batch_size 4 --clip_length 512 --chunk_size 512 \
  --mem_fraction 0.9 --max_mem_per_rank "$MAX_MEM_GB" --temperature 0.6 \
  --admit_policy offloading --dataset_name aime --kv_cache full 2>&1 \
  | grep -v "FutureWarning\|import pynvml" | tail -n 80
