#!/usr/bin/env python3
"""Print SparseSpec's ``--max_mem_per_rank`` for a KV pool that can't trip its draft-KV assert.

SparseSpec asserts that the draft KV loaded in one iteration stays below
MAX_TOTAL_DRAFT_KV_LEN = 131,072 tokens (pillar.py:582 @ 5c9616c). On an H200 the full
KV pool (~1.1M tokens for Qwen3-1.7B) lets a large s exceed that. So every config (dense,
fixed-s and adaptive alike) runs with the same capped pool, sized by
:func:`sparsespec_rl.controller.budget.kv_pool_cap_tokens` for the largest budget S_MAX.

S_MAX is 0.10, not 0.20 (docs/decisions/2026-11-27-drop-s020.md): s=0.20 was never the best
budget, and capping for it halved the pool, which made every large-batch run KV-bound.

    python scripts/kv_cap.py                 # GB value for --max_mem_per_rank
    python scripts/kv_cap.py --field json    # everything
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sparsespec_rl.controller.budget import (MAX_TOTAL_DRAFT_KV_LEN, kv_pool_cap_tokens,  # noqa: E402
                                            max_mem_per_rank_gb, run_py_pool_tokens)


def model_config(model: str) -> dict:
    p = Path(model)
    if p.is_dir():
        return json.loads((p / "config.json").read_text())
    from huggingface_hub import hf_hub_download  # works offline from the HF cache

    return json.loads(Path(hf_hub_download(model, "config.json")).read_text())


def run_py_model_bytes(model: str, dtype_bytes: int = 2) -> float:
    """SparseSpec run.py:198 uses a size table keyed on the name suffix, not the real weights."""
    table = {"1.7b": 1.7e9, "4b": 4e9, "7b": 7e9, "8b": 8e9, "14b": 14e9, "32b": 32e9}
    suffix = model.rstrip("/").split("-")[-1].lower()
    if suffix not in table:
        raise SystemExit(f"run.py has no size entry for {model!r}")
    return table[suffix] * dtype_bytes


S_MAX, MAX_BATCH_SIZE, K, NUM_MIN_BUDGET = 0.10, 256, 6, 128  # every Engaging run shares this cap
BUDGETS = (0.03, 0.05, 0.10)  # sparse budgets of the experiment (+ dense); all <= S_MAX

# KVPool also pins a CPU mirror of ceil(1.5 * GPU pool) tokens for offloading
# (serve/model/model.py KVPool._MAX_CPU_CAPACITY @ 5c9616c), for dense and sparse alike.
# Pinned pages can't be reclaimed: a job whose --mem is below this hangs and then gets
# OOM-killed (jobs 30626228, 30628301, 30612231 at --mem=96G locked up their nodes).
# PyTorch's caching host allocator rounds each pinned allocation up to a power of two, so a
# 154 GiB mirror takes 256 GiB (job 30703499 OOM at --mem=200G, 963K-token pool). The pool is
# therefore also capped so the rounded mirror stays within HOST_PINNED_MAX_GIB.
HOST_PIN_FACTOR = 1.5
HOST_PINNED_MAX_GIB = 128  # the rounded mirror; + overhead fits a job's ~1/8 share of an H200 node's ~2 TB
HOST_OVERHEAD_GIB = 24  # torch/CUDA context, weights during load, tokenizer, dataset


def pow2_ceil(n: int) -> int:
    return 1 << (int(n) - 1).bit_length() if n > 1 else 1


def host_pin_cap_tokens(kv_bytes: int, max_gib: int = HOST_PINNED_MAX_GIB) -> int:
    """Largest pool whose pinned mirror, rounded up to a power of two, fits in max_gib (1 GiB slack:
    one byte over the power of two doubles the allocation)."""
    return int((max_gib - 1) * 2**30 // kv_bytes / HOST_PIN_FACTOR)


# The "big pool" optimization (sparsespec_rl.optim mirror_gib): the host mirror is capped at 127 GiB (one
# 128 GiB pinned block, as in stock runs) instead of 1.5x the pool, so GPU memory bounds the pool. 108 GB of
# the H200's 140.4 GiB leaves ~20 GiB for CUDA graphs, draft probabilities and workspaces (smoke checks it).
BIG_POOL_MAX_MEM_GB = 108
BIG_POOL_MIRROR_GIB = 127


def compute(model: str, s_max: float = S_MAX, max_batch_size: int = MAX_BATCH_SIZE, k: int = K,
            num_min_budget: int = NUM_MIN_BUDGET, host_pinned_max_gib: int = HOST_PINNED_MAX_GIB,
            max_draft_kv: int = MAX_TOTAL_DRAFT_KV_LEN, mirror_gib: float | None = None,
            gpu_max_mem_gb: int | None = None) -> dict:
    """max_draft_kv: SparseSpec's draft-KV buffer, raised in memory by ssrl_run.py (SSRL_MAX_DRAFT_KV).
    mirror_gib: the host mirror is capped at this size (sparsespec_rl.optim mirror_gib), so it no longer
    bounds the pool; gpu_max_mem_gb then does (--max_mem_per_rank)."""
    cfg = model_config(model)
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    kv_bytes = head_dim * cfg["num_key_value_heads"] * cfg["num_hidden_layers"] * 2 * 2  # bf16, K and V
    draft_cap = kv_pool_cap_tokens(s_max, max_batch_size, k, num_min_budget, limit=max_draft_kv)
    pin_cap = host_pin_cap_tokens(kv_bytes, host_pinned_max_gib) if not mirror_gib else 10**12
    model_bytes = run_py_model_bytes(model)
    gpu_cap = run_py_pool_tokens(gpu_max_mem_gb, kv_bytes, model_bytes) if gpu_max_mem_gb else None
    cap = min(draft_cap, pin_cap, *([gpu_cap] if gpu_cap else []))
    gb = max_mem_per_rank_gb(cap, kv_bytes, model_bytes)
    pool = run_py_pool_tokens(gb, kv_bytes, model_bytes)
    assert pool <= cap
    pinned = math.ceil(pool * HOST_PIN_FACTOR) * kv_bytes
    if mirror_gib:
        pinned = min(pinned, int(mirror_gib * 2**30) // kv_bytes * kv_bytes)
    alloc = pow2_ceil(pinned)
    assert alloc <= host_pinned_max_gib * 2**30
    return {"cap_tokens": cap, "draft_kv_cap_tokens": draft_cap, "host_pin_cap_tokens": pin_cap,
            "binding": ("gpu" if gpu_cap and gpu_cap <= min(draft_cap, pin_cap)
                        else "draft-kv" if draft_cap <= pin_cap else "host-pin"),
            "mirror_gib": mirror_gib, "mirror_tokens": pinned // kv_bytes, "gpu_cap_tokens": gpu_cap,
            "max_mem_per_rank_gb": gb, "pool_tokens": pool, "kv_bytes_per_token": kv_bytes,
            "kv_pool_gb": round(pool * kv_bytes / 2**30, 2), "host_pinned_gib": round(pinned / 2**30, 1),
            "host_pinned_alloc_gib": alloc // 2**30, "host_mem_need_gib": math.ceil(alloc / 2**30 + HOST_OVERHEAD_GIB),
            "model": model, "s_max": s_max, "max_batch_size": max_batch_size, "k": k, "num_min_budget": num_min_budget,
            "max_draft_kv": max_draft_kv}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--s-max", type=float, default=S_MAX, help="largest sparse budget any config may use")
    ap.add_argument("--max-batch-size", type=int, default=MAX_BATCH_SIZE, help="largest --max_batch_size any run uses")
    ap.add_argument("--k", type=int, default=K, help="--spec_stride")
    ap.add_argument("--num-min-budget", type=int, default=NUM_MIN_BUDGET)
    ap.add_argument("--field", choices=["gb", "tokens", "json"], default="gb")
    args = ap.parse_args()
    out = compute(args.model, args.s_max, args.max_batch_size, args.k, args.num_min_budget)
    print({"gb": str(out["max_mem_per_rank_gb"]), "tokens": str(out["cap_tokens"]), "json": json.dumps(out)}[args.field])


if __name__ == "__main__":
    main()
