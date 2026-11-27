#!/usr/bin/env python3
"""Print SparseSpec's ``--max_mem_per_rank`` for a KV pool that can't trip its draft-KV assert.

SparseSpec asserts that the draft KV loaded in one iteration stays below
MAX_TOTAL_DRAFT_KV_LEN = 131,072 tokens (pillar.py:582 @ 5c9616c). On an H200 the full
KV pool (~1M tokens for Qwen3-1.7B) lets s=0.2 exceed that. So every config (dense,
fixed-s and adaptive alike) runs with the same capped pool, sized by
:func:`sparsespec_rl.controller.budget.kv_pool_cap_tokens`.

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

from sparsespec_rl.controller.budget import kv_pool_cap_tokens, max_mem_per_rank_gb, run_py_pool_tokens  # noqa: E402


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


S_MAX, MAX_BATCH_SIZE, K, NUM_MIN_BUDGET = 0.20, 256, 6, 128  # every Engaging run shares this cap

# KVPool also pins a CPU mirror of ceil(1.5 * GPU pool) tokens for offloading
# (serve/model/model.py KVPool._MAX_CPU_CAPACITY @ 5c9616c), for dense and sparse alike.
# Pinned pages can't be reclaimed: a job whose --mem is below this hangs and then gets
# OOM-killed (jobs 30626228, 30628301, 30612231 at --mem=96G locked up their nodes).
HOST_PIN_FACTOR = 1.5
HOST_OVERHEAD_GIB = 24  # torch/CUDA context, weights during load, tokenizer, dataset


def compute(model: str, s_max: float = S_MAX, max_batch_size: int = MAX_BATCH_SIZE, k: int = K,
            num_min_budget: int = NUM_MIN_BUDGET) -> dict:
    cfg = model_config(model)
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    kv_bytes = head_dim * cfg["num_key_value_heads"] * cfg["num_hidden_layers"] * 2 * 2  # bf16, K and V
    cap = kv_pool_cap_tokens(s_max, max_batch_size, k, num_min_budget)
    model_bytes = run_py_model_bytes(model)
    gb = max_mem_per_rank_gb(cap, kv_bytes, model_bytes)
    pool = run_py_pool_tokens(gb, kv_bytes, model_bytes)
    assert pool <= cap
    pinned_gib = math.ceil(pool * HOST_PIN_FACTOR) * kv_bytes / 2**30
    return {"cap_tokens": cap, "max_mem_per_rank_gb": gb, "pool_tokens": pool, "kv_bytes_per_token": kv_bytes,
            "kv_pool_gb": round(pool * kv_bytes / 2**30, 2), "host_pinned_gib": round(pinned_gib, 1),
            "host_mem_need_gib": math.ceil(pinned_gib + HOST_OVERHEAD_GIB), "model": model, "s_max": s_max,
            "max_batch_size": max_batch_size, "k": k, "num_min_budget": num_min_budget}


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
