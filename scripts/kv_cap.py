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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--s-max", type=float, default=0.20, help="largest sparse budget any config may use")
    ap.add_argument("--max-batch-size", type=int, default=256, help="largest --max_batch_size any run uses")
    ap.add_argument("--k", type=int, default=6, help="--spec_stride")
    ap.add_argument("--num-min-budget", type=int, default=128)
    ap.add_argument("--field", choices=["gb", "tokens", "json"], default="gb")
    args = ap.parse_args()

    cfg = model_config(args.model)
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    kv_bytes = head_dim * cfg["num_key_value_heads"] * cfg["num_hidden_layers"] * 2 * 2  # bf16, K and V
    cap = kv_pool_cap_tokens(args.s_max, args.max_batch_size, args.k, args.num_min_budget)
    model_bytes = run_py_model_bytes(args.model)
    gb = max_mem_per_rank_gb(cap, kv_bytes, model_bytes)
    pool = run_py_pool_tokens(gb, kv_bytes, model_bytes)
    assert pool <= cap
    out = {"cap_tokens": cap, "max_mem_per_rank_gb": gb, "pool_tokens": pool, "kv_bytes_per_token": kv_bytes,
           "kv_pool_gb": round(pool * kv_bytes / 2**30, 2), **vars(args)}
    print({"gb": str(gb), "tokens": str(cap), "json": json.dumps(out)}[args.field])


if __name__ == "__main__":
    main()
