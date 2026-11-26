import math

import pytest

from sparsespec_rl.controller.budget import (
    MAX_TOTAL_DRAFT_KV_LEN,
    kv_pool_cap_tokens,
    max_mem_per_rank_gb,
    retained_tokens,
    run_py_pool_tokens,
)


@pytest.mark.parametrize("batch", [16, 128, 256])
def test_cap_keeps_worst_case_draft_kv_under_the_assert(batch):
    k, m, s = 6, 128, 0.2
    cap = kv_pool_cap_tokens(s, batch, k, m)
    # Worst case: every request drafting, each at its last draft step (j = k-1).
    # Try both equal lengths and one giant request + many tiny ones (floor-heavy).
    for ctxs in ([cap // batch] * batch, [cap - (batch - 1) * 10] + [10] * (batch - 1)):
        assert sum(ctxs) <= cap
        loaded = sum(retained_tokens(s, c, m) + (k - 1) for c in ctxs)
        assert loaded < MAX_TOTAL_DRAFT_KV_LEN


def test_cap_values_for_the_planned_config():
    cap = kv_pool_cap_tokens(0.2, 256, 6, 128)
    assert 480_000 < cap < 490_000  # ~55 GB of Qwen3-1.7B KV, well under an H200's 141 GB


def test_max_mem_reproduces_run_py_pool_size():
    kv_bytes = 128 * 8 * 28 * 2 * 2  # head_dim * kv_heads * layers * bf16 * (K, V): Qwen3-1.7B
    model_bytes = 1.7e9 * 2  # run.py: element_size() * dtype bytes
    cap = kv_pool_cap_tokens(0.2, 256, 6, 128)
    gb = max_mem_per_rank_gb(cap, kv_bytes, model_bytes)
    assert isinstance(gb, int)  # run.py: argparse type=int
    pool = run_py_pool_tokens(gb, kv_bytes, model_bytes)
    assert pool == int((gb * 2**30 - model_bytes) / kv_bytes)  # run.py's formula
    assert cap - 2**30 // kv_bytes <= pool <= cap  # rounding down costs < 1 GB of pool
