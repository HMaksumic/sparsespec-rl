"""How many KV tokens a sparse draft actually reads, mirroring SparseSpec.

SparseSpec's PillarAttn (``serve/request/kv_cache_ptr/pillar.py``,
``PillarCachePtr.get_select_metadata``) re-selects each request's draft KV at every
verification:

    token_budget = max(num_min_budget, ceil(len_kv_cache * budget_ratio))
    token_budget = min(token_budget, len_indices)        # never more than the context

So the budget is **not** ``s * L``. Below ``L = num_min_budget / s`` the floor binds:
with the default floor of 128, ``s=0.03`` and ``s=0.05`` keep exactly the same tokens
for any context under ~2.5K, and every budget keeps the same 128 tokens under ~640.
The floor is applied per request, so a batch's draft KV is a sum of per-request terms,
not ``max(B * floor, s * M)``.

(SparseSpec also grows the loaded window by one token per draft step. That is at most
k extra tokens, and is ignored here.)
"""

from __future__ import annotations

import math
from typing import Iterable

from ..types import WorkloadState

#: SparseSpec's ``--num_min_budget`` default (its ``scripts/eval_specgen.sh`` uses 192).
DEFAULT_NUM_MIN_BUDGET = 128


def retained_tokens(s: float, context: int, num_min_budget: int = DEFAULT_NUM_MIN_BUDGET) -> int:
    """KV tokens one request's draft attends to. Same expression as SparseSpec, so float
    rounding in ``ceil`` matches it exactly."""
    if context <= 0:
        return 0
    return min(context, max(num_min_budget, math.ceil(context * s)))


def total_retained_tokens(s: float, contexts: Iterable[int], num_min_budget: int = DEFAULT_NUM_MIN_BUDGET) -> int:
    return sum(retained_tokens(s, c, num_min_budget) for c in contexts)


def draft_kv_tokens(s: float, state: WorkloadState, num_min_budget: int = DEFAULT_NUM_MIN_BUDGET) -> int:
    """KV tokens one draft step reads across the batch.

    Exact when the engine reports per-request contexts (``state.contexts``). Otherwise
    every request is assumed to sit at the mean context, which is exact for
    equal-length requests and can be off when lengths are spread across the floor.
    """
    if state.contexts is not None:
        return total_retained_tokens(s, state.contexts, num_min_budget)
    if state.batch_size <= 0:
        return 0
    return state.batch_size * retained_tokens(s, round(state.mean_context), num_min_budget)
