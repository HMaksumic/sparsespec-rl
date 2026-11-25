"""Outcome models for the simulator: per-token acceptance and phase timings.

:class:`SyntheticModel` is hand-set and loosely shaped like Qwen3-1.7B on an H100: a
bf16 weight read of about 1 ms per step, and about 112 KB of KV per token at
roughly 3 TB/s effective bandwidth. It exists so the controller, simulator and analysis
pipeline can be built and tested before real profiling data arrives.
**Never report numbers from it.** Swap in a model calibrated from profiling CSVs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from ..controller.budget import DEFAULT_NUM_MIN_BUDGET, retained_tokens
from ..types import Budget


class OutcomeModel(Protocol):
    k: int
    num_min_budget: int

    def acceptance(self, s: float, context: float) -> float: ...

    def draft_step_time(self, batch_size: int, draft_kv_tokens: int) -> float: ...

    def verify_time(self, batch_size: int, kv_tokens: int) -> float: ...

    def dense_step_time(self, batch_size: int, kv_tokens: int) -> float: ...

    def switch_time(self, old: Budget | None, new: Budget) -> float: ...


@dataclass(frozen=True)
class SyntheticModel:
    k: int = 6
    num_min_budget: int = DEFAULT_NUM_MIN_BUDGET
    weights_s: float = 1.2e-3
    per_request_s: float = 2.0e-5
    per_kv_token_s: float = 4.0e-8
    draft_overhead_s: float = 1.0e-4  # sparse page selection per draft step
    verify_overhead_s: float = 3.0e-4
    verify_per_request_s: float = 5.0e-5  # k+1 query tokens per request
    # Acceptance rises with the number of KV tokens the draft retains, which is
    # min(L, max(num_min_budget, ceil(s * L))) as in SparseSpec, not s * L.
    alpha_max: float = 0.92
    alpha_min: float = 0.40
    retained_scale: float = 150.0
    alpha_scale: float = 1.0  # < 1 mimics a later checkpoint that drafts worse
    switch_s: float = 2.0e-4

    def acceptance(self, s: float, context: float) -> float:
        kept = retained_tokens(s, int(context), self.num_min_budget)
        a = self.alpha_max - (self.alpha_max - self.alpha_min) * math.exp(-kept / self.retained_scale)
        return min(1.0, max(0.0, a * self.alpha_scale))

    def draft_step_time(self, batch_size: int, draft_kv_tokens: int) -> float:
        return self.weights_s + self.draft_overhead_s + self.per_request_s * batch_size + self.per_kv_token_s * draft_kv_tokens

    def verify_time(self, batch_size: int, kv_tokens: int) -> float:
        return (
            self.weights_s
            + self.verify_overhead_s
            + self.verify_per_request_s * batch_size
            + self.per_kv_token_s * kv_tokens
        )

    def dense_step_time(self, batch_size: int, kv_tokens: int) -> float:
        return self.weights_s + self.per_request_s * batch_size + self.per_kv_token_s * kv_tokens

    def switch_time(self, old: Budget | None, new: Budget) -> float:
        return 0.0 if old is None or old == new else self.switch_s
