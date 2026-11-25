"""Simulator-only reference policy: per-round argmin of the *true* expected latency.

Unlike the profiling-table oracle (E), this one isn't limited by bin resolution or
profiling noise, so in simulation it is a much tighter reference for how close the
adaptive controller gets to optimal. With per-request contexts it uses each request's own
acceptance and the exact floored draft KV. It ignores switch costs, so it is near-optimal rather than strictly optimal. It cannot
exist on real hardware.
"""

from __future__ import annotations

from typing import Sequence

from ..controller.budget import draft_kv_tokens
from ..controller.tau import expected_tau
from ..types import DENSE, Budget, Decision, RoundResult, WorkloadState, budget_label
from .model import OutcomeModel


class ModelOracle:
    def __init__(self, model: OutcomeModel, budgets: Sequence[float], allow_dense: bool = True, name: str = "model-oracle"):
        self.model = model
        self.options: tuple[Budget, ...] = tuple(sorted(budgets)) + ((DENSE,) if allow_dense else ())
        self.name = name

    def latency(self, option: Budget, state: WorkloadState) -> float:
        B, M, m = state.batch_size, state.kv_tokens, self.model
        if option == DENSE:
            return m.dense_step_time(B, M)
        s = float(option)
        ctxs = state.contexts if state.contexts is not None else (state.mean_context,)
        tau = sum(expected_tau(m.acceptance(s, c), m.k) for c in ctxs) / len(ctxs)
        draft_kv = draft_kv_tokens(s, state, m.num_min_budget)
        return (m.k * m.draft_step_time(B, draft_kv) + m.verify_time(B, M)) / tau

    def decide(self, state: WorkloadState) -> Decision:
        if state.batch_size <= 0:
            return Decision(self.options[0], "oracle")
        preds = {o: self.latency(o, state) for o in self.options}
        best = min(self.options, key=lambda o: preds[o])
        return Decision(best, "oracle", {budget_label(o): v for o, v in preds.items()})

    def observe(self, result: RoundResult) -> None:
        pass
