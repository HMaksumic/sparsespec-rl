"""Simulator-only reference policy: per-round argmin of the *true* expected latency.

Unlike the profiling-table oracle (E), this one isn't limited by bin resolution or
profiling noise, so in simulation it is a much tighter reference for how close the
adaptive controller gets to optimal. It uses the mean context, as the controller does,
and ignores switch costs, so it is near-optimal rather than strictly optimal. It cannot
exist on real hardware.
"""

from __future__ import annotations

from typing import Sequence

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
        tau = expected_tau(m.acceptance(s, state.mean_context), m.k)
        return (m.k * m.draft_step_time(B, M, s) + m.verify_time(B, M)) / tau

    def decide(self, state: WorkloadState) -> Decision:
        if state.batch_size <= 0:
            return Decision(self.options[0], "oracle")
        preds = {o: self.latency(o, state) for o in self.options}
        best = min(self.options, key=lambda o: preds[o])
        return Decision(best, "oracle", {budget_label(o): v for o, v in preds.items()})

    def observe(self, result: RoundResult) -> None:
        pass
