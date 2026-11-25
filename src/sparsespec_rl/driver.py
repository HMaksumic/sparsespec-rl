"""The rollout loop shared by the simulator and real engines."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

from .controller.base import CausalityGuard, Controller
from .engine import EngineAdapter
from .types import Budget, RoundResult, budget_label, is_dense


@dataclass(frozen=True)
class DecisionRecord:
    round_index: int
    batch_size: int
    kv_tokens: int
    budget: Budget
    reason: str
    predicted: Mapping[str, float]


@dataclass
class RolloutLog:
    controller: str
    decisions: list[DecisionRecord] = field(default_factory=list)
    rounds: list[RoundResult] = field(default_factory=list)

    @property
    def wall_s(self) -> float:
        return sum(r.wall_s for r in self.rounds)

    @property
    def committed_tokens(self) -> int:
        return sum(r.committed_tokens for r in self.rounds)

    @property
    def throughput_tok_s(self) -> float:
        w = self.wall_s
        return self.committed_tokens / w if w > 0 else 0.0

    def summary(self) -> dict[str, Any]:
        n = len(self.rounds)
        dense_rounds = sum(1 for r in self.rounds if is_dense(r.budget))
        switches = sum(1 for a, b in zip(self.rounds, self.rounds[1:]) if a.budget != b.budget)
        spec = [r for r in self.rounds if not is_dense(r.budget)]
        drafted = sum(r.drafted_tokens for r in spec)
        return {
            "controller": self.controller,
            "rounds": n,
            "wall_s": self.wall_s,
            "committed_tokens": self.committed_tokens,
            "throughput_tok_s": self.throughput_tok_s,
            "dense_round_fraction": dense_rounds / n if n else 0.0,
            "budget_switches": switches,
            "control_s": sum(r.t_control_s for r in self.rounds),
            "decide_s": sum(r.t_decide_s for r in self.rounds),
            "switch_s": sum(r.t_switch_s for r in self.rounds),
            "acceptance_rate": (sum(r.accepted_tokens for r in spec) / drafted) if drafted else None,
            "mean_tau": (sum(r.tokens_per_request for r in spec) / len(spec)) if spec else None,
            "rounds_by_budget": dict(Counter(budget_label(r.budget) for r in self.rounds)),
            "decisions_by_reason": dict(Counter(d.reason for d in self.decisions)),
        }


def run_rollout(
    engine: EngineAdapter,
    controller: Controller,
    *,
    decision_interval: int = 1,
    charge_decide_s: float | None = None,
    max_rounds: int = 10_000_000,
) -> RolloutLog:
    """Run one rollout batch to completion under ``controller``.

    Every ``decision_interval`` rounds the controller is asked for a budget, using only
    the pre-round state. Its wall time is measured and charged to the round. Pass
    ``charge_decide_s`` to charge a fixed amount instead, for deterministic tests only:
    reported results should use the measured time. Switch overhead reported by the
    engine is charged too. The :class:`CausalityGuard` raises if the protocol is broken.
    """
    if decision_interval < 1:
        raise ValueError("decision_interval must be >= 1")
    guard = CausalityGuard(controller)
    log = RolloutLog(controller=controller.name)
    current: Budget | None = None
    r = 0
    while not engine.done():
        if r >= max_rounds:
            raise RuntimeError(f"rollout exceeded max_rounds={max_rounds}")
        t_decide = t_switch = 0.0
        if r % decision_interval == 0:
            state = engine.state(r)
            t0 = time.perf_counter()
            decision = guard.decide(state, decision_interval)
            measured = time.perf_counter() - t0
            t_decide = measured if charge_decide_s is None else charge_decide_s
            log.decisions.append(
                DecisionRecord(r, state.batch_size, state.kv_tokens, decision.budget, decision.reason, decision.predicted)
            )
            if decision.budget != current:
                t_switch = engine.set_budget(decision.budget)
                current = decision.budget
        result = engine.run_round(r)
        result = replace(result, t_decide_s=result.t_decide_s + t_decide, t_switch_s=result.t_switch_s + t_switch)
        guard.observe(result)
        log.rounds.append(result)
        r += 1
    return log
