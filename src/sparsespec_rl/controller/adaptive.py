"""The adaptive KV-budget controller (config D) and its ablations.

For each option the controller predicts latency per committed token:

    L̂(s | B, M)   = [k·T_draft(B, D_s) + T_verify(B, M) + T_control(s)] / τ̂(s | M/B)

where ``D_s = Σ_i min(L_i, max(num_min_budget, ceil(s·L_i)))`` is the draft KV SparseSpec
actually reads (see :mod:`.budget`), not ``s·M``.
    L̂(dense | B, M) = T_ar(B, M) + T_control(dense) / dense_steps_per_round

``T_control(o)`` is the expected decision cost plus, if ``o`` differs from the current
budget, the expected switch cost, both amortised over the rounds the decision covers.
The controller picks the lowest L̂, with hysteresis against thrashing. Every
``explore_every`` decisions it probes an option it hasn't tried recently in this
context bin, but only if that option is predicted within ``explore_max_regret`` of the
best, which bounds the cost of exploring.

Ablations, matching the evaluation plan:
  * full controller                      ``AdaptiveConfig()``
  * adaptive s without dense fallback    ``AdaptiveConfig(allow_dense=False)``
  * fixed s with dense fallback          ``AdaptiveConfig(budgets=(s,), allow_dense=True)``
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from ..types import DENSE, Budget, Decision, RoundResult, WorkloadState, budget_label, is_dense
from .budget import DEFAULT_NUM_MIN_BUDGET, draft_kv_tokens
from .latency import LatencyModel
from .tau import TauEstimator

_KEEP_CURRENT = object()


@dataclass(frozen=True)
class AdaptiveConfig:
    budgets: tuple[float, ...] = (0.03, 0.05, 0.10)  # s=0.20 dropped: docs/decisions/2026-11-27-drop-s020.md
    allow_dense: bool = True
    k: int = 6
    #: SparseSpec's per-request budget floor (--num_min_budget).
    num_min_budget: int = DEFAULT_NUM_MIN_BUDGET
    #: Rounds each decision covers (1 = decide at every verification boundary).
    decision_interval: int = 1
    #: AR steps per "round" in dense mode. k+1 matches a speculative round's maximum yield.
    dense_steps_per_round: int = 7
    #: Prior expected cost per decision and per budget switch (s). Refined online.
    decide_overhead_s: float = 5e-5
    switch_overhead_s: float = 0.0
    #: Keep the current option unless the best is predicted at least this much better.
    hysteresis: float = 0.02
    #: Probe a stale option every this many decisions (0 disables exploration).
    explore_every: int = 32
    explore_max_regret: float = 0.25
    #: An option is stale if it hasn't been run in the current context bin for this many rounds.
    stale_after: int = 256
    tau_prior_weight: float = 5.0
    tau_halflife_rounds: float = 500.0
    overhead_halflife: float = 50.0

    def __post_init__(self):
        if not self.budgets and not self.allow_dense:
            raise ValueError("controller needs at least one option")
        if len(set(self.budgets)) != len(self.budgets):
            raise ValueError("duplicate budgets")


class AdaptiveController:
    def __init__(
        self,
        latency: LatencyModel,
        config: AdaptiveConfig = AdaptiveConfig(),
        tau_prior: Callable[[float, float], float] | None = None,
        name: str | None = None,
    ):
        self.config = config
        self.latency = latency
        self.tau = TauEstimator(
            config.budgets,
            config.k,
            prior=tau_prior,
            prior_weight=config.tau_prior_weight,
            halflife=config.tau_halflife_rounds,
        )
        self.options: tuple[Budget, ...] = tuple(sorted(config.budgets)) + ((DENSE,) if config.allow_dense else ())
        self.name = name or self._default_name()
        self._current: Budget | None = None
        self._now = 0  # rounds observed so far (the controller's only clock)
        self._n_decisions = 0
        self._dense_last_seen = -math.inf
        self._decide_est = config.decide_overhead_s
        self._switch_est = config.switch_overhead_s
        self._overhead_alpha = 1.0 - 0.5 ** (1.0 / config.overhead_halflife)

    def _default_name(self) -> str:
        c = self.config
        if len(c.budgets) == 1:
            return f"fixed[s={c.budgets[0]:g}]+fallback" if c.allow_dense else f"fixed[s={c.budgets[0]:g}]"
        return "adaptive" if c.allow_dense else "adaptive-no-fallback"

    # -- prediction -----------------------------------------------------------------
    def predict(self, option: Budget, state: WorkloadState) -> float:
        """Predicted seconds per committed token per request for ``option`` at ``state``."""
        c = self.config
        B, M = state.batch_size, state.kv_tokens
        switch = self._switch_est if (self._current is not None and option != self._current) else 0.0
        control_per_round = (self._decide_est + switch) / c.decision_interval
        if is_dense(option):
            n = c.dense_steps_per_round
            return (n * self.latency.dense_step_time(B, M) + control_per_round) / n
        s = float(option)
        draft_kv = draft_kv_tokens(s, state, c.num_min_budget)
        round_time = c.k * self.latency.draft_step_time(B, draft_kv, s) + self.latency.verify_time(B, M) + control_per_round
        return round_time / self.tau.estimate(s, state.mean_context, self._now)

    def _staleness(self, option: Budget, state: WorkloadState) -> float:
        last = self._dense_last_seen if is_dense(option) else self.tau.last_seen(float(option), state.mean_context)
        return self._now - last

    # -- Controller protocol --------------------------------------------------------
    def decide(self, state: WorkloadState, *, current_budget=_KEEP_CURRENT) -> Decision:
        # Native requests can have different budgets in flight. At their boundary,
        # hysteresis and switch costs must use that request's previous choice.
        # Ordinary round-based callers retain the existing sequential behavior.
        if current_budget is not _KEEP_CURRENT:
            self._current = current_budget
        c = self.config
        if state.batch_size <= 0:
            choice = self._current if self._current is not None else self.options[0]
            return Decision(choice, "hold")

        preds = {o: self.predict(o, state) for o in self.options}
        best = min(self.options, key=lambda o: preds[o])  # ties -> first option, deterministic
        choice, reason = best, "exploit"
        if (
            self._current is not None
            and self._current in preds
            and self._current != best
            and preds[self._current] <= preds[best] * (1.0 + c.hysteresis)
        ):
            choice, reason = self._current, "hold"

        self._n_decisions += 1
        if c.explore_every and self._n_decisions % c.explore_every == 0:
            cands = [
                o
                for o in self.options
                if o != choice
                and preds[o] <= preds[best] * (1.0 + c.explore_max_regret)
                and self._staleness(o, state) >= c.stale_after
            ]
            if cands:
                choice = max(cands, key=lambda o: self._staleness(o, state))
                reason = "explore"

        self._current = choice
        return Decision(choice, reason, {budget_label(o): preds[o] for o in self.options})

    def observe(self, result: RoundResult, *, update_latency: bool = True,
                update_yield: bool = True) -> None:
        """Learn from completed feedback; native adapters may mask unavailable evidence.

        Mixed GPU forwards have no exclusive per-request phase times. Cold or
        shortened draft windows also do not measure a full sparse round's yield.
        Both still advance the observation clock and report measured host costs.
        """
        c = self.config
        a = self._overhead_alpha
        if result.t_decide_s > 0:
            self._decide_est += a * (result.t_decide_s - self._decide_est)
        if result.t_switch_s > 0:
            self._switch_est += a * (result.t_switch_s - self._switch_est)
        if result.batch_size > 0:
            if update_latency:
                self.latency.observe(result, c.k)
            if is_dense(result.budget):
                self._dense_last_seen = self._now
            elif update_yield and self.tau.tracks(float(result.budget)):
                self.tau.update(float(result.budget), result.kv_tokens / result.batch_size, result.tokens_per_request, self._now)
        self._now += 1
