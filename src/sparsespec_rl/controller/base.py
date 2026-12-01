"""Controller interface, fixed-budget baselines and the causality guard."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..types import Budget, Decision, RoundResult, WorkloadState, budget_label, validate_budget


@runtime_checkable
class Controller(Protocol):
    """A budget policy.

    ``decide`` receives only the pre-round :class:`WorkloadState`; ``observe`` is called
    with each round's :class:`RoundResult` after that round has run. Any learning a
    controller does must flow through ``observe``, which is what makes every decision a
    function of the past only.
    """

    name: str

    def decide(self, state: WorkloadState) -> Decision: ...

    def observe(self, result: RoundResult) -> None: ...


class FixedController:
    """Always returns the same budget. ``FixedController(DENSE)`` is config (A);
    ``FixedController(0.05)`` is config (B); the validation-tuned ``s`` is config (C)."""

    def __init__(self, budget: Budget, name: str | None = None):
        self.budget = validate_budget(budget)
        self.name = name or f"fixed[{budget_label(self.budget)}]"

    def decide(self, state: WorkloadState) -> Decision:
        return Decision(self.budget, "fixed")

    def observe(self, result: RoundResult) -> None:
        pass


class RotatingController:
    """Cycles through ``budgets``, one per decision window, for profiling.

    Interleaving budgets inside one rollout measures every ``s`` at (nearly) the same
    (B, M) states, which is what the latency fit and the retrospective oracle (E) need.
    Not a deployable policy.
    """

    def __init__(self, budgets, period: int = 1, name: str | None = None):
        self.budgets = [validate_budget(b) for b in budgets]
        if not self.budgets or period < 1:
            raise ValueError("need at least one budget and period >= 1")
        self.period = period
        self.name = name or "rotate[" + ",".join(budget_label(b) for b in self.budgets) + "]"

    def decide(self, state: WorkloadState) -> Decision:
        return Decision(self.budgets[(state.round_index // self.period) % len(self.budgets)], "fixed")

    def observe(self, result: RoundResult) -> None:
        pass


class ShadowController:
    """Decides with ``inner`` but always runs ``budget``, so an overhead ladder can measure the
    cost of deciding apart from the effect of switching. ``inner`` observes outcomes it did not
    choose, so nothing here says how well it would perform."""

    def __init__(self, inner: Controller, budget: Budget, name: str | None = None):
        self.inner = inner
        self.budget = validate_budget(budget)
        self.name = name or f"shadow[{inner.name}]@{budget_label(self.budget)}"

    def decide(self, state: WorkloadState) -> Decision:
        d = self.inner.decide(state)
        return Decision(self.budget, "shadow", d.predicted)

    def observe(self, result: RoundResult) -> None:
        self.inner.observe(result)

    def stats(self) -> dict | None:
        stats = getattr(self.inner, "stats", None)
        return stats() if callable(stats) else None


class CausalityError(RuntimeError):
    """Raised when the decide/observe protocol would let a decision see its own round."""


class CausalityGuard:
    """Wraps a controller and enforces the exactness-relevant protocol:

    1. A round can only be observed after a decision covering it was made.
    2. Each round is observed at most once.
    3. Decisions move forward: a round can't be decided twice, and no decision can be
       made for a round whose outcome has already been observed.
    4. The engine must report the budget it actually used, and it must match the decision.

    Observing a round *late* (e.g. an asynchronous engine deciding round r before round
    r-1's result is in) is allowed: it only means the decision used less information.
    """

    def __init__(self, controller: Controller):
        self.controller = controller
        self._pending: dict[int, Budget] = {}
        self._next_round = 0

    @property
    def name(self) -> str:
        return self.controller.name

    def decide(self, state: WorkloadState, n_rounds: int = 1) -> Decision:
        if n_rounds < 1:
            raise ValueError("a decision must cover at least one round")
        if state.round_index < self._next_round:
            raise CausalityError(
                f"round {state.round_index} was already decided (next undecided round is "
                f"{self._next_round})"
            )
        decision = self.controller.decide(state)
        budget = validate_budget(decision.budget)
        for r in range(state.round_index, state.round_index + n_rounds):
            self._pending[r] = budget
        self._next_round = state.round_index + n_rounds
        return decision

    def observe(self, result: RoundResult) -> None:
        if result.round_index not in self._pending:
            raise CausalityError(
                f"round {result.round_index} observed but never decided, or observed twice"
            )
        expected = self._pending.pop(result.round_index)
        if validate_budget(result.budget) != expected:
            raise CausalityError(
                f"round {result.round_index} ran with {budget_label(result.budget)} but the "
                f"controller chose {budget_label(expected)}"
            )
        self.controller.observe(result)
