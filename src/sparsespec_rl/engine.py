"""The interface a rollout backend implements so the shared driver can control it.

Both the simulator (:class:`sparsespec_rl.sim.SimulatedEngine`) and the real
SparseSpec integration implement this interface. The real one is still to be written,
once we know the engine's code. Because both go through :func:`sparsespec_rl.driver.run_rollout`,
the controller code that is tested offline is exactly the code that runs on the GPU.

Contract for real engines:
  * ``state`` must reflect only rounds that have already completed. Fill
    ``contexts`` (per-request context lengths) so the controller can apply SparseSpec's
    per-request budget floor exactly.
  * Speculative ``RoundResult``s must carry ``draft_kv_tokens``: the KV tokens one draft
    step read, summed over requests. For SparseSpec that is the sum of
    ``len_loading_indices`` over drafting requests. Calibration refuses rounds without it.
  * ``set_budget`` applies the budget for subsequent rounds and returns the *measured*
    switch overhead in seconds. Include anything it costs: re-selecting sparse pages,
    re-capturing CUDA graphs, and so on.
  * ``run_round`` must report the budget it actually used and measured phase timings
    (synchronise the device before reading timers).
  * Weight sync between GRPO steps happens outside ``run_rollout``, so one rollout is
    one frozen policy snapshot.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .types import Budget, RoundResult, WorkloadState


@runtime_checkable
class EngineAdapter(Protocol):
    def done(self) -> bool: ...

    def state(self, round_index: int) -> WorkloadState: ...

    def set_budget(self, budget: Budget) -> float: ...

    def run_round(self, round_index: int) -> RoundResult: ...
