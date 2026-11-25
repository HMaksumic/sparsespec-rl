"""Core value types shared by the controller, the engine adapters and the simulator.

Conventions
-----------
* ``B`` (``batch_size``) is the number of *active* requests at the start of a round.
* ``M`` (``kv_tokens``) is the aggregate live KV volume in tokens across those requests.
* A *round* is one speculative round (k sparse draft steps + one dense verification)
  or, in dense mode, a block of ``dense_steps`` plain AR steps.
* Latency is always "seconds per committed token per request", i.e. round wall time
  divided by the mean number of tokens each request committed in that round. At a
  fixed state this ranks options exactly like batch throughput does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, Mapping, Union

DENSE: Final[str] = "dense"

#: A sparse KV budget fraction ``s`` in (0, 1], or :data:`DENSE` for plain AR decoding.
Budget = Union[float, str]


def is_dense(budget: Budget) -> bool:
    return budget == DENSE


def validate_budget(budget: Budget) -> Budget:
    if is_dense(budget):
        return DENSE
    if isinstance(budget, bool) or not isinstance(budget, (int, float)):
        raise TypeError(f"budget must be a float in (0, 1] or {DENSE!r}, got {budget!r}")
    if not 0.0 < float(budget) <= 1.0:
        raise ValueError(f"sparse budget must be in (0, 1], got {budget}")
    return float(budget)


def budget_label(budget: Budget) -> str:
    return DENSE if is_dense(budget) else f"s={float(budget):g}"


def parse_budget(text: str) -> Budget:
    """Inverse of the CSV encoding: ``"dense"`` or a float literal (``"s=0.05"`` also accepted)."""
    text = text.strip()
    if text == DENSE:
        return DENSE
    if text.startswith("s="):
        text = text[2:]
    return validate_budget(float(text))


@dataclass(frozen=True)
class WorkloadState:
    """Everything the controller may see when deciding round ``round_index``.

    It deliberately contains nothing about the round being decided: no drafts, no
    verification outcome, no future lengths. That is what keeps budget selection
    from biasing exact speculative sampling.
    """

    round_index: int
    batch_size: int
    kv_tokens: int
    #: Per-request context lengths (sum == kv_tokens). Optional, but needed for exact
    #: sparse-budget accounting, because SparseSpec floors the budget per request.
    contexts: tuple[int, ...] | None = None

    @property
    def mean_context(self) -> float:
        return self.kv_tokens / self.batch_size if self.batch_size > 0 else 0.0


@dataclass(frozen=True)
class RoundResult:
    """Outcome of one executed round, reported only after the round has finished."""

    round_index: int
    budget: Budget
    batch_size: int  # B at round start
    kv_tokens: int  # M at round start
    committed_tokens: int  # output tokens committed across the whole batch this round
    t_draft_s: float = 0.0  # total time of the k sparse draft steps (0 for dense)
    t_verify_s: float = 0.0  # verification time (0 for dense)
    t_dense_s: float = 0.0  # total AR time (dense rounds only)
    dense_steps: int = 0  # AR steps executed in a dense round
    drafted_tokens: int = 0
    accepted_tokens: int = 0
    #: KV tokens one draft step read, summed over requests (Σ retained_i). Required for
    #: speculative rounds: with the per-request floor it is not s * kv_tokens.
    draft_kv_tokens: int = 0
    t_decide_s: float = 0.0  # controller decision time charged to this round
    t_switch_s: float = 0.0  # budget-switch overhead charged to this round

    @property
    def t_control_s(self) -> float:
        return self.t_decide_s + self.t_switch_s

    @property
    def t_compute_s(self) -> float:
        return self.t_draft_s + self.t_verify_s + self.t_dense_s

    @property
    def wall_s(self) -> float:
        """Everything this round cost, including controller and switching overhead."""
        return self.t_compute_s + self.t_control_s

    @property
    def tokens_per_request(self) -> float:
        """Mean committed tokens per request. For speculative rounds this is τ."""
        return self.committed_tokens / self.batch_size if self.batch_size > 0 else 0.0


@dataclass(frozen=True)
class Decision:
    budget: Budget
    #: Why this budget was chosen: fixed | exploit | hold | explore | oracle | oracle-nearest
    reason: str
    #: Predicted latency (s per committed token per request) for each option, if the
    #: controller has a model. Keys are budget labels.
    predicted: Mapping[str, float] = field(default_factory=dict)
