"""Online estimate of block efficiency τ̂(s | context).

τ is the mean number of output tokens a request commits per speculative round, in
[1, k+1]. Acceptance depends mostly on how many KV tokens the draft keeps
(``max(num_min_budget, ceil(s * L))`` for a request with context ``L``), so the estimate is binned by mean per-request
context ``M / B``.

The estimate is a two-level shrinkage:

    prior(s, L)                 offline profiling (or a constant)
      × r_s                     per-budget drift ratio, learned online across all bins
      → shrunk bin estimate     per (s, context bin) observations

so a checkpoint that drafts worse everywhere gets corrected quickly, even in bins we
have not visited yet. Observations decay exponentially in rounds, so the estimate
follows the policy as GRPO updates it. Optionally, τ̂ is made non-decreasing in s
(more retained KV should never make drafts worse) using pool-adjacent-violators.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

from ..binning import LogBins
from ..types import RoundResult, is_dense


def expected_tau(alpha: float, k: int) -> float:
    """τ under i.i.d. per-token acceptance ``alpha``: E[accepted] + 1 = Σ_{j=0..k} α^j."""
    if alpha >= 1.0:
        return float(k + 1)
    if alpha <= 0.0:
        return 1.0
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def alpha_from_tau(tau: float, k: int, tol: float = 1e-10) -> float:
    """Inverse of :func:`expected_tau` (bisection; monotone in alpha)."""
    if tau <= 1.0:
        return 0.0
    if tau >= k + 1:
        return 1.0
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if expected_tau(mid, k) < tau:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass
class _Stat:
    sum_wy: float = 0.0
    sum_w: float = 0.0
    last_t: float = -math.inf

    def decayed(self, now: float, halflife: float) -> tuple[float, float]:
        if self.sum_w == 0.0:
            return 0.0, 0.0
        f = 0.5 ** (max(0.0, now - self.last_t) / halflife)
        return self.sum_wy * f, self.sum_w * f

    def add(self, y: float, w: float, now: float, halflife: float) -> None:
        self.sum_wy, self.sum_w = self.decayed(now, halflife)
        self.sum_wy += w * y
        self.sum_w += w
        self.last_t = now


class TauPrior:
    """Offline τ table per (budget, context bin), with nearest-bin and constant fallback."""

    def __init__(
        self,
        table: Mapping[tuple[float, int], float] | None = None,
        default: float = 3.0,
        bins: LogBins = LogBins(2),
    ):
        self.table = dict(table or {})
        self.default = default
        self.bins = bins
        self._by_budget: dict[float, list[int]] = {}
        for s, b in self.table:
            self._by_budget.setdefault(s, []).append(b)

    def __call__(self, s: float, context: float) -> float:
        b = self.bins.key(context)
        if (s, b) in self.table:
            return self.table[(s, b)]
        keys = self._by_budget.get(s)
        if keys:
            nearest = min(keys, key=lambda kb: (abs(kb - b), kb))
            return self.table[(s, nearest)]
        return self.default

    @classmethod
    def from_results(cls, results: Iterable[RoundResult], bins: LogBins = LogBins(2), default: float = 3.0) -> "TauPrior":
        acc: dict[tuple[float, int], list[float]] = {}
        for r in results:
            if is_dense(r.budget) or r.batch_size <= 0:
                continue
            key = (float(r.budget), bins.key(r.kv_tokens / r.batch_size))
            a = acc.setdefault(key, [0.0, 0.0])
            a[0] += r.tokens_per_request
            a[1] += 1.0
        return cls({k: v[0] / v[1] for k, v in acc.items()}, default=default, bins=bins)


def _isotonic_increasing(values: Sequence[float], weights: Sequence[float]) -> list[float]:
    blocks: list[list[float]] = []  # [weighted mean, weight, count]
    for v, w in zip(values, weights):
        blocks.append([v, w, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, n2 = blocks.pop()
            v1, w1, n1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    out: list[float] = []
    for v, _, n in blocks:
        out.extend([v] * int(n))
    return out


class TauEstimator:
    def __init__(
        self,
        budgets: Sequence[float],
        k: int,
        *,
        prior: Callable[[float, float], float] | None = None,
        prior_weight: float = 5.0,
        halflife: float = 500.0,
        bins: LogBins = LogBins(2),
        isotonic: bool = True,
    ):
        self.budgets = sorted(float(s) for s in budgets)
        self.k = k
        self.prior = prior or TauPrior()
        self.prior_weight = prior_weight
        self.halflife = halflife
        self.bins = bins
        self.isotonic = isotonic
        self._bin: dict[tuple[float, int], _Stat] = {}
        self._drift: dict[float, _Stat] = {s: _Stat() for s in self.budgets}

    def tracks(self, s: float) -> bool:
        return float(s) in self._drift

    def _clip(self, tau: float) -> float:
        return min(float(self.k + 1), max(1.0, tau))

    def update(self, s: float, context: float, tau: float, now: float, weight: float = 1.0) -> None:
        """Add an observation of τ at budget ``s``, worth ``weight`` (the units of ``prior_weight``)."""
        s = float(s)
        if s not in self._drift:
            raise KeyError(f"budget {s} is not tracked by this estimator")
        if weight <= 0:
            return
        tau = self._clip(tau)
        p = self._clip(self.prior(s, context))
        self._drift[s].add(tau / p, weight, now, self.halflife)
        self._bin.setdefault((s, self.bins.key(context)), _Stat()).add(tau, weight, now, self.halflife)

    def _raw(self, s: float, context: float, now: float) -> tuple[float, float]:
        w0 = self.prior_weight
        ratio_sum, ratio_w = self._drift[s].decayed(now, self.halflife)
        drift = (ratio_sum + w0 * 1.0) / (ratio_w + w0)
        parent = self._clip(self.prior(s, context)) * drift
        st = self._bin.get((s, self.bins.key(context)))
        sy, sw = st.decayed(now, self.halflife) if st else (0.0, 0.0)
        return (sy + w0 * parent) / (sw + w0), sw + w0

    def estimates(self, context: float, now: float) -> dict[float, float]:
        """τ̂ for every tracked budget at this context."""
        raw = [self._raw(s, context, now) for s in self.budgets]
        vals = [v for v, _ in raw]
        if self.isotonic:
            vals = _isotonic_increasing(vals, [w for _, w in raw])
        return {s: self._clip(v) for s, v in zip(self.budgets, vals)}

    def estimate(self, s: float, context: float, now: float) -> float:
        return self.estimates(context, now)[float(s)]

    def effective_weight(self, s: float, context: float, now: float) -> float:
        """Decayed evidence behind τ̂(s) in this context bin, prior included, in ``prior_weight`` units."""
        return self._raw(float(s), context, now)[1]

    def last_seen(self, s: float, context: float) -> float:
        """Round index of the last observation of ``s`` in this context bin (-inf if never)."""
        st = self._bin.get((float(s), self.bins.key(context)))
        return st.last_t if st else -math.inf
