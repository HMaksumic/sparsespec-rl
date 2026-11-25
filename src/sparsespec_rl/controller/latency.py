"""Latency model: offline-calibrated linear phase costs with online multiplicative correction.

Decoding a small model is memory-bound, so each phase is modelled as

    T(B, kv) = c0 + c1 * B + c2 * kv

where ``c0`` is roughly the weight read and launch overhead, ``c1`` the per-request
cost (sampling, scheduling, verification compute for k+1 tokens), and ``c2`` the cost
per KV token read. A draft step reads the retained KV (Σ_i max(floor, ceil(s·L_i)), see
:mod:`.budget`); verification and dense steps read all ``M``.

The offline fit can be wrong on a new GPU, checkpoint or software stack, so every
phase also carries a per-key correction factor. It is an EWMA of
``log(observed / predicted)``, updated from runtime measurements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Sequence

from ..types import Budget, RoundResult, is_dense


@dataclass(frozen=True)
class LinearCost:
    intercept: float
    per_request: float
    per_kv_token: float

    def __call__(self, batch_size: float, kv_tokens: float) -> float:
        return self.intercept + self.per_request * batch_size + self.per_kv_token * kv_tokens

    @classmethod
    def fit(cls, rows: Iterable[tuple[float, float, float]]) -> "LinearCost":
        """Exact non-negative least squares on ``(B, kv, seconds)`` rows.

        With three features we can enumerate every support set, solve ordinary least
        squares on each, and keep the feasible solution with the lowest error. That is
        the NNLS optimum, with no numpy/scipy needed.
        """
        data = [(1.0, float(b), float(kv), float(t)) for b, kv, t in rows]
        if not data:
            raise ValueError("cannot fit a latency model with no rows")
        # Column scaling keeps the normal equations well conditioned (kv ~ 1e6, B ~ 1e2).
        scale = [max(max(abs(r[j]) for r in data), 1e-12) for j in range(3)]
        xs = [[r[j] / scale[j] for j in range(3)] for r in data]
        ys = [r[3] for r in data]

        best: tuple[float, list[float]] | None = None
        for size in (3, 2, 1):
            for support in combinations(range(3), size):
                sol = _least_squares([[x[j] for j in support] for x in xs], ys)
                if sol is None or any(c < 0 for c in sol):
                    continue
                coef = [0.0, 0.0, 0.0]
                for j, c in zip(support, sol):
                    coef[j] = c
                sse = sum((sum(coef[j] * x[j] for j in range(3)) - y) ** 2 for x, y in zip(xs, ys))
                if best is None or sse < best[0] - 1e-18:
                    best = (sse, coef)
        if best is None:  # only happens with degenerate data; fall back to the mean
            return cls(sum(ys) / len(ys), 0.0, 0.0)
        c = best[1]
        return cls(c[0] / scale[0], c[1] / scale[1], c[2] / scale[2])


def _least_squares(x: Sequence[Sequence[float]], y: Sequence[float]) -> list[float] | None:
    """Solve the normal equations by Gaussian elimination with partial pivoting."""
    n = len(x[0])
    a = [[sum(r[i] * r[j] for r in x) for j in range(n)] for i in range(n)]
    b = [sum(r[i] * yi for r, yi in zip(x, y)) for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            return None
        a[col], a[piv] = a[piv], a[col]
        b[col], b[piv] = b[piv], b[col]
        for r in range(col + 1, n):
            f = a[r][col] / a[col][col]
            for c in range(col, n):
                a[r][c] -= f * a[col][c]
            b[r] -= f * b[col]
    sol = [0.0] * n
    for r in reversed(range(n)):
        sol[r] = (b[r] - sum(a[r][c] * sol[c] for c in range(r + 1, n))) / a[r][r]
    return sol


class _LogRatioEWMA:
    def __init__(self, halflife: float, max_ratio: float):
        self.alpha = 1.0 - 0.5 ** (1.0 / halflife)
        self.bound = math.log(max_ratio)
        self.value = 0.0
        self.count = 0

    def update(self, observed: float, predicted: float) -> None:
        if observed <= 0 or predicted <= 0:
            return
        x = max(-self.bound, min(self.bound, math.log(observed / predicted)))
        self.value += self.alpha * (x - self.value)
        self.count += 1

    @property
    def factor(self) -> float:
        return math.exp(self.value)


class LatencyModel:
    """Predicts per-phase times for a candidate budget at the current state."""

    def __init__(
        self,
        draft_step: LinearCost,
        verify: LinearCost,
        dense_step: LinearCost,
        *,
        correction_halflife: float = 50.0,
        max_correction: float = 4.0,
    ):
        self.draft_step = draft_step
        self.verify = verify
        self.dense_step = dense_step
        self._halflife = correction_halflife
        self._max_correction = max_correction
        self._corr: dict[tuple[str, Budget | None], _LogRatioEWMA] = {}

    # -- prediction -----------------------------------------------------------------
    def _factor(self, key: tuple[str, Budget | None]) -> float:
        c = self._corr.get(key)
        return c.factor if c else 1.0

    def draft_step_time(self, batch_size: int, draft_kv_tokens: int, s: float) -> float:
        """One draft step that reads ``draft_kv_tokens`` KV tokens across the batch.
        ``s`` only selects the online-correction factor."""
        return self.draft_step(batch_size, draft_kv_tokens) * self._factor(("draft", s))

    def verify_time(self, batch_size: int, kv_tokens: int) -> float:
        return self.verify(batch_size, kv_tokens) * self._factor(("verify", None))

    def dense_step_time(self, batch_size: int, kv_tokens: int) -> float:
        return self.dense_step(batch_size, kv_tokens) * self._factor(("dense", None))

    # -- online update --------------------------------------------------------------
    def _ewma(self, key: tuple[str, Budget | None]) -> _LogRatioEWMA:
        if key not in self._corr:
            self._corr[key] = _LogRatioEWMA(self._halflife, self._max_correction)
        return self._corr[key]

    def observe(self, r: RoundResult, k: int) -> None:
        if r.batch_size <= 0:
            return
        if is_dense(r.budget):
            if r.dense_steps > 0:
                pred = self.dense_step(r.batch_size, r.kv_tokens)
                self._ewma(("dense", None)).update(r.t_dense_s / r.dense_steps, pred)
            return
        s = float(r.budget)
        _require_draft_kv(r)
        self._ewma(("draft", s)).update(r.t_draft_s / k, self.draft_step(r.batch_size, r.draft_kv_tokens))
        self._ewma(("verify", None)).update(r.t_verify_s, self.verify(r.batch_size, r.kv_tokens))

    # -- calibration ----------------------------------------------------------------
    @classmethod
    def from_results(cls, results: Iterable[RoundResult], k: int, **kwargs) -> "LatencyModel":
        """Fit all three phases from profiling rounds (fixed-budget and dense runs)."""
        draft, verify, dense = [], [], []
        for r in results:
            if r.batch_size <= 0:
                continue
            if is_dense(r.budget):
                if r.dense_steps > 0:
                    dense.append((r.batch_size, r.kv_tokens, r.t_dense_s / r.dense_steps))
            else:
                _require_draft_kv(r)
                draft.append((r.batch_size, r.draft_kv_tokens, r.t_draft_s / k))
                verify.append((r.batch_size, r.kv_tokens, r.t_verify_s))
        missing = [n for n, rows in (("draft", draft), ("verify", verify), ("dense", dense)) if not rows]
        if missing:
            raise ValueError(f"profiling data has no rounds for phase(s): {', '.join(missing)}")
        return cls(LinearCost.fit(draft), LinearCost.fit(verify), LinearCost.fit(dense), **kwargs)


def _require_draft_kv(r: RoundResult) -> None:
    if r.draft_kv_tokens <= 0:
        raise ValueError(
            f"speculative round {r.round_index} has no draft_kv_tokens. Engines must report the "
            "draft KV actually read; s * kv_tokens is wrong once the per-request floor binds"
        )
