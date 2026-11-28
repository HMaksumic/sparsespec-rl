"""Adaptive budget controller for SparseSpec's fused, staggered iterations (config D).

SparseSpec does not run synchronous rounds: every forward pass mixes drafting and verifying
requests, so the k·T_draft + T_verify model in :mod:`.adaptive` cannot be calibrated on it.
This controller works per decision window (W iterations, ~one draft cycle) instead:

  committed tokens per iteration ≈ (B / C) · τ(s),   τ(s) = 1 + k·α(s)
  time per iteration             ≈ a + b·B + c·D(s) + d·M

with C the cycle length in iterations (the same for every s, so it cancels), α(s) the
per-token draft acceptance at budget s, M the live KV, and D(s) the KV one iteration's drafts
read at budget s: (k / C) · Σ_i max(m, ceil(s·L_i)) over the requests' contexts L_i
(SparseSpec's per-request floor m = num_min_budget). The controller picks the s with the
highest τ(s) / T(s), i.e. committed tokens per second at the current (B, M).

It starts from an offline fit (:func:`fit_window_model` on profiling logs) and keeps
learning: α(s) by an exponentially weighted mean per budget, and the time coefficients by
refitting on everything it has observed. The first window after a switch is not learned
from, because its drafts still used the previous budget (a request switches at its next
verification). Exploration: every ``explore_every`` windows it tries the best alternative
predicted within ``explore_max_regret``. Decisions use only completed windows
(:class:`~.base.CausalityGuard` enforces it).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from ..types import Decision, RoundResult, WorkloadState, budget_label

FEATURES = ("1", "B", "D", "M")


def draft_kv(s: float, contexts: Sequence[int], k: int, cycle: int, m: int) -> float:
    """Expected KV read by one iteration's drafts at budget s (see module docstring)."""
    return (k / cycle) * sum(max(m, math.ceil(s * L)) for L in contexts)


def _fit(rows: Sequence[tuple[Sequence[float], float]], ridge: float = 1e-6) -> list[float] | None:
    """Least squares on scaled features (B, D and M differ by ~10^4), with a tiny ridge."""
    if len(rows) < len(FEATURES) + 2:
        return None
    n = len(FEATURES)
    scale = [max(1e-12, max(abs(x[j]) for x, _ in rows)) for j in range(n)]
    a = [[0.0] * n for _ in range(n)]
    b = [0.0] * n
    for x, y in rows:
        z = [x[j] / scale[j] for j in range(n)]
        for i in range(n):
            b[i] += z[i] * y
            for j in range(n):
                a[i][j] += z[i] * z[j]
    for i in range(n):
        a[i][i] += ridge * len(rows)
    for col in range(n):  # Gaussian elimination with partial pivoting
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-15:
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
    return [sol[j] / scale[j] for j in range(n)]


@dataclass
class WindowModel:
    """Calibration: time-per-iteration coefficients over FEATURES and α per budget."""

    coef: list[float]
    alpha: dict[str, float]  # budget label ("s=0.05") -> acceptance
    k: int = 6
    cycle: int = 8  # iterations per draft cycle with --async_cpu: k drafts + verify + stall
    num_min_budget: int = 128
    window: int = 8
    meta: dict = field(default_factory=dict)

    def iter_time(self, batch_size: float, kv_tokens: float, dkv: float) -> float:
        return sum(c * x for c, x in zip(self.coef, (1.0, batch_size, dkv, kv_tokens)))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.__dict__, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "WindowModel":
        return cls(**json.loads(Path(path).read_text()))


def fit_window_model(iterations: Iterable[dict], window: int = 8, k: int = 6, cycle: int = 8,
                     num_min_budget: int = 128, skip_after_switch: int = 1) -> WindowModel:
    """Fit from hook iteration rows (iterations.jsonl, kind=iteration) of rotation runs.

    Rows are grouped into the windows the hook used; the first ``skip_after_switch``
    windows after a budget change are dropped (mixed budgets). Per window: mean iteration
    time against mean B, mean measured draft KV, mean M. α(s) = accepted / drafted.
    """
    by_window: dict[tuple[str, int], list[dict]] = {}
    for it in iterations:
        if it.get("kind", "iteration") != "iteration" or it.get("budget") in (None, "dense"):
            continue
        by_window.setdefault((it.get("run", ""), int(it["window"])), []).append(it)
    rows, acc = [], {}
    prev_budget, since_switch = {}, {}
    for (run, w) in sorted(by_window):
        its = by_window[(run, w)]
        b = its[0]["budget"]
        since_switch[run] = 0 if prev_budget.get(run) != b else since_switch.get(run, 0) + 1
        prev_budget[run] = b
        if since_switch[run] < skip_after_switch or len(its) < window:
            continue
        its = [i for i in its if i["wall_s"] > 0]
        if not its:
            continue
        n = len(its)
        x = (1.0, sum(i["batch_size"] for i in its) / n, sum(i["draft_kv_tokens"] for i in its) / n,
             sum(i["kv_tokens"] for i in its) / n)
        rows.append((x, sum(i["wall_s"] for i in its) / n))
        a = acc.setdefault(budget_label(float(b)), [0, 0])
        a[0] += sum(i["accepted_tokens"] for i in its)
        a[1] += sum(i["drafted_tokens"] for i in its)
    coef = _fit(rows)
    if coef is None:
        raise ValueError(f"not enough steady windows to fit ({len(rows)})")
    alpha = {lab: a / d for lab, (a, d) in acc.items() if d > 0}
    resid = [y - sum(c * xi for c, xi in zip(coef, x)) for x, y in rows]
    mean_y = sum(y for _, y in rows) / len(rows)
    meta = {"windows": len(rows), "rmse_s": math.sqrt(sum(r * r for r in resid) / len(rows)), "mean_iter_s": mean_y}
    return WindowModel(coef=coef, alpha=alpha, k=k, cycle=cycle, num_min_budget=num_min_budget, window=window, meta=meta)


class WindowAdaptiveController:
    def __init__(self, model: WindowModel, budgets: Sequence[float], explore_every: int = 16,
                 explore_max_regret: float = 0.10, alpha_halflife: float = 64.0, refit_every: int = 32,
                 max_rows: int = 4096, name: str | None = None):
        self.model = model
        self.budgets = sorted(float(b) for b in budgets)
        self.explore_every, self.explore_max_regret = explore_every, explore_max_regret
        self.alpha_halflife, self.refit_every, self.max_rows = alpha_halflife, refit_every, max_rows
        self.name = name or "adaptive[" + ",".join(budget_label(b) for b in self.budgets) + "]"
        # alpha: decayed (sum accepted, sum drafted) per budget, seeded by the calibration with weight ~ 1 window
        prior_drafted = 64.0 * model.k
        self._alpha = {b: [model.alpha.get(budget_label(b), 0.75) * prior_drafted, prior_drafted] for b in self.budgets}
        self._rows: list[tuple[tuple[float, ...], float]] = []
        self._decisions = 0
        self._last_budget: float | None = None
        self._since_switch = 0
        self._observed = 0

    # -- predictions ------------------------------------------------------------------
    def alpha(self, s: float) -> float:
        a, d = self._alpha[s]
        return a / d if d > 0 else 0.75

    def predict(self, s: float, state: WorkloadState) -> float:
        """Predicted committed tokens per second at budget s, up to the common factor B / cycle."""
        m = self.model
        ctx = state.contexts or ((int(state.mean_context),) * state.batch_size)
        t = m.iter_time(state.batch_size, state.kv_tokens, draft_kv(s, ctx, m.k, m.cycle, m.num_min_budget))
        tau = 1.0 + m.k * self.alpha(s)
        return tau / max(t, 1e-6)

    # -- Controller protocol ----------------------------------------------------------
    def decide(self, state: WorkloadState) -> Decision:
        self._decisions += 1
        if state.batch_size == 0:
            return Decision(self._last_budget or self.budgets[0], "hold")
        scores = {b: self.predict(b, state) for b in self.budgets}
        best = max(scores, key=scores.get)
        choice, reason = best, "exploit"
        if self.explore_every and self._decisions % self.explore_every == 0:
            alts = [b for b in self.budgets if b != best and scores[b] >= (1 - self.explore_max_regret) * scores[best]]
            if alts:
                choice, reason = max(alts, key=scores.get), "explore"
        pred = {budget_label(b): 1.0 / v for b, v in scores.items()}  # seconds per (scaled) committed token
        return Decision(choice, reason, pred)

    def observe(self, r: RoundResult) -> None:
        self._observed += 1
        b = float(r.budget)
        self._since_switch = 0 if b != self._last_budget else self._since_switch + 1
        self._last_budget = b
        if self._since_switch < 1 or r.t_verify_s <= 0:
            return  # first window after a switch: drafts partly used the previous budget
        w = 0.5 ** (1.0 / self.alpha_halflife)
        for s in self._alpha:
            self._alpha[s][0] *= w if s == b else 1.0
            self._alpha[s][1] *= w if s == b else 1.0
        self._alpha[b][0] += r.accepted_tokens
        self._alpha[b][1] += r.drafted_tokens
        n_iter = self.model.window
        self._rows.append(((1.0, float(r.batch_size), float(r.draft_kv_tokens), float(r.kv_tokens)), r.t_verify_s / n_iter))
        if len(self._rows) > self.max_rows:
            self._rows = self._rows[-self.max_rows:]
        if self._observed % self.refit_every == 0 and len(self._rows) >= 64:
            coef = _fit(self._rows)
            if coef is not None and coef[0] > -1.0:  # keep the calibration if a refit is degenerate
                self.model.coef = coef


__all__ = ["FEATURES", "WindowAdaptiveController", "WindowModel", "draft_kv", "fit_window_model"]
