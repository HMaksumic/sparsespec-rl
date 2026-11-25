"""Per-state latency tables from profiling rounds: the basis of the oracle (E) and the
headroom estimate (go/no-go for the controller).

Latency per cell and option is a ratio of sums: Σ compute time / Σ tokens per request.
That is seconds per committed token per request, the same quantity the controller predicts.
Controller and switch overhead are excluded, because profiling runs fixed budgets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from ..binning import StateBins
from ..types import Budget, RoundResult, budget_label, is_dense

Cell = tuple[int, int]


@dataclass
class CellStat:
    time_s: float = 0.0
    tokens_per_request: float = 0.0
    rounds: int = 0

    @property
    def latency(self) -> float:
        return self.time_s / self.tokens_per_request if self.tokens_per_request > 0 else float("inf")


def cell_stats(results: Iterable[RoundResult], bins: StateBins = StateBins()) -> dict[Cell, dict[Budget, CellStat]]:
    table: dict[Cell, dict[Budget, CellStat]] = {}
    for r in results:
        if r.batch_size <= 0 or r.committed_tokens <= 0:
            continue
        st = table.setdefault(bins.key(r.batch_size, r.kv_tokens), {}).setdefault(r.budget, CellStat())
        st.time_s += r.t_compute_s
        st.tokens_per_request += r.tokens_per_request
        st.rounds += 1
    return table


def _usable(stats: Mapping[Budget, CellStat], options: Sequence[Budget], min_rounds: int) -> dict[Budget, float]:
    return {o: stats[o].latency for o in options if o in stats and stats[o].rounds >= min_rounds}


def oracle_table(
    results: Iterable[RoundResult],
    bins: StateBins = StateBins(),
    options: Sequence[Budget] | None = None,
    min_rounds: int = 3,
) -> dict[Cell, Budget]:
    """Best option per cell, among options with at least ``min_rounds`` rounds there."""
    stats = cell_stats(results, bins)
    opts = list(options) if options is not None else sorted({b for c in stats.values() for b in c}, key=_order)
    out = {}
    for cell, per in stats.items():
        lat = _usable(per, opts, min_rounds)
        if lat:
            out[cell] = min(lat, key=lambda o: (lat[o], _order(o)))
    return out


def trajectory_weights(results: Iterable[RoundResult], bins: StateBins = StateBins()) -> dict[Cell, float]:
    """Cell weights = per-request tokens committed in that cell along a real trajectory
    (e.g. a dense rollout). Weighting the latency table by these gives the time each
    option would spend on that workload."""
    w: dict[Cell, float] = {}
    for r in results:
        if r.batch_size > 0:
            key = bins.key(r.batch_size, r.kv_tokens)
            w[key] = w.get(key, 0.0) + r.tokens_per_request
    return w


def headroom(
    results: Iterable[RoundResult],
    bins: StateBins = StateBins(),
    weights: Mapping[Cell, float] | None = None,
    options: Sequence[Budget] | None = None,
    min_rounds: int = 3,
) -> dict[str, Any]:
    """Compare the best single fixed option against the per-cell oracle.

    Only cells where *every* option has data are used, so the comparison is like for
    like. Without ``weights`` the cells count equally, which is a crude stand-in for the
    real workload, and the report says so.
    """
    stats = cell_stats(results, bins)
    opts = list(options) if options is not None else sorted({b for c in stats.values() for b in c}, key=_order)
    complete = {c: _usable(p, opts, min_rounds) for c, p in stats.items()}
    complete = {c: lat for c, lat in complete.items() if len(lat) == len(opts)}
    if weights is not None:
        complete = {c: lat for c, lat in complete.items() if weights.get(c, 0.0) > 0}
    if not complete:
        raise ValueError("no cell has data for every option; widen bins or lower min_rounds")
    w = {c: (weights[c] if weights is not None else 1.0) for c in complete}

    total = {o: sum(w[c] * complete[c][o] for c in complete) for o in opts}
    oracle_total = sum(w[c] * min(complete[c].values()) for c in complete)
    sparse = [o for o in opts if not is_dense(o)]
    best_fixed = min(sparse, key=lambda o: total[o]) if sparse else None
    best_any = min(opts, key=lambda o: total[o])

    def gain(ref: Budget | None) -> float | None:
        return None if ref is None else 1.0 - oracle_total / total[ref]

    cells = []
    for c in sorted(complete):
        lat = complete[c]
        best = min(lat, key=lambda o: (lat[o], _order(o)))
        cells.append(
            {
                "cell": list(c),
                "range": bins.describe(c),
                "weight": w[c],
                "best": budget_label(best),
                "latency_s": {budget_label(o): lat[o] for o in opts},
            }
        )
    return {
        "weighting": "trajectory" if weights is not None else "uniform (no trajectory given)",
        "options": [budget_label(o) for o in opts],
        "n_cells": len(complete),
        "n_cells_dropped_incomplete": len(stats) - len(complete),
        "relative_time": {budget_label(o): total[o] / oracle_total for o in opts},
        "best_fixed_sparse": budget_label(best_fixed) if best_fixed is not None else None,
        "best_fixed_any": budget_label(best_any),
        "oracle_gain_vs_best_fixed_sparse": gain(best_fixed),
        "oracle_gain_vs_best_fixed_any": gain(best_any),
        "cells": cells,
    }


def _order(b: Budget) -> tuple[int, float]:
    return (1, 0.0) if is_dense(b) else (0, float(b))
