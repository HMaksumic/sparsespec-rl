"""Retrospective oracle (config E): best budget per (B, M) cell from independent profiling.

This is an analysis reference, not a deployable method. Its table comes from profiling
data that knows, for every cell, how every budget performed. Build the table with
:func:`sparsespec_rl.analysis.cells.oracle_table` from profiling runs that are
*independent* of the evaluation runs.
"""

from __future__ import annotations

from typing import Mapping

from ..binning import StateBins
from ..types import Budget, Decision, RoundResult, WorkloadState, validate_budget


class OracleController:
    def __init__(
        self,
        table: Mapping[tuple[int, int], Budget],
        bins: StateBins = StateBins(),
        name: str = "oracle",
    ):
        if not table:
            raise ValueError("oracle table is empty")
        self.table = {k: validate_budget(v) for k, v in table.items()}
        self.bins = bins
        self.name = name

    def decide(self, state: WorkloadState) -> Decision:
        key = self.bins.key(state.batch_size, state.kv_tokens)
        if key in self.table:
            return Decision(self.table[key], "oracle")
        # Unprofiled cell: take the nearest profiled cell (L1 in bin units, deterministic ties).
        nearest = min(self.table, key=lambda c: (abs(c[0] - key[0]) + abs(c[1] - key[1]), c))
        return Decision(self.table[nearest], "oracle-nearest")

    def observe(self, result: RoundResult) -> None:
        pass
