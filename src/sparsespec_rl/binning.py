"""Log-spaced binning used to bucket workload states (context length, B, M)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class LogBins:
    """``key(x) = floor(bins_per_octave * log2(x))``, so bin edges double every
    ``bins_per_octave`` bins. Values ``<= 1`` all land in bin 0."""

    bins_per_octave: int = 1

    def key(self, x: float) -> int:
        if x <= 1.0:
            return 0
        return math.floor(self.bins_per_octave * math.log2(x) + 1e-9)

    def lower_edge(self, key: int) -> float:
        return 2.0 ** (key / self.bins_per_octave)


@dataclass(frozen=True)
class StateBins:
    """2-D binning of the (B, M) state, used by the oracle and headroom analysis."""

    batch: LogBins = LogBins(1)
    kv: LogBins = LogBins(1)

    def key(self, batch_size: int, kv_tokens: int) -> tuple[int, int]:
        return (self.batch.key(batch_size), self.kv.key(kv_tokens))

    def describe(self, key: tuple[int, int]) -> str:
        b, m = key
        return (
            f"B∈[{self.batch.lower_edge(b):.0f},{self.batch.lower_edge(b + 1):.0f}) "
            f"M∈[{self.kv.lower_edge(m):.0f},{self.kv.lower_edge(m + 1):.0f})"
        )
