"""Draft-length (k) controller for SparseSpec's staggered cycles, anchored on a default k.

Why k: per-position acceptance falls from ~95% at the first draft to ~61% at the sixth
(controller_v2 rep 1, s = 0.05), yet even the sixth draft is usually kept. Verification
reads the full KV once per cycle (about half of an iteration's time), so a longer cycle
spreads that cost over more tokens until late drafts are rejected too often to pay for
themselves. The fitted model puts the best fixed k at 8-9, +3-5% over k = 6.

Model. With --async_cpu every request runs a cycle of C = k + 2 iterations (k drafts,
verify, stall), staggered, so B/C requests verify per iteration:

    tokens/s  = (B / C) * tau(k) / T(k)
    tau(k)    = 1 + sum_{i<=k} P(drafts 1..i all accepted) = 1 + sum_i prod_{j<=i} q_j
    T(k)      = a + b*B + e*(B/C)*(k+1) + c*(k/C)*sum_r + d*sum_L/C

q_j is the acceptance of draft position j given position j-1 was accepted; sum_r is the KV
one draft step reads across the batch (sum of max(m, ceil(s*L_i))); sum_L = M. e is the
extra cost of one more verified token per verifying request: it is not identifiable from
k = 6 runs alone (e = 0 there, folded into b) and is fitted by scripts/analyze_k_sweep.py
across k.

Decision rule (as controller v2): run ``default`` unless a challenger's predicted gain has
a one-sided lower confidence bound above ``margin`` for ``confirm`` consecutive windows;
stay while the bound is at least ``stay_margin``; after a revert hold the default for
``cooldown`` windows. The bound is computed pessimistically for the challenger: positions
only the challenger drafts use q's lower bound, positions only the default drafts use q's
upper bound. Positions never drafted (beyond the engine's k) rest on the calibration's
prior with a weak weight, so the controller does not promote to a draft length it has no
evidence for.

Actuation. SparseSpec's scheduler uses one global ``spec_stride`` (staggering at
admission, the per-request ``cur_spec_idx <= spec_stride`` assert, verify buffers of
spec_stride + 1 tokens), so switching k mid-run needs scheduler support that is not in
5c9616c. The hook therefore runs this controller in **shadow** mode: it decides every
window and logs what it would run, while the engine keeps its fixed k. Shadow decisions on
a k-sweep (scripts/analyze_k_sweep.py) estimate what actuation would gain before anyone
patches the scheduler.

Causality: ``decide`` sees only the pre-window state and windows already observed; the
guard rejects observing an undecided window or deciding a window twice. Acceptance is
never touched, so speculative sampling stays exact.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, NamedTuple

from ..types import WorkloadState
from .budget import retained_tokens

#: Conditional acceptance by draft position, controller_v2 rep 1 (s = 0.05, paper settings): measured
#: from the 2,480 iterations in which exactly one request verified.
MEASURED_Q = (0.949, 0.945, 0.911, 0.918, 0.913, 0.892)
#: Per-position decline used to extrapolate beyond the measured positions (positions 2-6 fall ~0.013 each).
EXTRAPOLATION_SLOPE = 0.013
MAX_K = 15  # SparseSpec's sparsespec.py accepts spec_stride <= 15 (RejectionSampler.MAX_SPEC_LEN = k + 1 bound)


def extrapolate_q(measured: Iterable[float], n: int = MAX_K, slope: float = EXTRAPOLATION_SLOPE,
                  floor: float = 0.5) -> tuple[float, ...]:
    q = [float(x) for x in measured]
    if not q:
        raise ValueError("need at least one measured position")
    last, base = q[-1], len(q)
    while len(q) < n:
        q.append(max(floor, last - slope * (len(q) + 1 - base)))
    return tuple(q[:n])


@dataclass(frozen=True)
class KCostModel:
    """Iteration time as a function of k, B and the batch's contexts (seconds)."""

    a: float = 2.81e-3  # fixed per iteration
    b: float = 15.5e-6  # per active request per iteration
    e: float = 0.0  # per extra verified token per verifying request (fitted across k)
    c: float = 16.5e-9  # per draft-read KV token
    d: float = 52.7e-9  # per verified KV token (each request verifies its whole context once per cycle)

    def iteration_time(self, k: int, batch_size: int, sum_reads: float, sum_context: float) -> float:
        cyc = k + 2
        return (self.a + self.b * batch_size + self.e * batch_size / cyc * (k + 1)
                + self.c * k / cyc * sum_reads + self.d * sum_context / cyc)

    def tokens_per_s(self, k: int, tau: float, batch_size: int, sum_reads: float, sum_context: float) -> float:
        t = self.iteration_time(k, batch_size, sum_reads, sum_context)
        return batch_size / (k + 2) * tau / max(t, 1e-9)


@dataclass(frozen=True)
class KModel:
    """Calibration: cost coefficients and the prior per-position acceptance."""

    cost: KCostModel = field(default_factory=KCostModel)
    prior_q: tuple[float, ...] = field(default_factory=lambda: extrapolate_q(MEASURED_Q))
    measured_positions: int = len(MEASURED_Q)  # prior_q beyond this is extrapolated (weak prior)
    num_min_budget: int = 192
    source: str = "built-in: controller_v2 rep 1 fit (k = 6 only)"

    def __post_init__(self):
        q = tuple(float(x) for x in self.prior_q)
        if len(q) < MAX_K:
            q = extrapolate_q(q[: self.measured_positions] or q, MAX_K)
        if not all(0.0 < x < 1.0 for x in q):
            raise ValueError("prior_q must lie in (0, 1)")
        object.__setattr__(self, "prior_q", q)

    def to_json(self) -> dict:
        return {"cost": asdict(self.cost), "prior_q": list(self.prior_q), "measured_positions": self.measured_positions,
                "num_min_budget": self.num_min_budget, "source": self.source}

    @classmethod
    def from_json(cls, d: Mapping) -> "KModel":
        return cls(cost=KCostModel(**d.get("cost", {})), prior_q=tuple(d.get("prior_q", MEASURED_Q)),
                   measured_positions=int(d.get("measured_positions", len(MEASURED_Q))),
                   num_min_budget=int(d.get("num_min_budget", 192)), source=str(d.get("source", "")))

    @classmethod
    def load(cls, path: str | Path) -> "KModel":
        return cls.from_json(json.loads(Path(path).read_text()))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_json(), indent=2))


class PositionAcceptance:
    """Per-position acceptance learned from verifications, shrunk toward the calibration.

    One verification that drafted ``d`` tokens and accepted the first ``a`` of them reached
    positions 1..min(a+1, d) and accepted positions 1..a. Counts decay with a half-life in
    verifications, so the estimate follows the policy as it drifts.
    """

    def __init__(self, prior_q: Iterable[float], measured_positions: int, prior_weight: float = 2000.0,
                 extrapolated_weight: float = 50.0, halflife: float = 20000.0):
        self.prior_q = tuple(prior_q)
        self.n = len(self.prior_q)
        self.measured_positions = measured_positions
        self.prior_weight, self.extrapolated_weight, self.halflife = prior_weight, extrapolated_weight, halflife
        self.reached = [0.0] * self.n
        self.accepted = [0.0] * self.n
        self.ignored = 0  # histogram entries that could not be one request's verification

    def observe(self, hist: Mapping[tuple[int, int], int], max_drafted: int) -> int:
        """Add one window's ``{(drafted, accepted): count}``; returns the verifications used.

        Entries with ``drafted > max_drafted`` are sums over several requests (the engine reported
        a batch total), which cannot be split into positions: they are counted and skipped."""
        used = 0
        for (d, a), cnt in hist.items():
            d, a, cnt = int(d), int(a), int(cnt)
            if cnt <= 0 or d <= 0:
                continue
            if d > max_drafted or d > self.n:
                self.ignored += cnt
                continue
            used += cnt
        if used and self.halflife > 0:
            f = 0.5 ** (used / self.halflife)
            self.reached = [x * f for x in self.reached]
            self.accepted = [x * f for x in self.accepted]
        for (d, a), cnt in hist.items():
            d, a, cnt = int(d), int(a), int(cnt)
            if cnt <= 0 or d <= 0 or d > max_drafted or d > self.n:
                continue
            a = max(0, min(a, d))
            for i in range(min(a + 1, d)):
                self.reached[i] += cnt
            for i in range(a):
                self.accepted[i] += cnt
        return used

    def _weight(self, i: int) -> float:
        return self.prior_weight if i < self.measured_positions else self.extrapolated_weight

    def q(self, i: int) -> float:
        w = self._weight(i)
        return (self.accepted[i] + w * self.prior_q[i]) / (self.reached[i] + w)

    def sd(self, i: int) -> float:
        q = self.q(i)
        return math.sqrt(q * (1.0 - q) / (self.reached[i] + self._weight(i)))

    def evidence(self, i: int) -> float:
        return self.reached[i]

    def tau(self, k: int, lower: Iterable[int] = (), upper: Iterable[int] = (), z: float = 1.645) -> float:
        """1 + expected accepted drafts at draft length k; positions (0-based) in ``lower``/``upper``
        use q's one-sided bound instead of its mean."""
        lo, up = set(lower), set(upper)
        survive, tau = 1.0, 1.0
        for i in range(min(k, self.n)):
            q = self.q(i)
            if i in lo:
                q -= z * self.sd(i)
            elif i in up:
                q += z * self.sd(i)
            survive *= min(max(q, 0.0), 1.0)
            tau += survive
        return tau


@dataclass(frozen=True)
class KConfig:
    candidates: tuple[int, ...] = (4, 6, 8, 10, 12)
    default: int = 6
    margin: float = 0.02  # promote when the gain's lower bound exceeds this...
    confirm: int = 4  # ...for this many consecutive windows
    stay_margin: float = 0.01
    cooldown: int = 8
    z: float = 1.645
    min_batch: int = 16  # hold below this batch size (the tail is noisy)
    warmup: int = 2  # windows not learned from (the first cycle after prefill)
    prior_weight: float = 2000.0  # verifications; at B = 256 about 8 windows
    extrapolated_weight: float = 50.0
    halflife: float = 20000.0  # verifications

    def __post_init__(self):
        ks = tuple(sorted({int(k) for k in self.candidates}))
        if not ks or ks[0] < 1 or ks[-1] > MAX_K:
            raise ValueError(f"candidates must lie in 1..{MAX_K}, got {self.candidates}")
        if int(self.default) not in ks:
            raise ValueError(f"default {self.default} is not one of the candidates {ks}")
        if self.confirm < 1 or self.cooldown < 0 or self.warmup < 0:
            raise ValueError("confirm must be >= 1; cooldown and warmup >= 0")
        if self.stay_margin > self.margin:
            raise ValueError("stay_margin must not exceed margin, or the controller would chatter")
        object.__setattr__(self, "candidates", ks)
        object.__setattr__(self, "default", int(self.default))


class KDecision(NamedTuple):
    k: int
    reason: str  # default | confirming | promote | stay | revert | hold
    predicted: dict  # "k=8" -> predicted tokens/s; "gain_lb:k=8" -> lower bound on the gain over the default


class KCausalityError(RuntimeError):
    pass


class DraftLengthController:
    """Anchored k controller. ``k_engine`` is the draft length the engine actually runs: only
    positions up to it are ever observed."""

    def __init__(self, model: KModel = KModel(), config: KConfig = KConfig(), *, k_engine: int = 6,
                 num_min_budget: int | None = None, name: str | None = None):
        self.model, self.config, self.k_engine = model, config, int(k_engine)
        self.num_min_budget = int(num_min_budget if num_min_budget is not None else model.num_min_budget)
        self.acc = PositionAcceptance(model.prior_q, model.measured_positions, config.prior_weight,
                                      config.extrapolated_weight, config.halflife)
        self.name = name or f"k-anchored[{','.join(map(str, config.candidates))};default={config.default}]"
        self._current = config.default
        self._last_choice: int | None = None
        self._streak, self._candidate, self._cooldown_until = 0, None, -1
        self._next_window = 0
        self._pending: set[int] = set()
        self._reasons: Counter = Counter()
        self._chosen: Counter = Counter()
        self._switches = 0
        self._learned = 0

    # -- prediction ----------------------------------------------------------------------
    def _rates(self, state: WorkloadState, s: float) -> tuple[dict[int, float], dict[int, float]]:
        cfg, cost = self.config, self.model.cost
        b = state.batch_size
        contexts = state.contexts or (round(state.mean_context),) * b
        sum_reads = sum(retained_tokens(s, L, self.num_min_budget) for L in contexts)
        sum_ctx = float(state.kv_tokens)
        d = cfg.default
        rate = {k: cost.tokens_per_s(k, self.acc.tau(k), b, sum_reads, sum_ctx) for k in cfg.candidates}
        gain_lb = {}
        for k in cfg.candidates:
            if k == d:
                continue
            lo_k, hi_k = min(k, d), max(k, d)
            extra = range(lo_k, hi_k)  # 0-based positions only the longer of the two drafts
            if k > d:  # challenger drafts more: pessimistic = those positions accepted less often
                tau_k, tau_d = self.acc.tau(k, lower=extra, z=cfg.z), self.acc.tau(d)
            else:  # challenger drafts less: pessimistic = the dropped positions were worth more
                tau_k, tau_d = self.acc.tau(k), self.acc.tau(d, upper=extra, z=cfg.z)
            pk = cost.tokens_per_s(k, tau_k, b, sum_reads, sum_ctx)
            pd = cost.tokens_per_s(d, tau_d, b, sum_reads, sum_ctx)
            gain_lb[k] = pk / pd - 1.0
        return rate, gain_lb

    # -- protocol ------------------------------------------------------------------------
    def decide(self, state: WorkloadState, s: float) -> KDecision:
        w = state.round_index
        if w < self._next_window:
            raise KCausalityError(f"window {w} was already decided (next undecided is {self._next_window})")
        self._next_window = w + 1
        self._pending.add(w)
        if state.batch_size < max(1, self.config.min_batch):
            return self._emit(self._current if self._last_choice is None else self._last_choice, "hold", {})
        rate, gain_lb = self._rates(state, float(s))
        if self._current != self.config.default:
            k, reason = self._stay_or_revert(w, gain_lb)
        else:
            k, reason = self._default_or_promote(w, gain_lb)
        predicted = {f"k={k_}": r for k_, r in rate.items()}
        predicted.update({f"gain_lb:k={k_}": g for k_, g in gain_lb.items()})
        return self._emit(k, reason, predicted)

    def _stay_or_revert(self, w: int, gain_lb: dict[int, float]) -> tuple[int, str]:
        if gain_lb.get(self._current, -1.0) >= self.config.stay_margin:
            return self._current, "stay"
        self._current = self.config.default
        self._cooldown_until = w + self.config.cooldown
        return self._current, "revert"

    def _default_or_promote(self, w: int, gain_lb: dict[int, float]) -> tuple[int, str]:
        # The streak counts windows in which some challenger clears the margin, and promotion picks the best
        # one then: two close challengers (k = 10 vs 12) trading places must not reset it forever.
        best = max(gain_lb, key=gain_lb.get, default=None)
        if best is None or gain_lb[best] <= self.config.margin or w < self._cooldown_until:
            self._streak, self._candidate = 0, None
            return self.config.default, "default"
        self._streak += 1
        self._candidate = best
        if self._streak < self.config.confirm:
            return self.config.default, "confirming"
        self._current, self._streak, self._candidate = best, 0, None
        return best, "promote"

    def _emit(self, k: int, reason: str, predicted: dict) -> KDecision:
        if self._last_choice is not None and k != self._last_choice:
            self._switches += 1
        self._last_choice = k
        self._reasons[reason] += 1
        self._chosen[k] += 1
        return KDecision(k, reason, predicted)

    def observe(self, window: int, hist: Mapping[tuple[int, int], int]) -> None:
        """Window ``window``'s verifications as ``{(drafted, accepted): count}``."""
        if window not in self._pending:
            raise KCausalityError(f"window {window} observed but never decided, or observed twice")
        self._pending.discard(window)
        if window < self.config.warmup:
            return
        if self.acc.observe(hist, max_drafted=self.k_engine):
            self._learned += 1

    def stats(self) -> dict:
        n = sum(self._reasons.values())
        return {"decisions": n, "decisions_by_reason": dict(self._reasons),
                "windows_by_k": {f"k={k}": c for k, c in sorted(self._chosen.items())},
                "switches": self._switches, "switch_rate": self._switches / max(1, n - 1),
                "windows_learned": self._learned, "ignored_histogram_entries": self.acc.ignored,
                "q_estimate": [round(self.acc.q(i), 4) for i in range(min(self.acc.n, max(self.config.candidates)))],
                "verifications_by_position": [round(self.acc.evidence(i)) for i in range(self.k_engine)],
                "k_engine": self.k_engine, "num_min_budget": self.num_min_budget, "model_source": self.model.source,
                "mode": "shadow"}


def hist_from_counter(counter: Mapping[str, int]) -> dict[tuple[int, int], int]:
    """``{"d:a": n}`` (the JSON form written to logs) -> ``{(d, a): n}``."""
    out: dict[tuple[int, int], int] = {}
    for key, n in counter.items():
        d, a = key.split(":")
        out[(int(d), int(a))] = int(n)
    return out


__all__ = ["DraftLengthController", "KCausalityError", "KConfig", "KCostModel", "KDecision", "KModel",
           "MEASURED_Q", "PositionAcceptance", "extrapolate_q", "hist_from_counter"]
