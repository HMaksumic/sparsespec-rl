"""Controller v2 for SparseSpec's staggered windows (configuration D), anchored on a default budget.

It runs ``default`` (s = 0.05) unless a challenger's predicted throughput gain, net of
T_control, has a lower confidence bound above ``margin`` for ``confirm`` consecutive
windows. It stays on a promoted challenger while that bound is at least ``stay_margin``,
reverts as soon as it is not, and then holds the default for ``cooldown`` windows. The
window-time model is the offline calibration (:class:`~.window.WindowModel`) and is never
refit online; see docs/decisions/2026-11-30-controller-v2.md for why v1's refits failed.

Acceptance is learned online per context bin (:class:`~.tau.TauEstimator`). With
--async_cpu a request's cycle is k drafts + verify + stall = k + 2 = 8 iterations, one
window, so the verifications in window w score drafts made under window w-1's budget:
each window's acceptance is credited to the previous decision. A probe holds a stale
challenger for ``probe_len`` windows, so that it is actually measured.

Decisions use only completed windows (:class:`~.base.CausalityGuard` enforces it), which
keeps speculative sampling exact.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

from ..types import Decision, RoundResult, WorkloadState, budget_label, is_dense, parse_budget
from .tau import TauEstimator
from .window import WindowModel, draft_kv

#: Unit of acceptance evidence: one window in which 64 requests verified.
REF_REQUESTS = 64


@dataclass(frozen=True)
class AnchoredConfig:
    budgets: tuple[float, ...] = (0.03, 0.05)  # 0.10 lost 6.2% at paper settings and was v1's lock-in arm
    default: float = 0.05
    margin: float = 0.02  # promote when the gain's lower bound exceeds this...
    confirm: int = 4  # ...for this many consecutive windows
    stay_margin: float = 0.01  # keep a promoted challenger while its lower bound is at least this
    cooldown: int = 8  # windows on the default after a revert before the next promotion
    probe_every: int = 64  # at most one probe per this many windows (0 disables probing)
    probe_len: int = 3
    probe_max_regret: float = 0.02  # probe only challengers predicted within this of the default
    probe_min_batch: int = 16  # no probes in the noisy tail of a rollout
    stale_after: int = 256  # windows without data in a context bin before a challenger is probed again
    warmup: int = 2  # windows not learned from: the first draft cycle after prefill uses full attention
    z: float = 1.645  # one-sided 95% lower bound
    tau_unit_sd: float = 0.2  # s.d. of tau over one REF_REQUESTS window, in tokens
    model_gain_sd: float = 0.0  # extra relative s.d. of predicted gains, for cost-model error
    prior_weight: float = 5.0  # strength of the calibrated acceptance, in REF_REQUESTS windows
    tau_halflife: float = 2000.0  # windows
    switch_cost_s: float = 0.0  # SparseSpec switches by data only: no CUDA-graph recapture, no KV re-layout
    decide_halflife: float = 50.0  # windows, for the T_control estimate of decision time

    def __post_init__(self):
        budgets = tuple(sorted(float(b) for b in self.budgets))
        if not budgets or len(set(budgets)) != len(budgets):
            raise ValueError(f"budgets must be distinct and non-empty, got {self.budgets}")
        if float(self.default) not in budgets:
            raise ValueError(f"default {self.default} is not one of the budgets {budgets}")
        if self.confirm < 1 or self.probe_len < 1 or self.cooldown < 0 or self.warmup < 0:
            raise ValueError("confirm and probe_len must be >= 1; cooldown and warmup >= 0")
        if self.stay_margin > self.margin:
            raise ValueError("stay_margin must not exceed margin, or the controller would chatter")
        object.__setattr__(self, "budgets", budgets)
        object.__setattr__(self, "default", float(self.default))


class _Gain(NamedTuple):
    point: float  # predicted throughput gain of a challenger over the default
    lower: float  # its one-sided lower confidence bound


def _calibrated_alpha(model: WindowModel, s: float) -> float:
    """The calibration's acceptance at ``s``, or at the nearest calibrated budget."""
    alpha = {parse_budget(label): a for label, a in model.alpha.items()}
    if not alpha:
        return 0.78  # fixed-budget sweep at s = 0.05
    return alpha[min(alpha, key=lambda b: (abs(b - s), b))]


class AnchoredWindowController:
    def __init__(self, model: WindowModel, config: AnchoredConfig = AnchoredConfig(), *, k: int | None = None,
                 num_min_budget: int | None = None, name: str | None = None):
        """``k`` and ``num_min_budget`` default to the calibration file's values. Pass the run's own:
        files fit before ``fit_window_model.py --num_min_budget`` existed record 128 for every run."""
        self.model = model
        self.config = config
        self.k = int(k if k is not None else model.k)
        self.cycle = int(model.cycle)
        self.num_min_budget = int(num_min_budget if num_min_budget is not None else model.num_min_budget)
        self.budgets = config.budgets
        self.default = config.default
        prior_tau = {s: 1.0 + self.k * _calibrated_alpha(model, s) for s in self.budgets}
        self.tau = TauEstimator(self.budgets, self.k, prior=lambda s, _context: prior_tau[s],
                                prior_weight=config.prior_weight, halflife=config.tau_halflife, isotonic=True)
        self.name = name or (f"anchored[{','.join(budget_label(b) for b in self.budgets)};"
                             f"default={budget_label(self.default)}]")
        self._current = self.default  # the budget the controller has settled on; a probe does not change it
        self._last_choice: float | None = None
        self._streak = 0
        self._candidate: float | None = None
        self._cooldown_until = -1
        self._probe_arm: float | None = None
        self._probe_left = 0
        self._last_probe = 0  # so the first probe comes one probe interval into the run
        self._decided: dict[int, float] = {}  # recent windows' budgets, for crediting acceptance
        self._probe_windows: set[int] = set()
        self._decide_s = 0.0
        self._decide_alpha = 1.0 - 0.5 ** (1.0 / config.decide_halflife)
        self._reasons: Counter = Counter()
        self._learned: Counter = Counter()
        self._switches = 0
        self._probes_learned = 0

    # -- prediction -----------------------------------------------------------------------
    def _predict(self, state: WorkloadState) -> tuple[dict[float, float], dict[float, float]]:
        """Per budget: predicted seconds per committed token (with T_control), and the relative s.e. of tau."""
        cfg, model = self.config, self.model
        b, m, now, context = state.batch_size, state.kv_tokens, state.round_index, state.mean_context
        contexts = state.contexts or (round(context),) * b
        taus = self.tau.estimates(context, now)
        latency, rel_se = {}, {}
        for s in self.budgets:
            dkv = draft_kv(s, contexts, self.k, self.cycle, self.num_min_budget)
            t_window = model.window * max(model.iter_time(b, m, dkv), 1e-6)
            # T_control: a decision every window, plus a switch amortized over the dwell it commits to
            t_control = self._decide_s + (cfg.switch_cost_s / max(1, cfg.cooldown) if s != self._current else 0.0)
            latency[s] = (t_window + t_control) / (b * taus[s])  # every request verifies once per window
            weight = self.tau.effective_weight(s, context, now)
            rel_se[s] = cfg.tau_unit_sd / math.sqrt(weight) / taus[s] if weight > 0 else 1.0
        return latency, rel_se

    def _gains(self, latency: dict[float, float], rel_se: dict[float, float]) -> dict[float, _Gain]:
        cfg, d = self.config, self.default
        gains = {}
        for c in self.budgets:
            if c != d:
                point = latency[d] / latency[c] - 1.0
                se = math.sqrt(rel_se[c] ** 2 + rel_se[d] ** 2 + cfg.model_gain_sd ** 2)
                gains[c] = _Gain(point, point - cfg.z * se)
        return gains

    # -- Controller protocol --------------------------------------------------------------
    def decide(self, state: WorkloadState) -> Decision:
        w = state.round_index
        if state.batch_size <= 0:
            return self._emit(w, self._current if self._last_choice is None else self._last_choice, "hold", {})
        latency, rel_se = self._predict(state)
        gains = self._gains(latency, rel_se)
        if self._probe_left > 0:
            self._probe_left -= 1
            choice, reason = self._probe_arm, "probe"
        elif self._current != self.default:
            choice, reason = self._stay_or_revert(w, gains)
        else:
            choice, reason = self._default_or_promote(w, gains)
            if reason != "promote":
                arm = self._probe_candidate(state, gains)
                if arm is not None:
                    choice, reason = arm, "probe"
                    self._probe_arm, self._probe_left, self._last_probe = arm, self.config.probe_len - 1, w
                    self._streak, self._candidate = 0, None
        predicted = {budget_label(s): latency[s] for s in self.budgets}
        predicted.update({f"gain_lb:{budget_label(c)}": g.lower for c, g in gains.items()})
        return self._emit(w, choice, reason, predicted)

    def _stay_or_revert(self, w: int, gains: dict[float, _Gain]) -> tuple[float, str]:
        if gains[self._current].lower >= self.config.stay_margin:
            return self._current, "stay"
        self._current = self.default
        self._cooldown_until = w + self.config.cooldown
        return self.default, "revert"

    def _default_or_promote(self, w: int, gains: dict[float, _Gain]) -> tuple[float, str]:
        best = max(gains, key=lambda c: gains[c].lower, default=None)
        if best is None or gains[best].lower <= self.config.margin or w < self._cooldown_until:
            self._streak, self._candidate = 0, None
            return self.default, "default"
        self._streak = self._streak + 1 if best == self._candidate else 1
        self._candidate = best
        if self._streak < self.config.confirm:
            return self.default, "confirming"
        self._current, self._streak, self._candidate = best, 0, None
        return best, "promote"

    def _probe_candidate(self, state: WorkloadState, gains: dict[float, _Gain]) -> float | None:
        cfg, w = self.config, state.round_index
        if cfg.probe_every <= 0 or state.batch_size < cfg.probe_min_batch or w - self._last_probe < cfg.probe_every:
            return None
        ages = {c: w - self.tau.last_seen(c, state.mean_context)
                for c, g in gains.items() if -g.point <= cfg.probe_max_regret}
        stale = [c for c, age in ages.items() if age >= cfg.stale_after]
        return max(stale, key=ages.get) if stale else None

    def _emit(self, w: int, choice: float, reason: str, predicted: dict) -> Decision:
        self._decided[w] = choice
        self._decided.pop(w - 3, None)
        self._probe_windows.discard(w - 3)
        if reason == "probe":
            self._probe_windows.add(w)
        if self._last_choice is not None and choice != self._last_choice:
            self._switches += 1
        self._last_choice = choice
        self._reasons[reason] += 1
        return Decision(choice, reason, predicted)

    def observe(self, r: RoundResult) -> None:
        if r.t_decide_s > 0:
            self._decide_s += self._decide_alpha * (r.t_decide_s - self._decide_s)
        w = r.round_index
        prev = self._decided.get(w - 1)  # window w verified drafts made under window w-1's budget
        if prev is None or w < self.config.warmup or r.batch_size <= 0 or r.drafted_tokens <= 0:
            return
        if is_dense(prev) or not self.tau.tracks(float(prev)):
            return
        s = float(prev)
        tau = 1.0 + self.k * r.accepted_tokens / r.drafted_tokens
        self.tau.update(s, r.kv_tokens / r.batch_size, tau, now=w, weight=r.drafted_tokens / (self.k * REF_REQUESTS))
        self._learned[budget_label(s)] += 1
        if (w - 1) in self._probe_windows:
            self._probes_learned += 1

    def stats(self) -> dict:
        n = sum(self._reasons.values())
        return {"decisions": n, "decisions_by_reason": dict(self._reasons), "switches": self._switches,
                "switch_rate": self._switches / max(1, n - 1), "probe_windows": self._reasons["probe"],
                "probe_windows_learned": self._probes_learned, "learned_windows_by_budget": dict(self._learned),
                "decide_s_ewma": self._decide_s, "num_min_budget": self.num_min_budget, "k": self.k}


__all__ = ["AnchoredConfig", "AnchoredWindowController", "REF_REQUESTS"]
