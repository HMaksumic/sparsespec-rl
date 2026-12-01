"""Controller v2: holds the default, promotes only a clear gain, credits acceptance one window late."""

from __future__ import annotations

from sparsespec_rl.controller.anchored import AnchoredConfig, AnchoredWindowController
from sparsespec_rl.controller.base import CausalityGuard
from sparsespec_rl.controller.window import WindowModel
from sparsespec_rl.types import RoundResult, WorkloadState

COEF = [2.7e-3, 1.2e-5, 4.3e-8, 6.3e-9]  # the window-model fit used in test_window_controller.py


def _run(alpha: dict, acceptance: dict, windows: int, ctx: int, b: int = 256, **cfg):
    """Drive the controller through the causality guard; each window's acceptance follows the budget
    of the window before it, as SparseSpec's async cycle does."""
    ctl = AnchoredWindowController(WindowModel(coef=list(COEF), alpha=alpha), AnchoredConfig(probe_every=0, **cfg),
                                   num_min_budget=192)
    guard, decisions, prev = CausalityGuard(ctl), [], None
    for w in range(windows):
        d = guard.decide(WorkloadState(round_index=w, batch_size=b, kv_tokens=b * ctx, contexts=(ctx,) * b))
        acc = acceptance[prev if prev is not None else d.budget]
        guard.observe(RoundResult(round_index=w, budget=d.budget, batch_size=b, kv_tokens=b * ctx,
                                  committed_tokens=5 * b, t_verify_s=0.08, drafted_tokens=6 * b,
                                  accepted_tokens=round(acc * 6 * b), draft_kv_tokens=1))
        decisions.append(d)
        prev = d.budget
    return ctl, decisions


def test_holds_the_default_when_the_gain_is_small():
    # 3K contexts under the 192-token floor: both budgets read the same KV and 0.03 accepts less
    ctl, decisions = _run({"s=0.03": 0.755, "s=0.05": 0.78}, {0.03: 0.755, 0.05: 0.78}, windows=200, ctx=3000)
    assert {d.budget for d in decisions} == {0.05} and ctl.stats()["switches"] == 0


def test_promotes_a_clear_gain_only_after_confirm_windows():
    # equal acceptance at 8K contexts: 0.03 reads 160 fewer KV tokens per request, ~6% faster per iteration
    _, decisions = _run({"s=0.03": 0.78, "s=0.05": 0.78}, {0.03: 0.78, 0.05: 0.78}, windows=8, ctx=8000,
                        tau_unit_sd=0.02)
    assert [d.budget for d in decisions] == [0.05] * 3 + [0.03] * 5


def test_credits_acceptance_to_the_previous_windows_budget():
    ctl, _ = _run({"s=0.03": 0.755, "s=0.05": 0.78}, {0.05: 0.78}, windows=2, ctx=3000, warmup=0)
    assert ctl.stats()["learned_windows_by_budget"] == {"s=0.05": 1}  # window 0 has no previous window
