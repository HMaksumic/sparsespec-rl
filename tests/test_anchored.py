"""sparsespec_rl.controller.anchored: anchoring, promotion and reversion, lag-corrected learning, probes."""

from __future__ import annotations

import pytest

from sparsespec_rl.controller.anchored import AnchoredConfig, AnchoredWindowController
from sparsespec_rl.controller.base import CausalityGuard
from sparsespec_rl.controller.window import WindowModel
from sparsespec_rl.types import DENSE, RoundResult, WorkloadState

COEF = [2.7e-3, 1.2e-5, 4.3e-8, 6.3e-9]  # the window-model fit used in test_window_controller.py
ALPHA = {"s=0.03": 0.755, "s=0.05": 0.78}  # fixed-budget sweep

# FLOOR: 3K contexts under the paper's floor of 192 tokens, which both budgets read, so only acceptance
# separates them (0.03 is ~2.6% worse). LONG: 8K contexts at B = 256, where 0.03 reads 160 fewer tokens
# per request and the model predicts it ~6% faster per iteration.
FLOOR = {"b": 256, "ctx": 3000}
LONG = {"b": 256, "ctx": 8000}


def _controller(alpha=ALPHA, floor=None, **cfg):
    model = WindowModel(coef=list(COEF), alpha=dict(alpha))
    return AnchoredWindowController(model, AnchoredConfig(**cfg), num_min_budget=floor)


def _run(ctl, windows, acceptance, b, ctx, start=0):
    """Decide and observe ``windows`` windows. Each window's acceptance follows the previous window's
    budget, as with SparseSpec's async cycle."""
    guard, decisions, prev = CausalityGuard(ctl), [], None
    for w in range(start, start + windows):
        d = guard.decide(WorkloadState(round_index=w, batch_size=b, kv_tokens=b * ctx, contexts=(ctx,) * b))
        drafted = 6 * b
        acc = acceptance[prev if prev is not None else d.budget]
        guard.observe(RoundResult(round_index=w, budget=d.budget, batch_size=b, kv_tokens=b * ctx,
                                  committed_tokens=5 * b, t_verify_s=0.08, drafted_tokens=drafted,
                                  accepted_tokens=round(acc * drafted), draft_kv_tokens=10_000, t_decide_s=1e-4))
        decisions.append(d)
        prev = d.budget
    return decisions


@pytest.mark.parametrize("state", [FLOOR, {"b": 64, "ctx": 8000}])
def test_stays_on_the_default_when_no_gain_clears_the_margin(state):
    ctl = _controller(floor=192, probe_every=0)
    decisions = _run(ctl, 300, {0.03: 0.755, 0.05: 0.78}, **state)
    assert all(d.budget == 0.05 and d.reason == "default" for d in decisions)
    assert decisions[-1].predicted["gain_lb:s=0.03"] < 0.02


def test_promotes_after_confirm_windows():
    # equal acceptance, so the predicted gain is LONG's time saving, well above the margin
    ctl = _controller({"s=0.03": 0.78, "s=0.05": 0.78}, probe_every=0, confirm=4, tau_unit_sd=0.02)
    decisions = _run(ctl, 12, {0.03: 0.78, 0.05: 0.78}, **LONG)
    assert [d.reason for d in decisions[:4]] == ["confirming"] * 3 + ["promote"]
    assert [d.budget for d in decisions] == [0.05] * 3 + [0.03] * 9
    assert DENSE not in {d.budget for d in decisions}


def test_reverts_when_the_challenger_stops_paying_then_cools_down():
    ctl = _controller({"s=0.03": 0.78, "s=0.05": 0.78}, probe_every=0, confirm=2, cooldown=8, prior_weight=1.0,
                      tau_halflife=1e9, tau_unit_sd=0.02)
    assert _run(ctl, 4, {0.03: 0.78, 0.05: 0.78}, **LONG)[-1].budget == 0.03
    decisions = _run(ctl, 30, {0.03: 0.40, 0.05: 0.78}, start=4, **LONG)  # 0.03's acceptance collapses
    reasons = [d.reason for d in decisions]
    revert = reasons.index("revert")
    assert revert <= 2  # the collapse is credited one window late, then the bound drops at once
    assert all(d.budget == 0.05 for d in decisions[revert:])
    assert "promote" not in reasons[revert:revert + 8]


def test_acceptance_is_credited_to_the_previous_windows_budget():
    ctl = _controller(probe_every=0, warmup=0)
    _run(ctl, 1, {0.05: 0.78}, **FLOOR)
    assert ctl.stats()["learned_windows_by_budget"] == {}  # window 0 has no previous window
    _run(ctl, 1, {0.05: 0.78}, start=1, **FLOOR)
    assert ctl.stats()["learned_windows_by_budget"] == {"s=0.05": 1}


def test_probes_hold_the_challenger_and_every_probe_window_is_learned():
    # FLOOR: 0.03 is predicted ~2.6% worse, inside probe_max_regret, so it is probed but not promoted
    ctl = _controller(floor=192, probe_every=16, probe_len=3, stale_after=10, probe_max_regret=0.05, warmup=0)
    decisions = _run(ctl, 40, {0.03: 0.755, 0.05: 0.78}, **FLOOR)
    probes = [w for w, d in enumerate(decisions) if d.reason == "probe"]
    assert probes == [16, 17, 18, 32, 33, 34]
    assert all(decisions[w].budget == 0.03 for w in probes)
    assert decisions[19].budget == decisions[35].budget == 0.05
    stats = ctl.stats()
    assert stats["probe_windows"] == stats["probe_windows_learned"] == 6
    assert stats["switches"] == 4


@pytest.mark.parametrize("state, alpha", [({"b": 8, "ctx": 3000}, ALPHA),  # the tail: B < probe_min_batch
                                          (FLOOR, {"s=0.03": 0.40, "s=0.05": 0.78})])  # predicted far worse
def test_no_probes_in_the_tail_or_for_a_much_worse_challenger(state, alpha):
    ctl = _controller(alpha, floor=192, probe_every=4, stale_after=1)
    acceptance = {0.03: alpha["s=0.03"], 0.05: alpha["s=0.05"]}
    assert all(d.reason != "probe" for d in _run(ctl, 30, acceptance, **state))


def test_uses_the_runs_budget_floor_over_the_calibration_files():
    # Under the run's floor of 192 both budgets read 192 tokens at 3K contexts, so their predicted
    # latencies differ only by acceptance. The calibration file says 128, which would separate them.
    ctl = _controller(floor=192, probe_every=0)
    predicted = _run(ctl, 1, {0.05: 0.78}, **FLOOR)[0].predicted
    tau = {s: 1 + 6 * a for s, a in ALPHA.items()}
    assert predicted["s=0.03"] / predicted["s=0.05"] == pytest.approx(tau["s=0.05"] / tau["s=0.03"], rel=1e-9)
    assert ctl.stats()["num_min_budget"] == 192


def test_holds_on_an_empty_batch_and_works_without_per_request_contexts():
    ctl = _controller(probe_every=0)
    assert ctl.decide(WorkloadState(round_index=0, batch_size=64, kv_tokens=64 * 8000)).budget == 0.05
    assert ctl.decide(WorkloadState(round_index=1, batch_size=0, kv_tokens=0)).reason == "hold"


@pytest.mark.parametrize("kw", [{"default": 0.10}, {"budgets": (0.05, 0.05)}, {"budgets": ()},
                                {"stay_margin": 0.03}, {"confirm": 0}])
def test_rejects_invalid_configs(kw):
    with pytest.raises(ValueError):
        AnchoredConfig(**kw)
