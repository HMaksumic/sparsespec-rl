"""sparsespec_rl.controller.window: fit, prediction, decisions, learning, causality."""

from __future__ import annotations

import math
import random

import pytest

from sparsespec_rl.controller.base import CausalityGuard
from sparsespec_rl.controller.window import WindowAdaptiveController, WindowModel, draft_kv, fit_window_model
from sparsespec_rl.types import RoundResult, WorkloadState

TRUE = [2.7e-3, 1.2e-5, 4.3e-8, 6.3e-9]  # the fit on adapter_smoke B64_rotate_dapo (2026-11-27)
ALPHA = {0.03: 0.75, 0.05: 0.76, 0.10: 0.80}


def _iter_time(b, dkv, m):
    return TRUE[0] + TRUE[1] * b + TRUE[2] * dkv + TRUE[3] * m


def _synthetic_iterations(seed=0, windows=400, w=8):
    rng = random.Random(seed)
    rows, budgets = [], list(ALPHA)
    for win in range(windows):
        s = budgets[(win // 4) % 3]
        b = rng.randint(16, 256)
        ctx = rng.randint(500, 12000)
        dkv = draft_kv(s, [ctx] * b, 6, 8, 128)
        for i in range(w):
            rows.append({"kind": "iteration", "run": "r", "window": win, "iteration": win * w + i, "budget": s,
                         "batch_size": b, "kv_tokens": b * ctx, "draft_kv_tokens": dkv,
                         "wall_s": _iter_time(b, dkv, b * ctx) * (1 + rng.gauss(0, 0.02)),
                         "drafted_tokens": 6 * b // 8, "accepted_tokens": round(ALPHA[s] * 6 * b // 8)})
    return rows


def test_fit_recovers_the_time_model_and_acceptance():
    m = fit_window_model(_synthetic_iterations())
    for got, want in zip(m.coef, TRUE):
        assert got == pytest.approx(want, rel=0.15)
    assert m.alpha["s=0.03"] == pytest.approx(0.75, abs=0.01) and m.alpha["s=0.1"] == pytest.approx(0.80, abs=0.01)
    assert m.meta["windows"] > 0 and m.meta["rmse_s"] < 0.05 * m.meta["mean_iter_s"]


def test_switch_windows_are_not_fitted():
    rows = _synthetic_iterations(windows=40)
    m_all = fit_window_model(rows, skip_after_switch=0)
    m = fit_window_model(rows, skip_after_switch=1)
    assert m.meta["windows"] < m_all.meta["windows"]  # 1 of every 4 windows dropped


def _model():
    return WindowModel(coef=list(TRUE), alpha={f"s={s:g}": a for s, a in ALPHA.items()})


def _state(b, ctx, r=0):
    return WorkloadState(round_index=r, batch_size=b, kv_tokens=b * ctx, contexts=(ctx,) * b)


def _best_true(b, ctx):
    def thr(s):
        return (1 + 6 * ALPHA[s]) / _iter_time(b, draft_kv(s, [ctx] * b, 6, 8, 128), b * ctx)
    return max(ALPHA, key=thr)


@pytest.mark.parametrize("b,ctx", [(64, 2000), (64, 8000), (256, 3000), (32, 14000)])
def test_exploit_picks_the_best_budget_under_the_model(b, ctx):
    c = WindowAdaptiveController(_model(), list(ALPHA), explore_every=0)
    d = c.decide(_state(b, ctx))
    assert d.budget == _best_true(b, ctx) and d.reason == "exploit"
    assert set(d.predicted) == {"s=0.03", "s=0.05", "s=0.1"}


def test_best_budget_shifts_with_context_length():
    # what makes adaptation worth having: short contexts favour a larger s (the floor makes small s
    # cost the same), long contexts a smaller one
    assert _best_true(64, 2000) == 0.10 and _best_true(64, 8000) == 0.03


def test_exploration_tries_a_near_alternative_periodically():
    c = WindowAdaptiveController(_model(), list(ALPHA), explore_every=4, explore_max_regret=0.5)
    reasons = [c.decide(_state(64, 8000, r)).reason for r in range(8)]
    assert reasons.count("explore") == 2


def test_learns_acceptance_online_and_skips_the_window_after_a_switch():
    c = WindowAdaptiveController(_model(), list(ALPHA), explore_every=0, alpha_halflife=4)
    def win(r, s, acc):
        return RoundResult(round_index=r, budget=s, batch_size=64, kv_tokens=64 * 4000, committed_tokens=400,
                           t_verify_s=0.04, drafted_tokens=480, accepted_tokens=int(acc * 480), draft_kv_tokens=20000)
    c.observe(win(0, 0.05, 0.10))  # first window at 0.05: ignored
    assert c.alpha(0.05) == pytest.approx(0.76, abs=1e-9)
    for r in range(1, 40):
        c.observe(win(r, 0.05, 0.10))
    assert c.alpha(0.05) < 0.3 and c.alpha(0.03) == pytest.approx(0.75)  # learned 0.05's collapse only


def test_decisions_go_through_the_causality_guard():
    g = CausalityGuard(WindowAdaptiveController(_model(), list(ALPHA)))
    d = g.decide(_state(64, 4000, 0))
    g.observe(RoundResult(round_index=0, budget=d.budget, batch_size=64, kv_tokens=256000, committed_tokens=1,
                          t_verify_s=0.03, drafted_tokens=10, accepted_tokens=7, draft_kv_tokens=1000))
    assert g.decide(_state(64, 4000, 1)).budget in ALPHA


def test_model_roundtrips_through_json(tmp_path):
    m = _model()
    m.save(tmp_path / "m.json")
    assert WindowModel.load(tmp_path / "m.json").coef == m.coef
    assert math.isfinite(WindowAdaptiveController(WindowModel.load(tmp_path / "m.json"), [0.05]).predict(0.05, _state(8, 100)))
