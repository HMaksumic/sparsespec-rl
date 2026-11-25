"""The per-request budget floor, mirroring SparseSpec's PillarCachePtr.get_select_metadata:
token_budget = min(L, max(num_min_budget, ceil(L * budget_ratio)))."""

import math

import pytest

from sparsespec_rl.controller import (
    AdaptiveConfig,
    AdaptiveController,
    draft_kv_tokens,
    retained_tokens,
    total_retained_tokens,
)
from sparsespec_rl.sim import ModelOracle, SimulatedEngine, sample_requests
from sparsespec_rl.types import WorkloadState


def _sparsespec(L, s, m):  # verbatim logic from pillar.py:66-81
    token_budget = max(m, math.ceil(L * s))
    return min(token_budget, L)


@pytest.mark.parametrize("s", [0.03, 0.05, 0.10, 0.20])
@pytest.mark.parametrize("m", [128, 192])
def test_matches_sparsespec_formula(s, m):
    for L in [1, 50, 127, 128, 129, 640, 2559, 2560, 2561, 4267, 8192, 16384, 31_000]:
        assert retained_tokens(s, L, m) == _sparsespec(L, s, m)


def test_floor_and_cap():
    assert retained_tokens(0.05, 100) == 100  # never more than the context
    assert retained_tokens(0.05, 1000) == 128  # floor binds: 0.05 * 1000 = 50
    assert retained_tokens(0.03, 2000) == retained_tokens(0.05, 2000) == 128  # budgets collapse
    assert retained_tokens(0.05, 8192) == math.ceil(8192 * 0.05)  # floor inactive
    assert retained_tokens(0.05, 0) == 0


def test_floor_is_per_request_not_on_the_batch_total():
    # One long and many short requests: the floor on each short one matters.
    ctxs = (16_000,) + (500,) * 63
    st = WorkloadState(0, len(ctxs), sum(ctxs), ctxs)
    exact = draft_kv_tokens(0.05, st)
    assert exact == 800 + 63 * 128
    assert exact != max(len(ctxs) * 128, math.ceil(0.05 * sum(ctxs)))
    # Without contexts the controller falls back to the equal-length approximation.
    approx = draft_kv_tokens(0.05, WorkloadState(0, st.batch_size, st.kv_tokens))
    assert approx == 64 * retained_tokens(0.05, round(st.mean_context))


def test_controller_sees_identical_draft_cost_when_floor_binds(exact_latency):
    c = AdaptiveController(exact_latency(), AdaptiveConfig(explore_every=0), lambda s, ctx: 3.0)
    st = WorkloadState(0, 32, 32 * 1000, (1000,) * 32)  # 0.03 and 0.05 both hit the 128 floor
    lm = c.latency
    d03, d05 = draft_kv_tokens(0.03, st), draft_kv_tokens(0.05, st)
    assert d03 == d05 == 32 * 128
    assert lm.draft_step_time(32, d03, 0.03) == lm.draft_step_time(32, d05, 0.05)


def test_simulator_reports_floored_draft_kv(model):
    reqs = sample_requests(4, 4, seed=0, prompt_median=300, max_output=600)
    eng = SimulatedEngine(reqs, model, max_concurrency=16, seed=0)
    st = eng.state(0)
    assert st.contexts is not None and sum(st.contexts) == st.kv_tokens
    eng.set_budget(0.05)
    r = eng.run_round(0)
    assert r.draft_kv_tokens == total_retained_tokens(0.05, st.contexts, model.num_min_budget)
    assert r.draft_kv_tokens > 0.05 * st.kv_tokens  # short contexts: floor dominates


def test_synthetic_acceptance_depends_on_retained_tokens(model):
    # Same retained count => same acceptance, regardless of s.
    assert model.acceptance(0.03, 1000) == model.acceptance(0.05, 1000)
    assert model.acceptance(0.20, 8000) > model.acceptance(0.03, 8000)


def test_model_oracle_uses_per_request_contexts(model):
    ctxs = (16_000,) + (500,) * 63
    with_ctx = WorkloadState(0, 64, sum(ctxs), ctxs)
    without = WorkloadState(0, 64, sum(ctxs))
    o = ModelOracle(model, (0.05,))
    assert o.latency(0.05, with_ctx) != o.latency(0.05, without)
