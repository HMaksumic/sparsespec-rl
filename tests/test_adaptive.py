import pytest

from sparsespec_rl.controller import AdaptiveConfig, AdaptiveController, draft_kv_tokens
from sparsespec_rl.sim import ModelOracle
from sparsespec_rl.types import DENSE, RoundResult, WorkloadState, is_dense

BUDGETS = (0.03, 0.05, 0.10, 0.20)
STATES = [WorkloadState(0, b, b * ctx) for b in (4, 16, 64, 256) for ctx in (512, 2048, 8192)]


def _ctrl(exact_latency, prior, **kw):
    cfg = AdaptiveConfig(budgets=BUDGETS, explore_every=0, decide_overhead_s=0.0, **kw)
    return AdaptiveController(exact_latency(), cfg, prior)


def test_matches_model_oracle_when_calibrated(model, exact_latency, exact_tau_prior):
    oracle = ModelOracle(model, BUDGETS)
    for st in STATES:
        c = _ctrl(exact_latency, exact_tau_prior)  # fresh: no hysteresis from earlier states
        assert c.decide(st).budget == oracle.decide(st).budget, st


def test_regimes(model, exact_latency, exact_tau_prior):
    c = _ctrl(exact_latency, exact_tau_prior)
    assert is_dense(c.decide(WorkloadState(0, 4, 4 * 512)).budget)  # weight-bound: AR wins
    c = _ctrl(exact_latency, exact_tau_prior)
    assert not is_dense(c.decide(WorkloadState(0, 64, 64 * 8192)).budget)  # KV-bound: speculate


def test_no_fallback_never_dense(exact_latency, exact_tau_prior):
    c = _ctrl(exact_latency, exact_tau_prior, allow_dense=False)
    assert all(not is_dense(c.decide(st).budget) for st in STATES)
    assert DENSE not in c.options


def test_hysteresis_holds_near_ties(exact_latency):
    c = _ctrl(exact_latency, lambda s, ctx: 3.0, hysteresis=10.0)  # huge margin: never switch
    st = WorkloadState(0, 64, 64 * 4096)
    first = c.decide(st).budget
    for i in range(1, 20):
        d = c.decide(WorkloadState(i, 4, 4 * 256))
        assert d.budget == first


def test_exploration_probes_stale_options_within_regret(exact_latency, exact_tau_prior):
    cfg = AdaptiveConfig(budgets=BUDGETS, explore_every=2, stale_after=0, explore_max_regret=10.0, decide_overhead_s=0.0)
    c = AdaptiveController(exact_latency(), cfg, exact_tau_prior)
    st = WorkloadState(0, 64, 64 * 4096)
    reasons = [c.decide(WorkloadState(i, st.batch_size, st.kv_tokens)).reason for i in range(10)]
    assert reasons.count("explore") == 5


def test_exploration_respects_regret_bound(exact_latency, exact_tau_prior):
    cfg = AdaptiveConfig(budgets=BUDGETS, explore_every=1, stale_after=0, explore_max_regret=0.0, decide_overhead_s=0.0)
    c = AdaptiveController(exact_latency(), cfg, exact_tau_prior)
    assert all(c.decide(WorkloadState(i, 64, 64 * 4096)).reason != "explore" for i in range(10))


def test_learns_that_drafts_are_worse_than_prior(exact_latency):
    # Prior claims near-perfect drafts; reality is τ = 1.2. The controller should give up on speculation.
    c = _ctrl(exact_latency, lambda s, ctx: 6.5)
    st = WorkloadState(0, 64, 64 * 4096)
    assert not is_dense(c.decide(st).budget)
    for i in range(200):
        d = c.decide(WorkloadState(i, st.batch_size, st.kv_tokens))
        if is_dense(d.budget):
            break
        c.observe(RoundResult(i, d.budget, 64, st.kv_tokens, int(64 * 1.2), t_draft_s=0.03, t_verify_s=0.015,
                              draft_kv_tokens=draft_kv_tokens(float(d.budget), st)))
    assert is_dense(d.budget)


def test_switch_cost_discourages_switching(exact_latency, exact_tau_prior):
    st_big = WorkloadState(0, 64, 64 * 8192)
    st_small = WorkloadState(1, 4, 4 * 512)
    cheap = _ctrl(exact_latency, exact_tau_prior, hysteresis=0.0)
    cheap.decide(st_big)
    assert is_dense(cheap.decide(st_small).budget)
    pricey = _ctrl(exact_latency, exact_tau_prior, hysteresis=0.0, switch_overhead_s=1.0)
    first = pricey.decide(st_big).budget
    assert pricey.decide(st_small).budget == first


def test_config_validation():
    with pytest.raises(ValueError):
        AdaptiveConfig(budgets=(), allow_dense=False)
    with pytest.raises(ValueError):
        AdaptiveConfig(budgets=(0.05, 0.05))
