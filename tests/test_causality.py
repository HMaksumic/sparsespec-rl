"""The exactness invariant, as far as the controller is concerned: a decision may depend
only on rounds that have already finished."""

import random

import pytest

from sparsespec_rl.controller import AdaptiveConfig, AdaptiveController, CausalityError, CausalityGuard, FixedController
from sparsespec_rl.driver import run_rollout
from sparsespec_rl.sim import SimulatedEngine, sample_requests
from sparsespec_rl.types import DENSE, RoundResult, WorkloadState, is_dense


def _result(r, budget=0.05):
    return RoundResult(r, budget, 4, 1000, 8, t_draft_s=1e-3, t_verify_s=1e-3)


def test_guard_rejects_observing_an_undecided_round():
    g = CausalityGuard(FixedController(0.05))
    with pytest.raises(CausalityError):
        g.observe(_result(0))


def test_guard_rejects_redeciding_and_double_observing():
    g = CausalityGuard(FixedController(0.05))
    g.decide(WorkloadState(0, 4, 1000))
    g.observe(_result(0))
    with pytest.raises(CausalityError):
        g.observe(_result(0))
    with pytest.raises(CausalityError):
        g.decide(WorkloadState(0, 4, 1000))


def test_guard_rejects_budget_mismatch():
    g = CausalityGuard(FixedController(0.05))
    g.decide(WorkloadState(0, 4, 1000))
    with pytest.raises(CausalityError, match="ran with dense"):
        g.observe(_result(0, DENSE))


def test_guard_allows_late_observation_and_intervals():
    g = CausalityGuard(FixedController(0.05))
    g.decide(WorkloadState(0, 4, 1000), n_rounds=3)
    g.decide(WorkloadState(3, 4, 1000))  # rounds 0-2 not yet observed: allowed (less info)
    for r in range(4):
        g.observe(_result(r))


class _PerturbedEngine(SimulatedEngine):
    """Re-seeds every request's acceptance stream just before ``perturb_at`` runs."""

    def __init__(self, *a, perturb_at: int, **kw):
        super().__init__(*a, **kw)
        self.perturb_at = perturb_at

    def run_round(self, round_index):
        if round_index == self.perturb_at:
            for rid in self._rngs:
                self._rngs[rid] = random.Random(rid + 12345)
        return super().run_round(round_index)


@pytest.mark.parametrize("interval", [1, 4])
def test_decisions_up_to_r_ignore_round_r_outcome(model, exact_latency, exact_tau_prior, interval):
    # Long prompts + a big batch: KV-bound, so the controller speculates and round
    # outcomes are random (dense rounds would be deterministic).
    reqs = sample_requests(16, 4, seed=3, prompt_median=6000, max_output=1500)
    r = 40

    def decisions(engine):
        ctrl = AdaptiveController(exact_latency(), AdaptiveConfig(explore_every=4, stale_after=8, decision_interval=interval), exact_tau_prior)
        log = run_rollout(engine, ctrl, decision_interval=interval, charge_decide_s=5e-5)
        return log

    base = decisions(SimulatedEngine(reqs, model, max_concurrency=64, seed=1))
    pert = decisions(_PerturbedEngine(reqs, model, max_concurrency=64, seed=1, perturb_at=r))
    assert not is_dense(base.rounds[r].budget)
    # The perturbation really changes what happens from round r on...
    assert [x.committed_tokens for x in base.rounds[r:r + 20]] != [x.committed_tokens for x in pert.rounds[r:r + 20]]
    # ...but every decision made for rounds <= r is identical, down to the controller's
    # continuous latency predictions. Comparing budgets alone is too weak: a leaked
    # round rarely flips the argmin.
    before = lambda log: [(d.round_index, d.budget, dict(d.predicted)) for d in log.decisions if d.round_index <= r]
    assert before(base) == before(pert)
    after = lambda log: [dict(d.predicted) for d in log.decisions if d.round_index > r][:5]
    assert after(base) != after(pert)  # and the test can see a difference when there is one
