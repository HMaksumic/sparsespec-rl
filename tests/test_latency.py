import random

import pytest

from sparsespec_rl.controller import LatencyModel, LinearCost
from sparsespec_rl.types import DENSE, RoundResult


def test_fit_recovers_coefficients():
    true = LinearCost(1.2e-3, 2e-5, 4e-8)
    rows = [(b, kv, true(b, kv)) for b in (1, 8, 32, 128, 256) for kv in (1e3, 1e5, 5e5, 2e6)]
    fit = LinearCost.fit(rows)
    assert fit.intercept == pytest.approx(true.intercept, rel=1e-6)
    assert fit.per_request == pytest.approx(true.per_request, rel=1e-6)
    assert fit.per_kv_token == pytest.approx(true.per_kv_token, rel=1e-6)


def test_fit_is_non_negative():
    # True per-request cost is 0; noise would push ordinary least squares negative.
    rng = random.Random(0)
    rows = [(b, kv, (1e-3 + 4e-8 * kv) * (1 + rng.gauss(0, 0.05))) for b in range(1, 200, 7) for kv in (1e4, 3e5, 1e6)]
    fit = LinearCost.fit(rows)
    assert min(fit.intercept, fit.per_request, fit.per_kv_token) >= 0
    assert fit.per_kv_token == pytest.approx(4e-8, rel=0.1)


def test_online_correction_tracks_slower_hardware():
    base = LinearCost(1e-3, 0.0, 0.0)
    lm = LatencyModel(base, base, base, correction_halflife=5)
    for i in range(100):
        lm.observe(RoundResult(i, DENSE, 8, 1000, 8 * 7, t_dense_s=7 * 2e-3, dense_steps=7), k=6)
    assert lm.dense_step_time(8, 1000) == pytest.approx(2e-3, rel=1e-3)
    assert lm.verify_time(8, 1000) == pytest.approx(1e-3)  # other phases untouched


def test_from_results_requires_all_phases():
    with pytest.raises(ValueError, match="dense"):
        LatencyModel.from_results([RoundResult(0, 0.05, 4, 100, 8, t_draft_s=1e-3, t_verify_s=1e-3, draft_kv_tokens=100)], k=6)


def test_speculative_rounds_must_report_draft_kv():
    spec = RoundResult(0, 0.05, 4, 100, 8, t_draft_s=1e-3, t_verify_s=1e-3)  # draft_kv_tokens missing
    dense = RoundResult(1, DENSE, 4, 100, 28, t_dense_s=7e-3, dense_steps=7)
    with pytest.raises(ValueError, match="draft_kv_tokens"):
        LatencyModel.from_results([spec, dense], k=6)
