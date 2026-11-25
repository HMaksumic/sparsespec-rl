import pytest

from sparsespec_rl.controller import TauEstimator, TauPrior, alpha_from_tau, expected_tau


def test_expected_tau_bounds_and_inverse():
    assert expected_tau(0.0, 6) == 1.0 and expected_tau(1.0, 6) == 7.0
    for a in (0.1, 0.5, 0.8, 0.95):
        assert alpha_from_tau(expected_tau(a, 6), 6) == pytest.approx(a, abs=1e-8)


def test_no_data_returns_prior():
    est = TauEstimator((0.05, 0.1), 6, prior=lambda s, c: 2.0 + 10 * s)
    assert est.estimate(0.05, 1000, now=0) == pytest.approx(2.5)


def test_converges_to_observations():
    est = TauEstimator((0.05,), 6, prior=lambda s, c: 2.0, prior_weight=5, halflife=1e9)
    for t in range(500):
        est.update(0.05, 1000, 4.0, now=t)
    assert est.estimate(0.05, 1000, now=500) == pytest.approx(4.0, abs=0.05)


def test_drift_transfers_to_unvisited_bins():
    # Observed only at context ~1K, 20% worse than the prior. A 16K-context estimate
    # should also move down, via the per-budget drift ratio.
    est = TauEstimator((0.05,), 6, prior=lambda s, c: 5.0, prior_weight=5, halflife=1e9)
    for t in range(300):
        est.update(0.05, 1000, 4.0, now=t)
    assert est.estimate(0.05, 16000, now=300) == pytest.approx(4.0, abs=0.1)


def test_isotonic_in_budget():
    est = TauEstimator((0.03, 0.05, 0.1), 6, prior=lambda s, c: 3.0, prior_weight=1, halflife=1e9)
    for t in range(50):
        est.update(0.05, 1000, 5.0, now=t)
        est.update(0.1, 1000, 4.0, now=t)
    e = est.estimates(1000, now=50)
    assert e[0.03] <= e[0.05] <= e[0.1]


def test_decay_returns_toward_prior():
    est = TauEstimator((0.05,), 6, prior=lambda s, c: 2.0, prior_weight=5, halflife=10)
    for t in range(100):
        est.update(0.05, 1000, 6.0, now=t)
    fresh = est.estimate(0.05, 1000, now=100)
    stale = est.estimate(0.05, 1000, now=10_000)
    assert fresh > 5.5 and stale == pytest.approx(2.0, abs=0.01)


def test_prior_table_nearest_bin_fallback():
    p = TauPrior({(0.05, 20): 4.0, (0.05, 26): 5.0}, default=1.5)
    assert p(0.05, 2 ** 13) == 5.0  # bin 26 exactly (2 bins/octave)
    assert p(0.05, 2 ** 10.2) == 4.0  # nearest known bin is 20
    assert p(0.2, 1000) == 1.5
