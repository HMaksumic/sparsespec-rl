import pytest

from sparsespec_rl.controller import LatencyModel, LinearCost, expected_tau
from sparsespec_rl.sim import SyntheticModel


@pytest.fixture
def model() -> SyntheticModel:
    return SyntheticModel()


@pytest.fixture
def exact_latency(model):
    """A LatencyModel that matches the synthetic model's true timings exactly."""

    def make() -> LatencyModel:
        m = model
        return LatencyModel(
            LinearCost(m.weights_s + m.draft_overhead_s, m.per_request_s, m.per_kv_token_s),
            LinearCost(m.weights_s + m.verify_overhead_s, m.verify_per_request_s, m.per_kv_token_s),
            LinearCost(m.weights_s, m.per_request_s, m.per_kv_token_s),
        )

    return make


@pytest.fixture
def exact_tau_prior(model):
    return lambda s, ctx: expected_tau(model.acceptance(s, ctx), model.k)
