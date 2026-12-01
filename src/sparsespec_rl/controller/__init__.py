"""Budget controllers. Stdlib-only so they can be imported inside any engine process."""

from .adaptive import AdaptiveConfig, AdaptiveController
from .anchored import AnchoredConfig, AnchoredWindowController
from .budget import DEFAULT_NUM_MIN_BUDGET, draft_kv_tokens, retained_tokens, total_retained_tokens
from .base import CausalityError, CausalityGuard, Controller, FixedController, RotatingController, ShadowController
from .latency import LatencyModel, LinearCost
from .oracle import OracleController
from .tau import TauEstimator, TauPrior, alpha_from_tau, expected_tau

__all__ = [
    "AdaptiveConfig",
    "AdaptiveController",
    "AnchoredConfig",
    "AnchoredWindowController",
    "RotatingController",
    "ShadowController",
    "DEFAULT_NUM_MIN_BUDGET",
    "CausalityError",
    "CausalityGuard",
    "Controller",
    "FixedController",
    "LatencyModel",
    "LinearCost",
    "OracleController",
    "TauEstimator",
    "TauPrior",
    "alpha_from_tau",
    "draft_kv_tokens",
    "retained_tokens",
    "total_retained_tokens",
    "expected_tau",
]
