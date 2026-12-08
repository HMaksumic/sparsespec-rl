"""Aggregate-window controller wiring for the resident SparseSpec API engine."""

from contextlib import contextmanager
from math import isfinite
from pathlib import Path

from ..controller.anchored import AnchoredConfig, AnchoredWindowController
from ..controller.window import WindowModel
from ..sparsespec_hook import install
from ..types import parse_budget


def window_controller_factory(path, *, budget=0.05, k=6, minimum=192, window=8):
    """Require calibration matching the native async cycle and selected KV floor."""
    model = WindowModel.load(path)
    if (model.k, model.cycle, model.window, model.num_min_budget) != (k, k + 2, window, minimum):
        raise ValueError("calibration must match draft length, async cycle, controller window and KV floor")
    budgets = tuple(sorted(parse_budget(label) for label in model.alpha))
    if len(budgets) < 2 or budget not in budgets:
        raise ValueError("calibration must cover at least two sparse budgets including --budget")
    if (len(model.coef) != 4 or not all(isfinite(c) for c in model.coef)
            or not all(isfinite(a) and 0 <= a <= 1 for a in model.alpha.values())):
        raise ValueError("invalid coefficients or acceptance rates in calibration")
    config = AnchoredConfig(budgets=budgets, default=budget)
    # Fresh policy per rollout batch, as in the original GRPO backend. No stale
    # acceptance evidence is carried across policy weight updates.
    return lambda: AnchoredWindowController(model, config)


@contextmanager
def window_control(scheduler_class, factory, *, window, log_path=None):
    """Scope the existing benchmark hook to this API call, restoring native methods.

    The shared API allows one engine per process and serializes generation. The
    hook changes budgets only before update_requests; rejection sampling and
    native async scheduling remain owned by SparseSpec.
    """
    names = ("__init__", "update_requests", "log_throughput_metrics", "_ssrl_patched")
    original = {name: scheduler_class.__dict__.get(name) for name in names}
    hooks = []
    try:
        install(scheduler_class, factory, window=window,
                log_path=Path(log_path) if log_path else None, registry=hooks)
        yield hooks
    finally:
        for name, value in original.items():
            if value is None:
                if name in scheduler_class.__dict__:
                    delattr(scheduler_class, name)
            else:
                setattr(scheduler_class, name, value)
