"""sparsespec_rl.sparsespec_hook against a fake SpecScheduler that uses budgets like SparseSpec does."""

from __future__ import annotations

import json
import time
from enum import Enum
from types import SimpleNamespace

import pytest

from sparsespec_rl import sparsespec_hook
from sparsespec_rl.controller.anchored import AnchoredWindowController
from sparsespec_rl.controller.base import CausalityError, FixedController, RotatingController, ShadowController
from sparsespec_rl.controller.window import WindowModel
from sparsespec_rl.sparsespec_hook import IMPLS, install, install_dense, install_sync_timer
from sparsespec_rl.types import DENSE


class Status(Enum):
    NORMAL = 0
    DRAFT = 1
    VERIFY = 2
    STALL = 3


class FakeSpecScheduler:
    """Mimics what the hook touches: spec_cache_args, active_requests, async_on, and
    verify_outputs -> log_throughput_metrics, with the budget read at verification."""

    K = 6

    def __init__(self, n_requests=4, ctx=1000, **kwargs):
        self.spec_cache_args = {"budget_ratio": 0.05, **kwargs}
        self.async_on = True
        self.active_requests = [
            SimpleNamespace(status=Status.DRAFT, len_kv_cache=ctx + 10 * i, phase=i % (self.K + 2),
                            kv_cache_ptr=SimpleNamespace(len_loading_indices=50), budget_used=[])
            for i in range(n_requests)
        ]

    def update_requests(self, *a, **kw):
        for r in self.active_requests:
            if r.status == Status.STALL:  # async: verified here, budget read now (pillar get_select_metadata)
                b = self.spec_cache_args["budget_ratio"]
                r.budget_used.append(b)
                r.kv_cache_ptr.len_loading_indices = max(128, int(r.len_kv_cache * b))
                self.log_throughput_metrics(self.K, 4, 5)
                r.len_kv_cache += 5
            r.phase = (r.phase + 1) % (self.K + 2)
            r.status = Status.STALL if r.phase == self.K + 1 else Status.VERIFY if r.phase == self.K else Status.DRAFT
        return []

    def log_throughput_metrics(self, num_total_spec_tokens, num_acc_spec_tokens, num_acc_tokens):
        self.logged = getattr(self, "logged", 0) + num_acc_tokens


def _patched(controller_factory, window=8, tmp_path=None):
    cls = type("Sched", (FakeSpecScheduler,), {})
    hooks = []
    install(cls, controller_factory, window=window, log_path=(tmp_path / "it.jsonl") if tmp_path else None,
            registry=hooks)
    return cls, hooks


def test_fixed_budget_is_applied_logged_and_summarized(tmp_path):
    cls, hooks = _patched(lambda: FixedController(0.10), tmp_path=tmp_path)
    s = cls()
    for _ in range(20):
        s.update_requests()
    out = hooks[0].finish({"run": "t"})
    assert s.spec_cache_args["budget_ratio"] == 0.10
    assert all(b == 0.10 for r in s.active_requests for b in r.budget_used)
    assert out["iterations"] == 20 and out["committed_tokens"] == s.logged  # original logger still called
    assert set(out["by_budget"]) == {"s=0.1"}
    rows = [json.loads(l) for l in (tmp_path / "it.jsonl").read_text().splitlines()]
    kinds = [r["kind"] for r in rows]
    assert kinds.count("iteration") == 20 and kinds.count("decision") == 3 and kinds[-1] == "summary"
    it = rows[0]
    assert it["batch_size"] == 4 and it["kv_tokens"] == 4 * 1000 + 60 and it["n_draft"] + it["n_verify"] <= 4
    assert len(hooks[0].windows) == 3  # 8 + 8 + partial 4, each decided and observed


def test_rotation_switches_at_window_boundaries_and_verifications_use_the_decided_budget():
    budgets = [0.03, 0.05, 0.10, 0.20]
    cls, hooks = _patched(lambda: RotatingController(budgets, period=1), window=8)
    s = cls(n_requests=8)
    for _ in range(64):
        s.update_requests()
    hook = hooks[0]
    by_iter = {it.iteration: it.budget for it in hook.iterations}
    assert [by_iter[i] for i in (0, 8, 16, 24, 32)] == [0.03, 0.05, 0.10, 0.20, 0.03]
    assert [d["budget"] for d in hook.decisions[:4]] == ["s=0.03", "s=0.05", "s=0.1", "s=0.2"]
    # every budget a request was verified with is one the controller had already decided
    assert {b for r in s.active_requests for b in r.budget_used} <= set(budgets)
    assert [w.budget for w in hook.windows[:4]] == budgets


def test_decisions_only_see_completed_iterations():
    seen = []

    class Spy(FixedController):
        def decide(self, state):
            seen.append((state.round_index, state.kv_tokens))
            return super().decide(state)

        def observe(self, result):
            seen.append(("obs", result.round_index))

    cls, hooks = _patched(lambda: Spy(0.05), window=4)
    s = cls()
    for _ in range(12):
        s.update_requests()
    order = [x for x in seen]
    # decide(w) always precedes observe(w), and observe(w) precedes decide(w+1)
    assert [o for o in order if o[0] == "obs"] == [("obs", 0), ("obs", 1), ("obs", 2)]
    assert order.index(("obs", 0)) < [i for i, o in enumerate(order) if o[0] == 1][0]


def test_a_budget_changed_behind_the_controllers_back_is_caught():
    cls, hooks = _patched(lambda: FixedController(0.05), window=2)
    s = cls()
    s.update_requests()
    s.spec_cache_args["budget_ratio"] = 0.20  # something else rewrote the budget mid-window
    with pytest.raises(CausalityError, match="ran with s=0.2"):
        s.update_requests()  # closes window 0: it ran 0.20 but 0.05 was decided


def test_dense_fallback_is_refused_until_implemented():
    cls, _ = _patched(lambda: FixedController(DENSE))
    with pytest.raises(NotImplementedError):
        cls().update_requests()


class FakeBaseScheduler:
    """Dense: every request whose KV caught up with its tokens appends one token per update."""

    def __init__(self, n=3):
        self.active_requests = [SimpleNamespace(len_kv_cache=10 + i, token_ids=list(range(10 + i)), status=Status.NORMAL)
                                for i in range(n)]
        self.active_requests[0].len_kv_cache = 5  # still prefilling: commits nothing

    def update_requests(self, *a, **kw):
        for r in self.active_requests:
            if r.len_kv_cache == len(r.token_ids):
                r.token_ids.append(0)
            r.len_kv_cache = len(r.token_ids) if r.len_kv_cache >= 10 else r.len_kv_cache + 5
        return []


def test_dense_logger_counts_committed_tokens_per_iteration(tmp_path):
    cls = type("Base", (FakeBaseScheduler,), {})
    hooks = []
    install_dense(cls, log_path=tmp_path / "d.jsonl", registry=hooks)
    s = cls()
    for _ in range(3):
        s.update_requests()
    its = hooks[0].iterations
    assert [i.committed_tokens for i in its] == [2, 3, 3]  # the prefilling request joins after one update
    assert all(i.budget == DENSE and i.n_draft == 0 for i in its) and its[0].batch_size == 3
    out = hooks[0].finish({"run": "d"})
    assert out["committed_tokens"] == 8 and set(out["by_budget"]) == {"dense"}
    assert json.loads((tmp_path / "d.jsonl").read_text().splitlines()[-1])["controller"] == "dense"


# ---- overhead accounting ----------------------------------------------------------------
def _measured(iterations):
    """Every field up to committed_tokens: what was measured, without wall time or hook timers."""
    return [it[:13] for it in iterations]


def test_fast_and_legacy_hooks_record_the_same_iterations_and_windows():
    runs = []
    for impl in IMPLS:
        cls = type("Sched", (FakeSpecScheduler,), {})
        hooks = []
        install(cls, lambda: RotatingController([0.03, 0.05, 0.10], period=2), registry=hooks, impl=impl)
        s = cls(n_requests=16)
        for _ in range(50):
            s.update_requests()
        hook = hooks[0]
        hook.finish()
        windows = [(w.round_index, w.budget, w.committed_tokens, w.accepted_tokens, w.draft_kv_tokens)
                   for w in hook.windows]
        runs.append((_measured(hook.iterations), windows))
    assert runs[0] == runs[1]


def test_dense_fast_and_legacy_loggers_record_the_same_iterations():
    runs = []
    for impl in IMPLS:
        cls = type("Base", (FakeBaseScheduler,), {})
        hooks = []
        install_dense(cls, registry=hooks, impl=impl)
        s = cls()
        for _ in range(3):
            s.update_requests()
        runs.append(_measured(hooks[0].iterations))
    assert runs[0] == runs[1]


def test_hook_time_is_recorded_per_iteration_and_summarized():
    cls, hooks = _patched(lambda: FixedController(0.05))
    s = cls()
    for _ in range(24):
        s.update_requests()
    out = hooks[0].finish()
    its = hooks[0].iterations
    assert all(i.t_hook_s >= i.t_snapshot_s > 0 for i in its)
    assert [i.iteration for i in its if i.t_observe_s > 0] == [7, 15, 23]  # each window closes once
    assert out["overhead"]["hook_s"] == pytest.approx(sum(i.t_hook_s for i in its))


def test_sync_timer_charges_each_wait_to_the_iteration_it_precedes(monkeypatch):
    class Stream:
        def synchronize(self):
            time.sleep(0.002)

    module = SimpleNamespace(stream_forward=Stream())
    monkeypatch.setattr(sparsespec_hook, "SYNC", sparsespec_hook.SyncTimer())
    assert install_sync_timer(module) == "installed"
    cls, hooks = _patched(lambda: FixedController(0.05))
    s = cls()
    for i in range(6):
        if i % 2:
            module.stream_forward.synchronize()  # the engine waiting for the previous forward pass
        s.update_requests()
    waits = [it.sync_wait_s for it in hooks[0].iterations]
    assert min(waits[1::2]) >= 0.0015 and max(waits[0::2]) == 0


def test_sync_timer_reports_a_failure_instead_of_raising(monkeypatch):
    monkeypatch.setattr(sparsespec_hook, "SYNC", sparsespec_hook.SyncTimer())
    assert install_sync_timer(SimpleNamespace()).startswith("unavailable")


def test_shadow_runs_its_fixed_budget_while_the_inner_controller_decides():
    cls, hooks = _patched(lambda: ShadowController(RotatingController([0.03, 0.10], period=1), 0.05))
    s = cls()
    for _ in range(24):
        s.update_requests()
    assert {b for r in s.active_requests for b in r.budget_used} == {0.05}
    assert {(d["budget"], d["reason"]) for d in hooks[0].decisions} == {("s=0.05", "shadow")}


def test_controller_stats_reach_the_summary():
    model = WindowModel(coef=[2.7e-3, 1.2e-5, 4.3e-8, 6.3e-9], alpha={"s=0.03": 0.755, "s=0.05": 0.78})
    cls, hooks = _patched(lambda: AnchoredWindowController(model))
    s = cls()
    for _ in range(64):
        s.update_requests()
    assert hooks[0].finish()["controller_stats"]["decisions_by_reason"] == {"default": 8}
