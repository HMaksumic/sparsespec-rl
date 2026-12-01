"""Per-iteration instrumentation and budget control for SparseSpec's SpecScheduler.

SparseSpec (5c9616c) does not run synchronous rounds. Its scheduler staggers requests
across the k+1 phases of a cycle, so every forward pass ("iteration") mixes drafting
requests, verifying requests and (with --async_cpu) stalled ones. Two consequences:

* A request's sparse budget for its next draft cycle is fixed when that request is
  verified: ``SpecScheduler.verify_outputs`` calls
  ``kv_cache_ptr.get_select_metadata(**self.spec_cache_args)``, which reads
  ``budget_ratio`` (pillar.py:66-73). Writing ``spec_cache_args["budget_ratio"]`` before
  ``update_requests`` therefore switches each request at its next verification
  boundary. GPU buffers are sized by fixed maxima, not by ``s``, so no CUDA graph is
  re-captured; the switch itself costs nothing beyond the decision.
* Draft and verify run in the same fused forward pass, so their times can't be
  measured separately. We log the fused iteration time and the per-iteration mix
  (drafting requests, their KV read, verifying requests) for the latency fit.

Causality: the budget written before iteration i's ``update_requests`` is decided from
iterations < i only (completed windows go through ``CausalityGuard.observe``), and it
only affects draft cycles that start after iteration i's verifications. The acceptance
rule (SparseSpec's RejectionSampler) is never touched.

Overhead: the hook's own host time is logged per iteration (``t_snapshot_s``,
``t_decide_s``, ``t_observe_s``, ``t_hook_s``). With --async_cpu the host runs one
iteration ahead of the GPU, so that time is hidden only while the host has slack, which
``sync_wait_s`` measures (see :func:`install_sync_timer`). ``impl="legacy"`` keeps the
original six-pass snapshot, so the old and new hooks can be compared in one job.

:func:`install` monkeypatches the class in place; nothing in the SparseSpec checkout
changes. It is used by ``scripts/engaging/ssrl_run.py``.
"""

from __future__ import annotations

import importlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from .controller.base import CausalityGuard, Controller
from .types import DENSE, Budget, RoundResult, WorkloadState, budget_label, is_dense

IMPLS = ("fast", "legacy")

_ns = time.perf_counter_ns


class IterationStats(NamedTuple):
    """One SparseSpec iteration: the state when it was scheduled and what it produced.

    A NamedTuple because one is built every iteration on the host's critical path."""

    iteration: int
    window: int
    budget: Budget  # budget_ratio in force for verifications in this iteration
    batch_size: int  # active requests (B)
    kv_tokens: int  # sum of len_kv_cache over active requests (M)
    n_draft: int
    n_verify: int  # requests whose verification is processed in this update_requests
    n_normal: int  # prefill / plain decode
    draft_kv_tokens: int  # sum of len_loading_indices over drafting requests
    verify_kv_tokens: int  # sum of len_kv_cache over verifying requests (pillar's verify buffer holds 256K)
    drafted_tokens: int  # speculative tokens verified in this iteration
    accepted_tokens: int  # of those, accepted
    committed_tokens: int  # tokens committed by verification (accepted + bonus/recovered)
    wall_s: float  # time since the previous iteration's update_requests (fused fwd + host)
    t_decide_s: float
    # Host time spent in the hook (already part of wall_s) and blocked waiting on the GPU.
    t_snapshot_s: float = 0.0
    t_observe_s: float = 0.0  # closing a window: the controller's observe, refits included
    t_hook_s: float = 0.0
    sync_wait_s: float = 0.0


class _Snapshot(NamedTuple):
    """The pre-iteration state; the same fields, in order, as IterationStats.batch_size..verify_kv_tokens."""

    batch_size: int
    kv_tokens: int
    n_draft: int
    n_verify: int
    n_normal: int
    draft_kv_tokens: int
    verify_kv_tokens: int


@dataclass(slots=True)
class _Window:
    """Running totals for the decision window being executed."""

    index: int
    batch_size: int  # at the window's first iteration
    kv_tokens: int
    first_budget: Budget | None
    other_budget: Budget | None = None  # the first budget seen that differs from the decision
    iterations: int = 0
    committed: int = 0
    drafted: int = 0
    accepted: int = 0
    wall_s: float = 0.0
    draft_kv: int = 0
    decide_s: float = 0.0


# ---- host/GPU slack ---------------------------------------------------------------------
class SyncTimer:
    """Process-wide total of host time blocked in SparseSpec's ``stream_forward.synchronize()``."""

    def __init__(self) -> None:
        self.wait_ns = 0
        self.calls = 0
        self.status = "not installed"


SYNC = SyncTimer()


def install_sync_timer(module: Any = None) -> str:
    """Time every ``synchronize()`` on SparseSpec's forward stream; return a status for the run metadata.

    The stream is a module global created at import (scheduler.py:24), so shadowing the bound
    method on that one object is enough. A failure only disables the measurement.
    """
    if SYNC.status == "installed":
        return SYNC.status
    try:
        module = module or importlib.import_module("serve.scheduler.scheduler")
        stream = module.stream_forward
        synchronize = stream.synchronize

        def timed_synchronize(*args, **kwargs):
            t0 = _ns()
            try:
                return synchronize(*args, **kwargs)
            finally:
                SYNC.wait_ns += _ns() - t0
                SYNC.calls += 1

        stream.synchronize = timed_synchronize
        SYNC.status = "installed"
    except Exception as e:  # noqa: BLE001 - a run must never fail over a measurement
        SYNC.status = f"unavailable: {type(e).__name__}: {e}"
    return SYNC.status


# ---- the speculative hook ---------------------------------------------------------------
def _status(req) -> str:
    s = getattr(req, "status", None)
    return getattr(s, "name", str(s))


def _status_members(status) -> tuple:
    """DRAFT, VERIFY, STALL and NORMAL of ``status``'s enum, so the hot loop can test identity."""
    return tuple(getattr(type(status), name, None) for name in ("DRAFT", "VERIFY", "STALL", "NORMAL"))


class SpecSchedulerHook:
    """State shared by the patched methods of one SpecScheduler instance."""

    def __init__(self, controller: Controller, window: int = 8, log_path: str | Path | None = None,
                 clock: Callable[[], float] = time.perf_counter, impl: str = "fast"):
        if window < 1:
            raise ValueError("window must be >= 1")
        if impl not in IMPLS:
            raise ValueError(f"impl must be one of {IMPLS}, got {impl!r}")
        self.guard = CausalityGuard(controller)
        self.window = window
        self.log_path = Path(log_path) if log_path else None
        self.clock = clock
        self.impl = impl
        self.iterations: list[IterationStats] = []
        self.windows: list[RoundResult] = []
        self.decisions: list[dict[str, Any]] = []
        self._iter = 0
        self._t_prev: float | None = None
        self._decided: dict[int, float] = {}
        self._members: tuple | None = None
        self._open: _Window | None = None
        self._sync_seen = SYNC.wait_ns
        self._acc = [0, 0, 0]  # drafted, accepted, committed in the current iteration
        # set by before_update, used by after_update
        self._snap = _Snapshot(0, 0, 0, 0, 0, 0, 0)
        self._decide_ns = self._snapshot_ns = self._before_ns = 0

    # -- snapshots ------------------------------------------------------------------------
    def _snapshot(self, sched, contexts: list[int] | None) -> _Snapshot:
        """One pass over the active requests, appending their contexts to ``contexts`` if given."""
        if self.impl == "legacy":
            return self._legacy_snapshot(sched, contexts)
        requests = sched.active_requests
        if self._members is None and requests:
            self._members = _status_members(next(iter(requests)).status)
        draft, verify, stall, normal = self._members or (None,) * 4
        verifying = stall if getattr(sched, "async_on", False) else verify
        b = m = n_draft = n_verify = n_normal = draft_kv = verify_kv = 0
        for r in requests:
            length = r.len_kv_cache
            status = r.status
            b += 1
            m += length
            if contexts is not None:
                contexts.append(length)
            if status is draft:
                n_draft += 1
                draft_kv += getattr(r.kv_cache_ptr, "len_loading_indices", 0) or 0
            elif status is verifying:
                n_verify += 1
                verify_kv += length
            elif status is normal:
                n_normal += 1
        return _Snapshot(b, int(m), n_draft, n_verify, n_normal, int(draft_kv), int(verify_kv))

    @staticmethod
    def _legacy_snapshot(sched, contexts: list[int] | None) -> _Snapshot:
        """The original hook's snapshot (six passes), kept for overhead comparisons."""
        reqs = list(sched.active_requests)
        lengths = tuple(int(r.len_kv_cache) for r in reqs)
        if contexts is not None:
            contexts.extend(lengths)
        verifying = "STALL" if getattr(sched, "async_on", False) else "VERIFY"
        return _Snapshot(
            len(reqs),
            sum(lengths),
            sum(1 for r in reqs if _status(r) == "DRAFT"),
            sum(1 for r in reqs if _status(r) == verifying),
            sum(1 for r in reqs if _status(r) == "NORMAL"),
            sum(int(getattr(r.kv_cache_ptr, "len_loading_indices", 0) or 0) for r in reqs if _status(r) == "DRAFT"),
            sum(int(r.len_kv_cache) for r in reqs if _status(r) == verifying),
        )

    # -- called from the patched scheduler -------------------------------------------
    def before_update(self, sched) -> None:
        """Snapshot the pre-iteration state; at a window start, decide and apply the budget."""
        t_in = _ns()
        starts_window = self._iter % self.window == 0
        contexts: list[int] | None = [] if starts_window else None
        self._snap = self._snapshot(sched, contexts)
        self._snapshot_ns = _ns() - t_in
        self._decide_ns = self._decide(sched, contexts) if starts_window else 0
        self._acc[:] = (0, 0, 0)
        self._before_ns = _ns() - t_in

    def _decide(self, sched, contexts: list[int]) -> int:
        w = self._iter // self.window
        state = WorkloadState(round_index=w, batch_size=self._snap.batch_size, kv_tokens=self._snap.kv_tokens,
                              contexts=tuple(contexts))
        t0 = _ns()
        d = self.guard.decide(state)
        decide_ns = _ns() - t0
        if is_dense(d.budget):
            raise NotImplementedError("dense fallback is not wired into SparseSpec yet")
        budget = float(d.budget)
        self._decided[w] = budget
        sched.spec_cache_args["budget_ratio"] = budget
        self.decisions.append({"window": w, "iteration": self._iter, "batch_size": state.batch_size,
                               "kv_tokens": state.kv_tokens, "budget": budget_label(budget), "reason": d.reason,
                               "predicted": dict(d.predicted), "t_decide_s": decide_ns / 1e9})
        return decide_ns

    def on_verified(self, num_total_spec_tokens: int, num_acc_spec_tokens: int, num_acc_tokens: int) -> None:
        acc = self._acc
        acc[0] += int(num_total_spec_tokens)
        acc[1] += int(num_acc_spec_tokens)
        acc[2] += int(num_acc_tokens)

    def after_update(self, sched) -> None:
        t_in = _ns()
        now = self.clock()
        wall = 0.0 if self._t_prev is None else now - self._t_prev
        self._t_prev = now
        sync_ns, self._sync_seen = SYNC.wait_ns - self._sync_seen, SYNC.wait_ns
        ran = sched.spec_cache_args.get("budget_ratio")  # what verifications actually read, not what we meant
        ran = None if ran is None else float(ran)
        drafted, accepted, committed = self._acc
        it, w = self._iter, self._iter // self.window
        self._accumulate(w, ran, wall)
        self._iter += 1
        observe_ns = 0
        if self._iter % self.window == 0:
            t0 = _ns()
            self._close_window()
            observe_ns = _ns() - t0
        hook_ns = self._before_ns + (_ns() - t_in)
        self.iterations.append(IterationStats(
            it, w, ran, *self._snap, drafted, accepted, committed, wall, self._decide_ns / 1e9,
            t_snapshot_s=self._snapshot_ns / 1e9, t_observe_s=observe_ns / 1e9, t_hook_s=hook_ns / 1e9,
            sync_wait_s=sync_ns / 1e9))

    # -- windows -> controller ---------------------------------------------------------
    def _accumulate(self, w: int, ran: Budget | None, wall: float) -> None:
        win = self._open
        if win is None:
            win = self._open = _Window(w, self._snap.batch_size, self._snap.kv_tokens, ran)
        if win.other_budget is None and ran != self._decided[w]:
            win.other_budget = ran
        drafted, accepted, committed = self._acc
        win.iterations += 1
        win.committed += committed
        win.drafted += drafted
        win.accepted += accepted
        win.wall_s += wall
        win.draft_kv += self._snap.draft_kv_tokens
        win.decide_s += self._decide_ns / 1e9

    def _close_window(self) -> None:
        win, self._open = self._open, None
        if win is None:
            return
        # the guard checks this against the decision: any iteration that ran another budget surfaces
        ran = win.other_budget if win.other_budget is not None else win.first_budget
        result = RoundResult(
            round_index=win.index, budget=ran, batch_size=win.batch_size, kv_tokens=win.kv_tokens,
            committed_tokens=win.committed,
            t_verify_s=win.wall_s,  # draft and verify are fused: the whole window's time
            drafted_tokens=win.drafted, accepted_tokens=win.accepted,
            draft_kv_tokens=win.draft_kv // win.iterations, t_decide_s=win.decide_s,
        )
        self.guard.observe(result)
        self.windows.append(result)

    def finish(self, meta: dict | None = None) -> dict:
        self._close_window()  # a partial last window was decided, so it must be observed
        out = summarize(self.iterations)
        out.update(controller=self.guard.name, window=self.window, hook={"impl": self.impl, "sync_timer": SYNC.status})
        stats = getattr(self.guard.controller, "stats", None)
        if callable(stats):
            out["controller_stats"] = stats()
        if meta:
            out["meta"] = meta
        write_log(self.log_path, self.iterations, self.decisions, out)
        return out


def write_log(path: Path | None, iterations: list[IterationStats], decisions: list[dict], summary: dict) -> None:
    """JSONL: one row per iteration, then the decisions, then the summary (kind = iteration|decision|summary)."""
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for it in iterations:
            f.write(json.dumps({"kind": "iteration", **_jsonable(it._asdict())}) + "\n")
        for d in decisions:
            f.write(json.dumps({"kind": "decision", **d}) + "\n")
        f.write(json.dumps({"kind": "summary", **_jsonable(summary)}) + "\n")


# ---- dense runs -------------------------------------------------------------------------
class DenseIterationLogger:
    """Per-iteration log for dense runs (BaseScheduler), in the same format as the speculative hook.

    Dense iteration time as a function of (B, M) is what the controller compares speculation
    against when it considers falling back to AR. No controller is involved: dense runs have
    nothing to decide. A request commits one token in an iteration exactly when its KV has
    caught up with its tokens (BaseScheduler.update_requests then appends one token id).
    The walk over requests matches the speculative hook's ``impl``, so both pay the same.
    """

    def __init__(self, log_path: str | Path | None = None, clock: Callable[[], float] = time.perf_counter,
                 impl: str = "fast"):
        if impl not in IMPLS:
            raise ValueError(f"impl must be one of {IMPLS}, got {impl!r}")
        self.log_path = Path(log_path) if log_path else None
        self.clock = clock
        self.impl = impl
        self.iterations: list[IterationStats] = []
        self._iter = 0
        self._t_prev: float | None = None
        self._sync_seen = SYNC.wait_ns
        self._snap = (0, 0, 0)  # batch size, KV tokens, committing requests
        self._before_ns = 0

    def before_update(self, sched) -> None:
        t_in = _ns()
        if self.impl == "legacy":
            reqs = list(sched.active_requests)
            decoding = sum(1 for r in reqs if int(r.len_kv_cache) == len(r.token_ids))
            self._snap = (len(reqs), sum(int(r.len_kv_cache) for r in reqs), decoding)
        else:
            b = m = decoding = 0
            for r in sched.active_requests:
                length = r.len_kv_cache
                b += 1
                m += length
                if length == len(r.token_ids):
                    decoding += 1
            self._snap = (b, int(m), decoding)
        self._before_ns = _ns() - t_in

    def after_update(self) -> None:
        t_in = _ns()
        now = self.clock()
        wall = 0.0 if self._t_prev is None else now - self._t_prev
        self._t_prev = now
        sync_ns, self._sync_seen = SYNC.wait_ns - self._sync_seen, SYNC.wait_ns
        b, m, committed = self._snap
        self.iterations.append(IterationStats(
            iteration=self._iter, window=self._iter, budget=DENSE, batch_size=b, kv_tokens=m, n_draft=0,
            n_verify=0, n_normal=b, draft_kv_tokens=0, verify_kv_tokens=0, drafted_tokens=0, accepted_tokens=0,
            committed_tokens=committed, wall_s=wall, t_decide_s=0.0, t_snapshot_s=self._before_ns / 1e9,
            t_hook_s=(self._before_ns + _ns() - t_in) / 1e9, sync_wait_s=sync_ns / 1e9))
        self._iter += 1

    def finish(self, meta: dict | None = None) -> dict:
        out = summarize(self.iterations)
        out.update(controller="dense", window=1, hook={"impl": self.impl, "sync_timer": SYNC.status})
        if meta:
            out["meta"] = meta
        write_log(self.log_path, self.iterations, [], out)
        return out


def install_dense(base_scheduler_cls, log_path: str | Path | None = None, registry: list | None = None,
                  impl: str = "fast") -> None:
    """Patch BaseScheduler so dense runs log every iteration. Install only for kv_cache=full runs:
    SpecScheduler subclasses BaseScheduler, and its own hook is :func:`install`."""
    orig_init = base_scheduler_cls.__init__
    orig_update = base_scheduler_cls.update_requests

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        self._ssrl_dense = DenseIterationLogger(log_path=log_path, impl=impl)
        if registry is not None:
            registry.append(self._ssrl_dense)

    def update_requests(self, *a, **kw):
        log = getattr(self, "_ssrl_dense", None)
        if log:
            log.before_update(self)
        out = orig_update(self, *a, **kw)
        if log:
            log.after_update()
        return out

    base_scheduler_cls.__init__ = __init__
    base_scheduler_cls.update_requests = update_requests
    base_scheduler_cls._ssrl_dense_patched = True


def summarize(iterations: list[IterationStats]) -> dict:
    by_budget: dict[str, dict[str, float]] = {}
    for it in iterations:
        b = by_budget.setdefault(budget_label(it.budget) if it.budget is not None else "none",
                                 {"iterations": 0, "wall_s": 0.0, "committed": 0, "drafted": 0, "accepted": 0})
        b["iterations"] += 1
        b["wall_s"] += it.wall_s
        b["committed"] += it.committed_tokens
        b["drafted"] += it.drafted_tokens
        b["accepted"] += it.accepted_tokens
    for b in by_budget.values():
        b["acceptance_rate"] = b["accepted"] / b["drafted"] if b["drafted"] else None
        b["committed_tok_s"] = b["committed"] / b["wall_s"] if b["wall_s"] > 0 else None
    n = len(iterations)
    wall = sum(i.wall_s for i in iterations)
    committed = sum(i.committed_tokens for i in iterations)
    hook = sum(i.t_hook_s for i in iterations)
    sync_wait = sum(i.sync_wait_s for i in iterations)
    return {"iterations": n, "wall_s": wall, "committed_tokens": committed,
            "committed_tok_s": committed / wall if wall > 0 else None,
            "decide_s": sum(i.t_decide_s for i in iterations), "by_budget": by_budget,
            "overhead": {
                "hook_s": hook,
                "snapshot_s": sum(i.t_snapshot_s for i in iterations),
                "observe_s": sum(i.t_observe_s for i in iterations),
                "sync_wait_s": sync_wait,
                "hook_share": hook / wall if wall > 0 else None,
                "sync_wait_share": sync_wait / wall if wall > 0 else None,
                "hook_us_per_iteration": 1e6 * hook / n if n else None,
                "max_observe_ms": 1e3 * max((i.t_observe_s for i in iterations), default=0.0),
            }}


def install(spec_scheduler_cls, controller_factory: Callable[[], Controller], window: int = 8,
            log_path: str | Path | None = None, registry: list | None = None, impl: str = "fast") -> None:
    """Patch ``spec_scheduler_cls`` so every instance is controlled and instrumented.

    ``registry`` (if given) collects each instance's hook, so the caller can ``finish`` it.
    """
    orig_init = spec_scheduler_cls.__init__
    orig_update = spec_scheduler_cls.update_requests
    orig_log = spec_scheduler_cls.log_throughput_metrics

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        self._ssrl_hook = SpecSchedulerHook(controller_factory(), window=window, log_path=log_path, impl=impl)
        if registry is not None:
            registry.append(self._ssrl_hook)

    def update_requests(self, *a, **kw):
        self._ssrl_hook.before_update(self)
        out = orig_update(self, *a, **kw)
        self._ssrl_hook.after_update(self)
        return out

    def log_throughput_metrics(self, num_total_spec_tokens, num_acc_spec_tokens, num_acc_tokens):
        self._ssrl_hook.on_verified(num_total_spec_tokens, num_acc_spec_tokens, num_acc_tokens)
        return orig_log(self, num_total_spec_tokens, num_acc_spec_tokens, num_acc_tokens)

    spec_scheduler_cls.__init__ = __init__
    spec_scheduler_cls.update_requests = update_requests
    spec_scheduler_cls.log_throughput_metrics = log_throughput_metrics
    spec_scheduler_cls._ssrl_patched = True


def _jsonable(d: dict) -> dict:
    """NaN is not valid JSON."""
    return {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in d.items()}


__all__ = ["DENSE", "DenseIterationLogger", "IMPLS", "IterationStats", "SYNC", "SpecSchedulerHook", "SyncTimer",
           "install", "install_dense", "install_sync_timer", "summarize", "write_log"]
