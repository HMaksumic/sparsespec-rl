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

Draft length. Every ``log_throughput_metrics`` call is also counted as a (drafted,
accepted) pair, so per-position acceptance can be measured at any ``--spec_stride``
(summary ``accept_hist``). An optional draft-length controller
(:mod:`sparsespec_rl.controller.draft_length`) runs in shadow mode: it decides a k at
every window start from the same pre-window state and learns from completed windows'
pairs, and its choices are only logged (``k_decision`` rows); the engine keeps its k.

:func:`install` monkeypatches the class in place; nothing in the SparseSpec checkout
changes. It is used by ``scripts/engaging/ssrl_run.py``.
"""

from __future__ import annotations

import importlib
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable

from .controller.base import CausalityGuard, Controller
from .types import DENSE, Budget, RoundResult, WorkloadState, budget_label, is_dense
from .results import json_compatible


@dataclass(frozen=True)
class IterationStats:
    """One SparseSpec iteration: the state when it was scheduled and what it produced."""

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
    # Host time spent in the hook (already part of wall_s), and host time blocked waiting on the GPU.
    t_snapshot_s: float = 0.0
    t_observe_s: float = 0.0  # closing a window: the controller's observe, refits included
    t_hook_s: float = 0.0
    sync_wait_s: float = 0.0


class SyncTimer:
    """Host time blocked in SparseSpec's ``stream_forward.synchronize()``. With --async_cpu the host
    runs one iteration ahead of the GPU: near-zero waits mean the loop is CPU-bound, so hook time
    costs throughput; long waits mean the GPU is the bottleneck and hides it."""

    def __init__(self) -> None:
        self.wait_s = 0.0
        self.status = "not installed"


SYNC = SyncTimer()


def install_sync_timer(module: Any = None) -> str:
    """Time every ``synchronize()`` on the forward stream (a module global, scheduler.py:24).
    Returns a status for the run metadata; a failure only disables the measurement."""
    if SYNC.status == "installed":
        return SYNC.status
    try:
        module = module or importlib.import_module("serve.scheduler.scheduler")
        stream = module.stream_forward
        synchronize = stream.synchronize

        def timed_synchronize(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return synchronize(*args, **kwargs)
            finally:
                SYNC.wait_s += time.perf_counter() - t0

        stream.synchronize = timed_synchronize
        SYNC.status = "installed"
    except Exception as e:  # noqa: BLE001 - a run must never fail over a measurement
        SYNC.status = f"unavailable: {type(e).__name__}: {e}"
    return SYNC.status


class SpecSchedulerHook:
    """State shared by the patched methods of one SpecScheduler instance."""

    def __init__(self, controller: Controller, window: int = 8, log_path: str | Path | None = None,
                 clock: Callable[[], float] = time.perf_counter, k_controller: Any = None):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.guard = CausalityGuard(controller)
        self.k_controller = k_controller  # shadow DraftLengthController (decide(state, s) / observe(window, hist))
        self.k_engine: int | None = None  # sched.spec_stride, read at the first iteration
        self.k_decisions: list[dict[str, Any]] = []
        self.accept_hist: Counter = Counter()  # (drafted, accepted) per log_throughput_metrics call, whole run
        self._win_hist: Counter = Counter()
        self.verify_calls = 0
        self.window = window
        self.log_path = Path(log_path) if log_path else None
        self.clock = clock
        self.iterations: list[IterationStats] = []
        self.windows: list[RoundResult] = []
        self.decisions: list[dict[str, Any]] = []
        self._iter = 0
        self._t_prev: float | None = None
        self._budget: Budget | None = None
        self._decided: dict[int, float] = {}
        self._acc = {"drafted": 0, "accepted": 0, "committed": 0}
        self._win: list[IterationStats] = []
        self._sync_seen = SYNC.wait_s
        self._t_snapshot = self._t_before = 0.0

    # -- called from the patched scheduler -------------------------------------------
    def before_update(self, sched) -> tuple[dict, float]:
        """Decide (at window starts) and apply the budget; snapshot the pre-iteration state."""
        t_in = self.clock()
        if self.k_engine is None:
            self.k_engine = _int_or_none(getattr(sched, "spec_stride", None))
            if self.k_controller is not None and self.k_engine is not None:
                self.k_controller.k_engine = self.k_engine  # only positions up to the engine's k are observable
        # One pass over the requests: this runs every iteration, on the host's critical path.
        # With --async_cpu a request is verified by update_requests while it is STALL.
        verifying = "STALL" if getattr(sched, "async_on", False) else "VERIFY"
        contexts: list[int] = []
        n_draft = n_verify = n_normal = draft_kv = verify_kv = 0
        for r in sched.active_requests:
            length = int(r.len_kv_cache)
            status = _status(r)
            contexts.append(length)
            if status == "DRAFT":
                n_draft += 1
                draft_kv += int(getattr(r.kv_cache_ptr, "len_loading_indices", 0) or 0)
            elif status == verifying:
                n_verify += 1
                verify_kv += length
            elif status == "NORMAL":
                n_normal += 1
        snap = {"batch_size": len(contexts), "kv_tokens": sum(contexts), "n_draft": n_draft, "n_verify": n_verify,
                "n_normal": n_normal, "draft_kv_tokens": draft_kv, "verify_kv_tokens": verify_kv}
        self._t_snapshot = self.clock() - t_in
        t_decide = 0.0
        if self._iter % self.window == 0:
            w = self._iter // self.window
            state = WorkloadState(round_index=w, batch_size=snap["batch_size"], kv_tokens=snap["kv_tokens"],
                                  contexts=tuple(contexts))
            t0 = self.clock()
            d = self.guard.decide(state)
            t_decide = self.clock() - t0
            if is_dense(d.budget):
                raise NotImplementedError("dense fallback is not wired into SparseSpec yet")
            self._budget = float(d.budget)
            self._decided[w] = self._budget
            sched.spec_cache_args["budget_ratio"] = self._budget
            self.decisions.append({"window": w, "iteration": self._iter, "batch_size": state.batch_size,
                                   "kv_tokens": state.kv_tokens, "budget": budget_label(d.budget),
                                   "reason": d.reason, "predicted": dict(d.predicted), "t_decide_s": t_decide})
            if self.k_controller is not None:
                t0 = self.clock()
                kd = self.k_controller.decide(state, self._budget)
                t_k = self.clock() - t0
                t_decide += t_k
                self.k_decisions.append({"window": w, "iteration": self._iter, "batch_size": state.batch_size,
                                         "kv_tokens": state.kv_tokens, "budget": self._budget, "k": kd.k,
                                         "k_engine": self.k_engine, "reason": kd.reason,
                                         "predicted": dict(kd.predicted), "t_decide_s": t_k})
        self._acc = {"drafted": 0, "accepted": 0, "committed": 0}
        self._t_before = self.clock() - t_in
        return snap, t_decide

    def on_verified(self, num_total_spec_tokens: int, num_acc_spec_tokens: int, num_acc_tokens: int) -> None:
        d, a = int(num_total_spec_tokens), int(num_acc_spec_tokens)
        self._acc["drafted"] += d
        self._acc["accepted"] += a
        self._acc["committed"] += int(num_acc_tokens)
        self.verify_calls += 1
        self.accept_hist[(d, a)] += 1
        self._win_hist[(d, a)] += 1

    def after_update(self, sched, snap: dict, t_decide: float) -> None:
        now = self.clock()
        wall = 0.0 if self._t_prev is None else now - self._t_prev
        self._t_prev = now
        sync_wait, self._sync_seen = SYNC.wait_s - self._sync_seen, SYNC.wait_s
        ran = sched.spec_cache_args.get("budget_ratio")  # what verifications actually read, not what we meant
        it = IterationStats(iteration=self._iter, window=self._iter // self.window,
                            budget=float(ran) if ran is not None else None,
                            drafted_tokens=self._acc["drafted"], accepted_tokens=self._acc["accepted"],
                            committed_tokens=self._acc["committed"], wall_s=wall, t_decide_s=t_decide,
                            t_snapshot_s=self._t_snapshot, sync_wait_s=sync_wait, **snap)
        self._win.append(it)
        self._iter += 1
        t_observe = 0.0
        if self._iter % self.window == 0:
            t0 = self.clock()
            self._close_window()
            t_observe = self.clock() - t0
        self.iterations.append(replace(it, t_observe_s=t_observe, t_hook_s=self._t_before + self.clock() - now))

    # -- windows -> controller ---------------------------------------------------------
    def _close_window(self) -> None:
        if not self._win:
            return
        its, first = self._win, self._win[0]
        self._win = []
        # the guard checks this against the decision: any iteration that ran another budget surfaces
        ran = next((i.budget for i in its if i.budget != self._decided[first.window]), first.budget)
        r = RoundResult(
            round_index=first.window, budget=ran, batch_size=first.batch_size, kv_tokens=first.kv_tokens,
            committed_tokens=sum(i.committed_tokens for i in its),
            # fused draft+verify passes: the whole window's time is reported as t_verify_s
            t_verify_s=sum(i.wall_s for i in its),
            drafted_tokens=sum(i.drafted_tokens for i in its), accepted_tokens=sum(i.accepted_tokens for i in its),
            draft_kv_tokens=sum(i.draft_kv_tokens for i in its) // max(1, len(its)),
            t_decide_s=sum(i.t_decide_s for i in its),
        )
        self.guard.observe(r)
        self.windows.append(r)
        hist, self._win_hist = self._win_hist, Counter()
        if self.k_controller is not None:
            self.k_controller.observe(first.window, hist)

    def finish(self, meta: dict | None = None) -> dict:
        if self._win and self._iter % self.window != 0:
            self._close_window()  # a partial last window was decided, so it must be observed
        out = summarize(self.iterations)
        out["controller"] = self.guard.name
        out["window"] = self.window
        out["sync_timer"] = SYNC.status
        stats = getattr(self.guard.controller, "stats", None)
        if callable(stats):
            out["controller_stats"] = stats()
        out["k_engine"] = self.k_engine
        out["accept_hist"] = {f"{d}:{a}": n for (d, a), n in sorted(self.accept_hist.items())}
        # calls per verifying request: 1.0 means log_throughput_metrics reports one request at a time,
        # so accept_hist is per request; less means batch totals (then use single-verify iterations)
        verifying = sum(i.n_verify for i in self.iterations)
        out["verify_calls"] = self.verify_calls
        out["verify_calls_per_request"] = self.verify_calls / verifying if verifying else None
        if self.k_controller is not None:
            out["k_controller"] = getattr(self.k_controller, "name", type(self.k_controller).__name__)
            out["k_controller_stats"] = self.k_controller.stats()
        if meta:
            out["meta"] = meta
        write_log(self.log_path, self.iterations, self.decisions, out,
                  extra=[{"kind": "k_decision", **d} for d in self.k_decisions])
        return out


def write_log(path: Path | None, iterations: list[IterationStats], decisions: list[dict], summary: dict,
              extra: list[dict] = ()) -> None:
    """JSONL: one row per iteration, then the decisions, then ``extra`` rows (each with its own kind, e.g.
    k_decision), then the summary (kind = iteration|decision|...|summary)."""
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for it in iterations:
            f.write(json.dumps({"kind": "iteration", **_jsonable(asdict(it))}) + "\n")
        for d in decisions:
            f.write(json.dumps(json_compatible({"kind": "decision", **d})) + "\n")
        for row in extra:
            f.write(json.dumps(row) + "\n")
        f.write(json.dumps({"kind": "summary", **_jsonable(summary)}) + "\n")


class DenseIterationLogger:
    """Per-iteration log for dense runs (BaseScheduler), in the same format as the speculative hook.

    Dense iteration time as a function of (B, M) is what the controller compares speculation
    against when it considers falling back to AR. No controller is involved: dense runs have
    nothing to decide. A request commits one token in an iteration exactly when its KV has
    caught up with its tokens (BaseScheduler.update_requests then appends one token id).
    """

    def __init__(self, log_path: str | Path | None = None, clock: Callable[[], float] = time.perf_counter):
        self.log_path = Path(log_path) if log_path else None
        self.clock = clock
        self.iterations: list[IterationStats] = []
        self._iter = 0
        self._t_prev: float | None = None

    def before_update(self, sched) -> dict:
        reqs = list(sched.active_requests)
        decoding = sum(1 for r in reqs if int(r.len_kv_cache) == len(r.token_ids))
        return {"batch_size": len(reqs), "kv_tokens": sum(int(r.len_kv_cache) for r in reqs), "n_normal": len(reqs),
                "committed": decoding}

    def after_update(self, snap: dict) -> None:
        now = self.clock()
        wall = 0.0 if self._t_prev is None else now - self._t_prev
        self._t_prev = now
        self.iterations.append(IterationStats(
            iteration=self._iter, window=self._iter, budget=DENSE, batch_size=snap["batch_size"],
            kv_tokens=snap["kv_tokens"], n_draft=0, n_verify=0, n_normal=snap["n_normal"], draft_kv_tokens=0,
            verify_kv_tokens=0,
            drafted_tokens=0, accepted_tokens=0, committed_tokens=snap["committed"], wall_s=wall, t_decide_s=0.0))
        self._iter += 1

    def finish(self, meta: dict | None = None) -> dict:
        out = summarize(self.iterations)
        out["controller"] = "dense"
        out["window"] = 1
        if meta:
            out["meta"] = meta
        write_log(self.log_path, self.iterations, [], out)
        return out


def install_dense(base_scheduler_cls, log_path: str | Path | None = None, registry: list | None = None) -> None:
    """Patch BaseScheduler so dense runs log every iteration. Install only for kv_cache=full runs:
    SpecScheduler subclasses BaseScheduler, and its own hook is :func:`install`."""
    orig_init = base_scheduler_cls.__init__
    orig_update = base_scheduler_cls.update_requests

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        self._ssrl_dense = DenseIterationLogger(log_path=log_path)
        if registry is not None:
            registry.append(self._ssrl_dense)

    def update_requests(self, *a, **kw):
        log = getattr(self, "_ssrl_dense", None)
        snap = log.before_update(self) if log else None
        out = orig_update(self, *a, **kw)
        if log:
            log.after_update(snap)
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
    wall = sum(i.wall_s for i in iterations)
    committed = sum(i.committed_tokens for i in iterations)
    hook = sum(i.t_hook_s for i in iterations)
    sync_wait = sum(i.sync_wait_s for i in iterations)
    return {"iterations": len(iterations), "wall_s": wall, "committed_tokens": committed,
            "committed_tok_s": committed / wall if wall > 0 else None,
            "decide_s": sum(i.t_decide_s for i in iterations), "by_budget": by_budget,
            "overhead": {"hook_s": hook, "hook_share": hook / wall if wall > 0 else None,
                         "hook_us_per_iteration": 1e6 * hook / len(iterations) if iterations else None,
                         "snapshot_s": sum(i.t_snapshot_s for i in iterations),
                         "observe_s": sum(i.t_observe_s for i in iterations),
                         "max_observe_ms": 1e3 * max((i.t_observe_s for i in iterations), default=0.0),
                         "sync_wait_s": sync_wait, "sync_wait_share": sync_wait / wall if wall > 0 else None}}


def install(spec_scheduler_cls, controller_factory: Callable[[], Controller], window: int = 8,
            log_path: str | Path | None = None, registry: list | None = None,
            k_controller_factory: Callable[[], Any] | None = None) -> None:
    """Patch ``spec_scheduler_cls`` so every instance is controlled and instrumented.

    ``registry`` (if given) collects each instance's hook, so the caller can ``finish`` it.
    ``k_controller_factory`` (if given) adds a shadow draft-length controller to every hook.
    """
    orig_init = spec_scheduler_cls.__init__
    orig_update = spec_scheduler_cls.update_requests
    orig_log = spec_scheduler_cls.log_throughput_metrics

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        self._ssrl_hook = SpecSchedulerHook(controller_factory(), window=window, log_path=log_path,
                                            k_controller=k_controller_factory() if k_controller_factory else None)
        if registry is not None:
            registry.append(self._ssrl_hook)

    def update_requests(self, *a, **kw):
        hook = self._ssrl_hook
        snap, t_decide = hook.before_update(self)
        out = orig_update(self, *a, **kw)
        hook.after_update(self, snap, t_decide)
        return out

    def log_throughput_metrics(self, num_total_spec_tokens, num_acc_spec_tokens, num_acc_tokens):
        self._ssrl_hook.on_verified(num_total_spec_tokens, num_acc_spec_tokens, num_acc_tokens)
        return orig_log(self, num_total_spec_tokens, num_acc_spec_tokens, num_acc_tokens)

    spec_scheduler_cls.__init__ = __init__
    spec_scheduler_cls.update_requests = update_requests
    spec_scheduler_cls.log_throughput_metrics = log_throughput_metrics
    spec_scheduler_cls._ssrl_patched = True


def _status(req) -> str:
    s = getattr(req, "status", None)
    return getattr(s, "name", str(s))


def _int_or_none(x) -> int | None:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _jsonable(d: dict) -> dict:
    return json_compatible({k: (v if not isinstance(v, float) or v == v else None) for k, v in d.items()})


__all__ = ["DENSE", "DenseIterationLogger", "IterationStats", "SpecSchedulerHook", "install", "install_dense",
           "summarize", "write_log"]
