"""Connect controller decisions and verified feedback to SparseSpec requests."""

from dataclasses import dataclass
from collections.abc import Callable
from typing import Any
import math
import time

from ..controller.adaptive import AdaptiveController
from ..types import Budget, DENSE, RoundResult, WorkloadState, is_dense, validate_budget


@dataclass(frozen=True)
class ControllerWindow:
    """Completed policy observation for one request, separate from a GPU forward.

    A speculative window ends at verification; a dense window groups several
    ordinary AR steps. The scheduler can interleave many such windows in a batch.
    """
    window_id: int
    request_id: int
    # Requested sparse KV fraction, or DENSE for full-history target decoding.
    budget: Budget
    # Verified KV length at the decision boundary; unverified drafts are excluded.
    context: int
    # Visible output after EOS/length clipping; sampler work can exceed that limit.
    committed_tokens: int
    drafted_tokens: int
    # Accepted drafts only: the corrective/bonus token is not an accepted draft.
    accepted_tokens: int
    decide_s: float
    switch_s: float
    reason: str
    # Policy estimates: seconds per committed token per request, by option label.
    predicted: dict[str, float]
    # Native cold windows use full KV before verification supplies importance scores.
    cold_start: bool = False


class RoundControllerAdapter:
    """Use the existing AdaptiveController's decide/observe with native requests.

    Decisions use the whole verified workload; feedback describes one request
    (B=1), so its committed-token count is already a per-request yield. Phase
    timings and draft KV reads are unavailable here and must not train latency.
    The underlying policy persists across generation calls.
    """
    def __init__(self, controller: AdaptiveController) -> None:
        self.controller = controller

    def decide_native_window(self, state, current_budget):
        return self.controller.decide(state, current_budget=current_budget)

    def observe_native_window(self, window: ControllerWindow) -> None:
        complete_yield = (not window.cold_start
                          and window.drafted_tokens == self.controller.config.k
                          and window.committed_tokens == window.accepted_tokens + 1)
        result = RoundResult(
            round_index=window.window_id, budget=window.budget, batch_size=1,
            kv_tokens=window.context, committed_tokens=window.committed_tokens,
            drafted_tokens=window.drafted_tokens, accepted_tokens=window.accepted_tokens,
            dense_steps=window.committed_tokens if is_dense(window.budget) else 0,
            t_decide_s=window.decide_s, t_switch_s=window.switch_s)
        self.controller.observe(result, update_latency=False, update_yield=complete_yield)


class ControllerIntegration:
    """Choose budgets and return verified outcomes to the existing controller."""
    def __init__(self, controller: Any, *, dense_steps: int = 7,
                 on_window: Callable[[ControllerWindow], None] | None = None) -> None:
        native = all(callable(getattr(controller, method, None))
                     for method in ('decide_native_window', 'observe_native_window'))
        self.controller = (RoundControllerAdapter(controller)
                           if isinstance(controller, AdaptiveController) and not native else controller)
        self.dense_steps = dense_steps
        self.on_window = on_window
        self.pending = {}
        self.next_id = 0

    @staticmethod
    def committed_length(request):
        """Exclude native placeholder tokens from the stored sequence length.

        This is a committed length at verified/AR boundaries. During drafting the
        array also contains proposals; _state uses the saved boundary to hide them.
        """
        tokens = request.token_ids
        end = len(tokens)
        while end and tokens[end - 1] < 0:
            end -= 1
        return end

    def terminal(self, scheduler, request):
        """Check EOS/length on verified output before opening another policy window."""
        end = self.committed_length(request)
        return (end >= request.len_input + request.len_output or
                any(t in scheduler.eos_token_id for t in request.token_ids[request.len_input:end]))

    def _state(self, scheduler):
        """Describe current workload using only each request's verified history."""
        contexts = []
        for request in scheduler.active_requests:
            # update_requests retires completed requests before replacing the
            # active list; later decisions in that same step must exclude them.
            if request.kv_cache_ptr is None:
                continue
            window = self.pending.get(request.request_id)
            # The boundary's last output token is the next uncached input, hence
            # start - 1. Later proposals must not inflate the policy's KV context.
            contexts.append(min(request.len_kv_cache, window['start'] - 1)
                            if window else request.len_kv_cache)
        return WorkloadState(self.next_id, len(contexts), sum(contexts), tuple(contexts))

    def _choose(self, scheduler, request):
        """Ask the existing controller for a budget and remember what it chose."""
        state = self._state(scheduler)
        start = time.perf_counter()
        decide = getattr(self.controller, 'decide_native_window', None)
        previous = getattr(request, '_ssrl_budget', None)
        decision = decide(state, previous) if decide is not None else self.controller.decide(state)
        decide_s = time.perf_counter() - start
        budget = validate_budget(decision.budget)
        if not is_dense(budget):
            # Fail before native metadata writes; silently clipping would execute
            # a different budget from the one selected by the controller.
            limit = scheduler.spec_cache_class.MAX_LEN_SELECTED_KV_CACHE
            if max(scheduler.spec_cache_args['num_min_budget'],
                   math.ceil(request.len_kv_cache * budget)) >= limit:
                raise ValueError('controller budget exceeds native selected-KV capacity')
        request._ssrl_budget = budget
        self.pending[request.request_id] = dict(
            window_id=self.next_id, request_id=request.request_id, budget=budget,
            context=request.len_kv_cache, start=self.committed_length(request),
            decide_s=decide_s, switch_s=0.0, reason=decision.reason,
            predicted=dict(decision.predicted),
            cold_start=request.status.name == 'NORMAL',
            switching=previous is not None and previous != budget)
        self.next_id += 1
        return budget

    def _finish(self, request, *, drafted=0, accepted=0):
        """Close a decided window exactly once, then send its outcome to the policy."""
        window = self.pending.pop(request.request_id, None)
        if window is None:
            raise RuntimeError('native window observed without a preceding decision')
        # Count visible committed tokens separately from raw sampler work, which
        # may include drafts beyond the caller's requested response limit.
        end = min(self.committed_length(request), request.len_input + request.len_output)
        # EOS handling happens before retirement, including EOS within a verified block.
        for i in range(window['start'], end):
            if request.token_ids[i] in self._eos:
                end = i + 1
                break
        result = ControllerWindow(**{key: value for key, value in window.items() if key not in ('start', 'switching')},
                              committed_tokens=max(0, end - window['start']),
                              drafted_tokens=drafted, accepted_tokens=accepted)
        observe = getattr(self.controller, 'observe_native_window', None)
        if observe is not None:
            observe(result)
        if self.on_window is not None:
            self.on_window(result)

    def boundary(self, scheduler, request):
        """Called after a NORMAL output, before starting any new draft window."""
        self._eos = scheduler.eos_token_id
        window = self.pending.get(request.request_id)
        if window is not None:
            if not is_dense(window['budget']):
                raise RuntimeError('draft window returned to NORMAL before verification')
            if self.committed_length(request) - window['start'] < self.dense_steps:
                # Keep emitting genuine target-model AR steps until this dense
                # observation block ends; the engine still forwards one step at a time.
                return DENSE
            self._finish(request)
        return self._choose(scheduler, request)

    def verified(self, scheduler, request, drafted, accepted):
        """Only the native rejection sampler's committed outputs reach this hook."""
        self._eos = scheduler.eos_token_id
        self._finish(request, drafted=drafted, accepted=accepted)
        if not self.terminal(scheduler, request):
            self._choose(scheduler, request)

    def completed(self, scheduler, request):
        """Flush a partial final dense window before native request retirement."""
        self._eos = scheduler.eos_token_id
        if request.request_id in self.pending:
            self._finish(request)

    def switch_timing(self, request, elapsed):
        """Charge selection overhead to the controller when its budget changes."""
        if request.request_id in self.pending and self.pending[request.request_id]['switching']:
            self.pending[request.request_id]['switch_s'] += elapsed

