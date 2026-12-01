"""Scheduler measurements for reports, separate from controller integration."""

from collections import Counter
from dataclasses import asdict
import time

from .controller_integration import ControllerIntegration, ControllerWindow
from .profiling import CohortProfiler
from ..types import is_dense


class InferenceTelemetry:
    """Attach reporting callbacks to a controller bridge for one generation call.

    Basic request timings and budget counters are accumulated as execution runs.
    CUDA events and full window histories are collected only with trace=True;
    synchronized calibration measurements require cohort=True.
    """
    def __init__(self, integration: ControllerIntegration, *, torch, k: int,
                 trace: bool = False, cohort: bool = False) -> None:
        self.integration = integration
        integration.on_window = self.record_window
        self.torch, self.trace, self.cohort = torch, trace, cohort
        self.profiler = CohortProfiler(k) if cohort else None
        self.started = time.perf_counter()
        self.requests = {}
        self.budgets = Counter()
        self.previous_budgets = {}
        self.window_count = self.cold_windows = self.switches = 0
        self.decide_s = self.switch_s = self.selection_host_s = self.prefill_s = 0.0
        self.windows, self.events, self.step_windows = [], [], []
        self.draft_reads = {}

    def boundary(self, scheduler, request):
        return self.integration.boundary(scheduler, request)

    def verified(self, scheduler, request, drafted, accepted):
        self.integration.verified(scheduler, request, drafted, accepted)

    def completed(self, scheduler, request):
        self.integration.completed(scheduler, request)

    def switch_timing(self, request, elapsed):
        self.integration.switch_timing(request, elapsed)
        self.selection_host_s += elapsed

    def record_window(self, window: ControllerWindow) -> None:
        self.window_count += 1
        self.budgets[str(window.budget)] += 1
        self.cold_windows += int(window.cold_start and not is_dense(window.budget))
        previous = self.previous_budgets.get(window.request_id)
        self.switches += int(previous is not None and previous != window.budget)
        self.previous_budgets[window.request_id] = window.budget
        self.decide_s += window.decide_s
        self.switch_s += window.switch_s
        if self.trace:
            self.windows.append({**asdict(window),
                'draft_kv_tokens': self.draft_reads.pop(window.request_id, [])})
        if self.profiler is not None:
            self.step_windows.append(window)

    def before_step(self, scheduler):
        if self.cohort:
            self.torch.cuda.synchronize()
        self._step_start = time.perf_counter()
        self._snapshot = [(r, r.status.name, r.prefilled) for r in scheduler.active_requests]
        if self.profiler is not None:
            self.step_windows = []
            self._profile_snapshot = [
                (r, status, r.len_kv_cache, self.integration.committed_length(r),
                 getattr(r, '_ssrl_budget', None), r.prefilled)
                for r, status, _ in self._snapshot]

    def prepared(self, scheduler):
        if self.trace or self.cohort:
            self._read_kv = sum(r.len_loading_kv_cache for r in scheduler.active_requests
                                if r.status.name == 'DRAFT')
        if self.trace:
            for request in scheduler.active_requests:
                if request.status.name == 'DRAFT':
                    self.draft_reads.setdefault(request.request_id, []).append(request.len_loading_kv_cache)
            self._cuda_start = self.torch.cuda.Event(enable_timing=True)
            self._cuda_end = self.torch.cuda.Event(enable_timing=True)
            self._cuda_start.record(scheduler._ssrl_execution_stream)

    def after_step(self, scheduler, completed):
        if self.trace:
            self._cuda_end.record(scheduler._ssrl_execution_stream)
        if self.cohort:
            self.torch.cuda.synchronize()
        now = time.perf_counter()
        elapsed = now - self._step_start
        phases = Counter(status for _, status, _ in self._snapshot)
        phase = next(iter(phases)) if len(phases) == 1 else 'MIXED'
        if self.trace:
            self.events.append(dict(phase=phase, requests=len(self._snapshot), states=dict(phases),
                host_span_s=elapsed, draft_kv_tokens=self._read_kv,
                _cuda=(self._cuda_start, self._cuda_end)))
        if phase == 'NORMAL' and not all(prefilled for _, _, prefilled in self._snapshot):
            self.prefill_s += elapsed
        for request, status, _ in self._snapshot:
            info = self.requests.setdefault(request.request_id,
                dict(request_id=request.request_id, ttft_s=None, latency_s=None))
            if status == 'NORMAL' and info['ttft_s'] is None:
                if any(t >= 0 for t in request.token_ids[request.len_input:]):
                    info['ttft_s'] = now - self.started
        for request in completed:
            self.requests[request.request_id]['latency_s'] = now - self.started
        if self.profiler is not None:
            self.profiler.record_step(self._profile_snapshot, self._read_kv,
                                      self.step_windows, phase, elapsed)

    def metrics(self):
        """Serialize measurements after the native runner synchronizes the batch."""
        if self.integration.pending:
            raise RuntimeError('generation ended with unobserved native windows')
        events = []
        for event in self.events:
            event = dict(event)
            start, end = event.pop('_cuda')
            event['cuda_stream_span_s'] = start.elapsed_time(end) / 1000
            events.append(event)
        rounds = self.profiler.rounds if self.profiler is not None else []
        return dict(
            scheduling_mode='synchronized_cohort' if self.cohort else 'native_mixed',
            timing_scope='uniform cohort wall time' if self.cohort else 'mixed forward events; no per-phase attribution',
            latency_online_correction=False, native_windows=self.window_count,
            cold_sparse_windows=self.cold_windows, budget_windows=dict(self.budgets),
            budget_switches=self.switches, decide_s=self.decide_s,
            switch_host_s=self.switch_s, selection_host_s=self.selection_host_s,
            requests=[self.requests[k] for k in sorted(self.requests)], switch_gpu_s=None,
            timing_origin='engine generate invocation; host-visible committed tokens',
            phase_times_s={'prefill_host_span': self.prefill_s,
                'draft': sum(r.t_draft_s for r in rounds) if self.cohort else None,
                'verify': sum(r.t_verify_s for r in rounds) if self.cohort else None,
                'dense': sum(r.t_dense_s for r in rounds) if self.cohort else None},
            native_trace=self.windows if self.trace else None,
            forward_events=events if self.trace else None,
            profile_rounds=[asdict(r) for r in rounds] if self.cohort else None)
