"""Adapt the patched native SparseSpec runtime to the shared inference API.

The patch supplies persistence and scheduling callbacks. This wrapper handles
configuration, tokens, weight conversion, and cleanup without replacing kernels.
"""

import gc
import inspect
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from .weights import sparsespec_weights, validate_weights, weight_schema
from .backend import Response
from .controller_integration import ControllerIntegration
from .telemetry import InferenceTelemetry
from ..controller.base import FixedController
from ..types import DENSE


class SparseSpec:
    """One resident native model, shared by fixed/adaptive/dense-reference modes."""
    def __init__(self, model_path, *, budget_ratio=0.05, max_batch_size=32,
                 max_mem_per_rank=8, cuda_graph=True, async_cpu=False, spec_stride=6,
                 max_model_len=4096, mode="sparsespec_fixed", controller=None,
                 controller_profile=None, trace=False, cohort=False,
                 window_controller_factory=None, controller_window=8,
                 num_min_budget=128, profile_dir=None, chunk_size=None,
                 score_share=1, score_share_own_first=2):
        # Accept the controller owner's object or reconstruct it from measured
        # calibration. Do not silently substitute synthetic phase-cost estimates.
        aggregate = window_controller_factory is not None
        if (not isinstance(score_share, int) or isinstance(score_share, bool) or score_share < 1
                or not isinstance(score_share_own_first, int) or score_share_own_first < 0):
            raise ValueError('score sharing requires a positive integer stride and nonnegative own-first count')
        if score_share > 1 and mode == 'sparsespec_dense':
            raise ValueError('score sharing applies only to sparse drafting')
        if chunk_size is not None and (not isinstance(chunk_size,int) or isinstance(chunk_size,bool) or chunk_size<1):
            raise ValueError('chunk_size must be a positive integer')
        if aggregate and (mode not in ('sparsespec_fixed', 'sparsespec_adaptive')
                          or not async_cpu or cohort or controller is not None or controller_profile is not None):
            raise ValueError('window controller requires async sparse mode without per-request controller/cohort')
        if aggregate and (controller_window < 1 or num_min_budget < 1):
            raise ValueError('controller window and KV floor must be positive')
        if profile_dir is not None and not aggregate:
            raise ValueError('profile_dir requires an aggregate window controller')
        if mode == 'sparsespec_adaptive' and controller is None and not aggregate:
            if controller_profile is None:
                raise ValueError('adaptive mode requires controller or controller_profile from GPU calibration')
        if cohort and (mode == 'sparsespec_adaptive' or async_cpu):
            raise ValueError('cohort profiling requires fixed/dense mode with async_cpu=False')
        # Deferred async host updates need a different verified-window accounting
        # contract. Fixed/dense async calls may use an external iteration logger.
        if async_cpu and not aggregate and (mode not in ('sparsespec_fixed', 'sparsespec_dense') or trace):
            raise ValueError('per-request adaptive accounting and tracing require async_cpu=False')
        if mode != 'sparsespec_adaptive' and (controller is not None or controller_profile is not None):
            raise ValueError('controller settings require sparsespec_adaptive mode')
        import torch
        if mode == 'sparsespec_adaptive' and controller is None and not aggregate:
            from .profiling import controller_from_profile
            controller = controller_from_profile(controller_profile, k=spec_stride,
                gpu_name=torch.cuda.get_device_name())
        if mode == 'sparsespec_adaptive' and not aggregate and not all(callable(getattr(controller, method, None))
                for method in ('decide_native_window', 'observe_native_window')):
            raise NotImplementedError(
                'adaptive controller interface mismatch: native per-request callbacks are pending; '
                'see docs/inference-handoff.md, Task 3')
        from serve.run import run_inference
        if "native_hooks" not in inspect.signature(run_inference).parameters:
            raise RuntimeError("Apply patches/sparsespec-integration.patch via scripts/prepare_inference.sh first")
        if not 0 < budget_ratio <= 1 or not 1 <= spec_stride <= 15 or max_batch_size < 1 or max_model_len < 1:
            raise ValueError("invalid budget, spec_stride, or max_batch_size")
        self.torch, self.run = torch, run_inference
        self.mode, self.trace, self.cohort = mode, trace, cohort
        self.window_controller_factory = window_controller_factory
        self.controller_window = controller_window
        self.profile_dir = Path(profile_dir) if profile_dir is not None else None
        self.batch_index = 0
        self.controller = controller or FixedController(DENSE if mode == 'sparsespec_dense' else budget_ratio)
        config = getattr(self.controller, 'config', None)
        if config is not None and (config.k != spec_stride or config.num_min_budget != num_min_budget or config.decision_interval != 1):
            raise ValueError('native controller requires matching k, KV floor, and decision_interval=1')
        self.dense_steps = config.dense_steps_per_round if config is not None else spec_stride + 1
        # Native run_inference fills this once with model/pool/graphs and refreshes
        # per-call outputs/metrics thereafter; generate() does not rebuild the model.
        self.runtime = {}
        self.schema, self.tied = weight_schema(model_path)
        self.vocab_size = self.schema["model.embed_tokens.weight"][0]
        self.config = dict(model_name=str(model_path), tp_ranks=1,
                           kv_cache="full" if mode == 'sparsespec_dense' and async_cpu else "pillar",
                           admit_policy="oracle", dtype="bfloat16", num_min_budget=num_min_budget,
                           budget_ratio=budget_ratio, spec_stride=spec_stride,
                           max_batch_size=max_batch_size, max_mem_per_rank=max_mem_per_rank,
                           cuda_graph=cuda_graph, async_cpu=async_cpu, clip_length=max_model_len)
        if chunk_size is not None:
            self.config['chunk_size']=chunk_size
        if cohort:
            # Uniform profiling requires whole prompts to prefill together, then
            # aligned k-draft/verify cohorts. Normal native admission is unchanged.
            self.config['chunk_size'] = max_model_len
        # Install before constructing the model/pool/CUDA graphs. Captured
        # kernels then omit non-source score work throughout this engine's life.
        if score_share > 1:
            from .score_sharing import score_share_scope
            self._score_share_scope = score_share_scope(score_share, score_share_own_first)
        else:
            self._score_share_scope = nullcontext(None)
        self.score_share_state = self._score_share_scope.__enter__()
        start = time.perf_counter()
        try:
            self._run([])
        except BaseException:
            self._score_share_scope.__exit__(None, None, None)
            raise
        self.load_s = time.perf_counter() - start

    def _run(self, requests, **sampling):
        """Call upstream while restoring process-wide Torch defaults it changes."""
        device, dtype = self.torch.get_default_device(), self.torch.get_default_dtype()
        try:
            return self.run(requests, runtime=self.runtime, seed=None, **self.config, **sampling)
        finally:
            self.torch.set_default_device(device)
            self.torch.set_default_dtype(dtype)

    def generate(self, prompts: list[list[int]], max_tokens: int, temperature: float,
                 seed: int | None) -> tuple[list[Response], dict[str, Any]]:
        """Execute fresh requests against the resident model and return committed IDs."""
        from serve.request.request import Request
        from serve.utils import setup_seed
        if seed is not None:
            setup_seed(seed)
        requests = [Request(tokens, max_tokens) for tokens in prompts]
        # Reject an individually impossible request before native admission could
        # wait forever. The scheduler handles capacity sharing across the batch.
        limit = min(self.config["clip_length"], self.runtime["model"].model.config.max_position_embeddings)
        if any(len(tokens) + max_tokens + self.config["spec_stride"] + 1 > limit for tokens in prompts):
            raise ValueError("prompt + output + speculative headroom exceeds model context")
        if any(len(tokens) + max_tokens + self.config["spec_stride"] + 1 >= self.runtime["kv_pool"].capacity for tokens in prompts):
            raise ValueError("request cannot fit in the KV pool; reduce max_new_tokens or increase max_mem_per_rank")
        self.torch.cuda.reset_peak_memory_stats()
        # Hook bookkeeping is per generation call; the policy itself persists so
        # its online acceptance estimates survive across rollout batches.
        hooks = None if self.config['async_cpu'] else InferenceTelemetry(
            ControllerIntegration(self.controller, dense_steps=self.dense_steps),
            torch=self.torch, k=self.config['spec_stride'], trace=self.trace, cohort=self.cohort)
        try:
            self.batch_index += 1
            scope = nullcontext([])
            if self.window_controller_factory is not None:
                from serve.scheduler.spec_scheduler import SpecScheduler
                from .window_integration import window_control
                log = self.profile_dir / f'batch-{self.batch_index:04d}.jsonl' if self.profile_dir else None
                scope = window_control(SpecScheduler, self.window_controller_factory,
                                       window=self.controller_window, log_path=log)
            with scope as window_hooks:
                finished = self._run(requests.copy(), temperature=temperature, native_hooks=hooks)
                if window_hooks:
                    if len(window_hooks) != 1:
                        raise RuntimeError('expected one native scheduler per generation call')
                    summary = window_hooks[0].finish()
                    self.runtime['metrics'].update(
                        scheduling_mode='native_async_window', controller_window=self.controller_window,
                        controller_summary=summary, budget_decisions=window_hooks[0].decisions)
            if hooks is None and self.window_controller_factory is None:
                self.runtime['metrics'].update(scheduling_mode='native_async_dense' if self.mode == 'sparsespec_dense' else 'native_async_fixed',
                    requests=[], native_trace=None, forward_events=None, profile_rounds=None)
            finished.sort(key=lambda r: r.request_id)
            responses = []
            eos = self.runtime["eos_token_ids"]
            for r in finished:
                # Discard prompt tokens; the patched scheduler has already removed
                # rejected drafts. Keep EOS and enforce the caller's visible limit.
                tokens = list(r.token_ids[r.len_input:r.len_input + max_tokens])
                if any(t < 0 for t in tokens):
                    raise RuntimeError("SparseSpec returned an uncommitted dummy token")
                stop = next((i for i, t in enumerate(tokens) if t in eos), None)
                responses.append(Response(tokens if stop is None else tokens[:stop + 1],
                                              "length" if stop is None else "eos"))
            sharing = dict(score_sharing=self.score_share_state) if self.score_share_state else {}
            return responses, {**self.runtime["metrics"], **sharing, "backend": self.mode,
                "kv_pool_tokens": self.runtime['kv_pool'].capacity,
                "model_load_s": self.load_s, "peak_gpu_memory_bytes": self.torch.cuda.max_memory_allocated(),
                **{k: v for k, v in self.config.items() if k != "model_name"}}
        finally:
            # Completed requests retire natively; errors still need to release
            # any remaining request-owned KV pages before another batch is tried.
            for request in requests:
                if request.kv_cache_ptr is not None:
                    request.retire()

    def validate_weights(self, weights):
        validate_weights(weights, self.schema, self.tied)

    def load_weights(self, weights):
        """Copy converted full weights in place, retaining graph parameter storage."""
        with self.torch.inference_mode():
            self.runtime["model"].model.load_state_dict(sparsespec_weights(weights), strict=True)
            self.torch.cuda.synchronize()

    def close(self):
        # Upstream cache metadata is process-global; use a fresh process to switch engines.
        try:
            self.runtime.clear()
            gc.collect()
            self.torch.cuda.empty_cache()
        finally:
            if self._score_share_scope is not None:
                self._score_share_scope.__exit__(None, None, None)
                self._score_share_scope = None
