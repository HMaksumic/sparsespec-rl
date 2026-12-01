"""Collect committed tokens from one native SparseSpec policy snapshot."""

from math import ceil
from threading import RLock
from time import perf_counter

import torch
from serve.model.graph_model import CUDAGraphModelWrapper
from serve.model.model import KVPool, Transformer
from serve.request.kv_cache_ptr.base import FullCachePtr
from serve.request.kv_cache_ptr.pillar import PillarCachePtr
from serve.request.request import Request
from serve.sampling.rejection_sampler import RejectionSampler
from serve.scheduler.scheduler import BaseScheduler
from serve.scheduler.spec_scheduler import SpecScheduler
from serve.utils import ctx_torch_default

from ..controller.anchored import AnchoredWindowController
from ..controller.base import FixedController
from ..sparsespec_hook import SpecSchedulerHook
from ..types import DENSE
from .rollouts import Rollouts, completion, stop_ids, validate_batch
from .weights import copy_policy, policy_mapping


class CommittedStopping:
    def is_request_complete(self, request, check_idx=-1):
        assert check_idx == -1 and not self.async_on
        phase = request.status
        if phase == Request.ReqExecType.DRAFT:
            return False
        generated = len(request.token_ids) - request.len_input
        if generated <= 0:
            return False
        scan = 1 if phase == Request.ReqExecType.NORMAL else self.spec_stride + 1
        return generated >= request.len_output or any(
            token in self.eos_token_id for token in request.token_ids[-min(generated, scan):]
        )


class DenseScheduler(CommittedStopping, BaseScheduler):
    pass


class PillarScheduler(CommittedStopping, SpecScheduler):
    def __init__(self, *args, hook=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.hook = hook
        self.held_buffers = []

    def verify_outputs(self, request, output_token_ids, **kwargs):
        # The batched selection epilogue may still use retired requests' pointers.
        self.held_buffers.append(request.kv_cache_ptr.selected_indices_buffer_gpu)
        return super().verify_outputs(request, output_token_ids, **kwargs)

    def update_requests(self, *args, **kwargs):
        if self.hook is not None:
            snapshot, decision_seconds = self.hook.before_update(self)
        done = super().update_requests(*args, **kwargs)
        self.held_buffers.clear()
        if self.hook is not None:
            self.hook.after_update(self, snapshot, decision_seconds)
        return done

    def log_throughput_metrics(self, proposed, accepted, committed):
        if self.hook is not None:
            self.hook.on_verified(proposed, accepted, committed)


class SparseSpecBackend:
    def __init__(self, args, tokenizer, calibration=None, controller_config=None):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("SparseSpec rollouts require a BF16-capable CUDA GPU")
        if not 1 <= args.draft_length < RejectionSampler.MAX_SPEC_LEN:
            raise ValueError("draft length exceeds the native sampler workspace")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = torch.bfloat16
        self.method = DENSE if args.backend == "dense" else args.budget
        self.calibration = calibration
        self.controller_config = controller_config
        self.capacity = args.kv_capacity
        self.batch_size = args.prompts_per_step * args.group_size
        self.draft_length = args.draft_length
        self.minimum = args.min_budget
        self.chunk_size = args.chunk_size
        self.profile_dir = args.profile_dir
        self.batch_index = 0
        self.policy_version = str(args.model)
        self.valid_policy = True
        self.lock = RLock()

        with torch.inference_mode(), ctx_torch_default(device=str(self.device), dtype=self.dtype):
            self.model = Transformer.from_pretrained(str(args.model), device=str(self.device),
                                                     dtype=self.dtype, strict=True)
            cfg = self.model.config
            self.eos = stop_ids(tokenizer, cfg.eos_token_id)
            kv_bytes = 2 * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim * self.dtype.itemsize
            if self.capacity * kv_bytes > torch.cuda.mem_get_info(self.device)[0]:
                raise ValueError("KV capacity exceeds free GPU memory")

            base = FullCachePtr if self.method == DENSE else PillarCachePtr
            # Native metadata is class-local. Preserve the class name used in prefill.
            self.cache_class = type(base.__name__, (base,), {"_INITIALIZED": 0})
            self.cache_class.initialize_class_metadata(
                dtype=self.dtype, head_dim=cfg.head_dim, num_qo_heads=cfg.num_qo_heads,
                num_kv_heads=cfg.num_kv_heads, num_layers=cfg.num_layers,
                capacity=self.capacity, device=str(self.device), max_batch_size=self.batch_size,
                spec_cache_args={"spec_stride": self.draft_length},
            )
            self.pool = KVPool(cfg, self.capacity, str(self.device), self.cache_class, self.dtype)
            self.model.attach_kv_pool(self.pool)
            self.runner = CUDAGraphModelWrapper(self.model)

    def _check_workload(self, batch, generation):
        if generation.draft_length != self.draft_length or len(batch) > self.batch_size:
            raise ValueError("rollout shape exceeds the configured workspace")
        cfg = self.model.config
        if any(max(prompt.token_ids) >= cfg.vocab_size for prompt in batch):
            raise ValueError("prompt contains a token outside the model vocabulary")
        if (max(self.chunk_size, self.draft_length + 1) * len(batch) + 1 >= FullCachePtr._MAX_NNZ
                or len(batch) + 1 >= FullCachePtr._MAX_BATCH_SIZE):
            raise ValueError("batch exceeds the native metadata workspace")
        headroom = 0 if self.method == DENSE else self.draft_length + 1
        upper = [len(p.token_ids) + generation.max_new_tokens + headroom for p in batch]
        if max(upper) > cfg.max_position_embeddings:
            raise ValueError("prompt and response exceed the model context limit")
        if sum(upper) >= min(self.pool.capacity, FullCachePtr._MAX_KV_CONTEXT_LEN):
            raise ValueError("prompt, response and draft headroom exceed KV capacity")
        if self.method == DENSE:
            return
        budget = max(self.controller_config.budgets) if self.controller_config else self.method
        if (self.draft_length + 1) * cfg.num_qo_heads // cfg.num_kv_heads >= 64:
            raise ValueError("draft length exceeds the Pillar packed-query limit")
        if max(self.minimum, ceil(max(upper) * budget)) >= self.cache_class.MAX_LEN_SELECTED_KV_CACHE:
            raise ValueError("budget exceeds the per-request selection workspace")
        if sum(upper) >= min(self.cache_class.MAX_TOTAL_DRAFT_KV_LEN, self.cache_class.MAX_TOTAL_VERIFY_KV_LEN):
            raise ValueError("batch exceeds the Pillar workspace for the initial full-history draft")

    def _hook(self):
        log = self.profile_dir / f"batch-{self.batch_index:04d}.jsonl" if self.profile_dir else None
        if self.calibration is not None:
            controller = AnchoredWindowController(self.calibration, self.controller_config)
            return SpecSchedulerHook(controller, window=self.calibration.window, log_path=log)
        if log is not None:
            return SpecSchedulerHook(FixedController(self.method), window=self.draft_length + 1, log_path=log)
        return None

    def generate(self, batch, generation):
        validate_batch(batch)
        with self.lock, torch.inference_mode(), torch.random.fork_rng(devices=[self.device.index]), (
            ctx_torch_default(device=str(self.device), dtype=self.dtype)
        ):
            if not self.valid_policy:
                raise RuntimeError("rollout policy is unavailable after a failed update")
            self._check_workload(batch, generation)
            torch.cuda.synchronize(self.device)
            torch.cuda.default_generators[self.device.index].manual_seed(generation.seed)
            start = perf_counter()
            self.batch_index += 1
            is_sparse = self.method != DENSE
            hook = self._hook() if is_sparse else None
            scheduler_cls = PillarScheduler if is_sparse else DenseScheduler
            scheduler = scheduler_cls(
                self.pool, self.runner, max_batch_size=len(batch), eos_token_id=self.eos,
                admit_policy="oracle", async_cpu=False, tp_ranks=1, temperature=generation.temperature,
                enable_torch_profiler=False, profiler_result_dir=None, chunk_size=self.chunk_size,
                batch_policy="greedy", spec_stride=self.draft_length, budget_ratio=self.method,
                num_min_budget=self.minimum, kv_cache="pillar" if is_sparse else "full",
                **({"hook": hook} if is_sparse else {}),
            )
            requests = [Request(p.token_ids, generation.max_new_tokens) for p in batch]
            try:
                done = scheduler.run(requests.copy())
            finally:
                torch.cuda.synchronize(self.device)
                for request in requests:
                    if request.kv_cache_ptr is not None:
                        request.retire()
            elapsed = perf_counter() - start
            if self.pool.num_free_pages != self.pool.capacity:
                raise RuntimeError("scheduler leaked KV pages")
            if done != requests:
                raise RuntimeError("scheduler returned requests out of order")
            outputs = [
                completion(prompt, request.token_ids[request.len_input:], self.eos, generation, self.policy_version)
                for prompt, request in zip(batch, done, strict=True)
            ]
            decisions = ()
            if hook is not None:
                hook.finish({"policy_version": self.policy_version, "batch": self.batch_index})
                decisions = tuple(hook.decisions)
            route = "adaptive" if self.calibration is not None else self.method
            return Rollouts(outputs, elapsed, route, decisions)

    def update_policy(self, state, version):
        with self.lock:
            cfg = self.model.config
            mapping = policy_mapping(self.model.state_dict(), state, q_rows=cfg.num_qo_heads * cfg.head_dim,
                                     kv_rows=cfg.num_kv_heads * cfg.head_dim)
            self.valid_policy = False
            copy_policy(mapping)
            torch.cuda.synchronize(self.device)
            self.policy_version = version
            self.valid_policy = True
