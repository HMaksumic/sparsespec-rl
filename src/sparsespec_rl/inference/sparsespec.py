"""Use the pinned upstream helper with patches/sparsespec-persistent.patch."""

import gc
import inspect
import time

from .weights import sparsespec_weights, validate_weights, weight_schema
from .backend import Completion


class SparseSpec:
    def __init__(self, model_path, *, budget_ratio=0.05, max_batch_size=32,
                 max_mem_per_rank=8, cuda_graph=True, async_cpu=False, spec_stride=6,
                 max_model_len=4096):
        import torch
        from serve.run import run_inference
        if "runtime" not in inspect.signature(run_inference).parameters:
            raise RuntimeError("Apply patches/sparsespec-persistent.patch to the pinned SparseSpec checkout first")
        if not 0 < budget_ratio <= 1 or not 1 <= spec_stride <= 15 or max_batch_size < 1 or max_model_len < 1:
            raise ValueError("invalid budget, spec_stride, or max_batch_size")
        self.torch, self.run = torch, run_inference
        self.runtime = {}
        self.schema, self.tied = weight_schema(model_path)
        self.vocab_size = self.schema["model.embed_tokens.weight"][0]
        self.config = dict(model_name=str(model_path), tp_ranks=1, kv_cache="pillar",
                           admit_policy="oracle", dtype="bfloat16", num_min_budget=128,
                           budget_ratio=budget_ratio, spec_stride=spec_stride,
                           max_batch_size=max_batch_size, max_mem_per_rank=max_mem_per_rank,
                           cuda_graph=cuda_graph, async_cpu=async_cpu, clip_length=max_model_len)
        start = time.perf_counter()
        self._run([])
        self.load_s = time.perf_counter() - start

    def _run(self, requests, **sampling):
        device, dtype = self.torch.get_default_device(), self.torch.get_default_dtype()
        try:
            return self.run(requests, runtime=self.runtime, seed=None, **self.config, **sampling)
        finally:
            self.torch.set_default_device(device)
            self.torch.set_default_dtype(dtype)

    def generate(self, prompts, max_tokens, temperature, seed):
        from serve.request.request import Request
        from serve.utils import setup_seed
        if seed is not None:
            setup_seed(seed)
        requests = [Request(tokens, max_tokens) for tokens in prompts]
        limit = min(self.config["clip_length"], self.runtime["model"].model.config.max_position_embeddings)
        if any(len(tokens) + max_tokens + self.config["spec_stride"] + 1 > limit for tokens in prompts):
            raise ValueError("prompt + output + speculative headroom exceeds model context")
        if any(len(tokens) + max_tokens + self.config["spec_stride"] + 1 >= self.runtime["kv_pool"].capacity for tokens in prompts):
            raise ValueError("request cannot fit in the KV pool; reduce max_new_tokens or increase max_mem_per_rank")
        self.torch.cuda.reset_peak_memory_stats()
        try:
            finished = self._run(requests.copy(), temperature=temperature)
            finished.sort(key=lambda r: r.request_id)
            completions = []
            eos = self.runtime["eos_token_ids"]
            for r in finished:
                tokens = list(r.token_ids[r.len_input:r.len_input + max_tokens])
                if any(t < 0 for t in tokens):
                    raise RuntimeError("SparseSpec returned an uncommitted dummy token")
                stop = next((i for i, t in enumerate(tokens) if t in eos), None)
                completions.append(Completion(tokens if stop is None else tokens[:stop + 1],
                                              "length" if stop is None else "eos"))
            return completions, {**self.runtime["metrics"], "backend": "sparsespec_fixed",
                "model_load_s": self.load_s, "peak_gpu_memory_bytes": self.torch.cuda.max_memory_allocated(),
                **{k: v for k, v in self.config.items() if k != "model_name"}}
        finally:
            for request in requests:
                if request.kv_cache_ptr is not None:
                    request.retire()

    def validate_weights(self, weights):
        validate_weights(weights, self.schema, self.tied)

    def load_weights(self, weights):
        with self.torch.inference_mode():
            self.runtime["model"].model.load_state_dict(sparsespec_weights(weights), strict=True)
            self.torch.cuda.synchronize()

    def close(self):
        # Upstream cache metadata is process-global; use a fresh process to switch engines.
        self.runtime.clear()
        gc.collect()
        self.torch.cuda.empty_cache()
