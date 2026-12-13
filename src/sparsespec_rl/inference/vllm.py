"""Ordinary single-GPU vLLM, sharing the same tokens-in/tokens-out API."""

import gc
import logging
import os
import time
from functools import partial
from typing import Any

from .weights import validate_weights, weight_schema
from .backend import Response


def _load_model_weights(model, weights):
    """Run inside vLLM's model worker and acknowledge only after device copies finish."""
    import torch
    with torch.inference_mode():
        model.load_weights(weights.items())
        torch.cuda.synchronize()


def _memory(worker, reset=False):
    """Read/reset memory in the process owning GPU allocations, not the API client."""
    import torch
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return torch.cuda.max_memory_allocated()


class VLLM:
    """Persistent vLLM adapter; InferenceBackend serializes public model access."""
    def __init__(self, model_path, *, max_model_len=4096, gpu_memory_utilization=0.25,
                 enforce_eager=False, max_num_seqs=256):
        logger = logging.getLogger(__name__)
        # V1 serializes our trusted local memory/weight callbacks across workers.
        # Set this before importing vLLM and spawning its engine process.
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        logger.info("vLLM local callback serialization: %s",
                    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"])
        logger.info("vLLM stage: import torch and LLM")
        import torch
        from vllm import LLM
        self.torch = torch
        logger.info("vLLM stage: build metadata-only weight schema")
        self.schema, self.tied = weight_schema(model_path)
        self.vocab_size = self.schema["model.embed_tokens.weight"][0]
        start = time.perf_counter()
        logger.info("vLLM stage: construct LLM (%s)", LLM.__module__)
        self.llm = LLM(model=str(model_path), dtype="bfloat16", tensor_parallel_size=1,
                       max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                       enforce_eager=enforce_eager, enable_prefix_caching=False,
                       max_num_seqs=max_num_seqs,
                       generation_config="vllm")
        logger.info("vLLM stage: LLM initialized")
        tokenizer = self.llm.get_tokenizer()
        self.eos_token_ids = sorted({t for t in [tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|endoftext|>"),
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
            tokenizer.convert_tokens_to_ids("<\uff5cend\u2581of\u2581sentence\uff5c>")]
            if t is not None and t >= 0})
        self.load_s = time.perf_counter() - start
        self.config = dict(max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                           enforce_eager=enforce_eager, max_num_seqs=max_num_seqs)

    def generate(self, prompts: list[list[int]], max_tokens: int, temperature: float,
                 seed: int | None) -> tuple[list[Response], dict[str, Any]]:
        """Use native batching with one request per flattened prompt/sample pair."""
        from vllm import SamplingParams
        self.llm.collective_rpc(partial(_memory, reset=True))
        # Distinct streams for repeated prompts, even with an explicit batch seed.
        # Keep extra sampling filters disabled: the common API currently exposes
        # temperature only, which must describe the same target distribution.
        params = [SamplingParams(n=1, max_tokens=max_tokens, temperature=temperature,
                  top_p=1.0, top_k=-1, min_p=0.0,
                  seed=None if seed is None else (seed + i) % 2**32,
                  stop_token_ids=self.eos_token_ids, include_stop_str_in_output=True)
                  for i in range(len(prompts))]
        rows = self.llm.generate([{"prompt_token_ids": tokens} for tokens in prompts],
                                 params, use_tqdm=False)
        # Native timing metadata is optional. Convert all rows to one arrival-time
        # origin for group aggregation, preserving None when a field is unavailable.
        origins = [getattr(getattr(row, 'metrics', None), 'arrival_time', None) for row in rows]
        origin = min((t for t in origins if t is not None), default=None)
        request_metrics = []
        for i, row in enumerate(rows):
            timing = getattr(row, 'metrics', None)
            first = getattr(timing, 'first_token_time', None)
            finished = getattr(timing, 'finished_time', None)
            request_metrics.append(dict(request_id=i,
                ttft_s=first - origin if first is not None and origin is not None else None,
                latency_s=finished - origin if finished is not None and origin is not None else None))
        return [Response(list(r.outputs[0].token_ids),
                           "length" if r.outputs[0].finish_reason == "length" else "eos")
                for r in rows], {"backend": "vllm", "model_load_s": self.load_s,
                    "requests": request_metrics, "timing_origin": "first vLLM request arrival",
                    "peak_gpu_memory_bytes": max(self.llm.collective_rpc(_memory)), **self.config}

    def validate_weights(self, weights):
        validate_weights(weights, self.schema, self.tied)

    def load_weights(self, weights):
        """Send a full snapshot to native model workers between generation calls."""
        # CPU tensors are also safe when vLLM executes the callable in a worker process.
        weights = {k: v.detach().cpu() for k, v in weights.items()}
        self.llm.apply_model(partial(_load_model_weights, weights=weights))
        self.llm.reset_prefix_cache()

    def close(self):
        # The pinned fork always uses V1; its core client owns the worker process.
        self.llm.llm_engine.engine_core.shutdown()
        del self.llm
        gc.collect()
        self.torch.cuda.empty_cache()
