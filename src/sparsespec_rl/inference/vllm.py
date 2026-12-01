"""Ordinary single-GPU vLLM, sharing the same tokens-in/tokens-out API."""

import gc
import logging
import time
from functools import partial

from .weights import validate_weights, weight_schema
from .backend import Completion


def _load_model_weights(model, weights):
    import torch
    with torch.inference_mode():
        model.load_weights(weights.items())
        torch.cuda.synchronize()


def _memory(worker, reset=False):
    import torch
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return torch.cuda.max_memory_allocated()


class VLLM:
    def __init__(self, model_path, *, max_model_len=4096, gpu_memory_utilization=0.25,
                 enforce_eager=False):
        logger = logging.getLogger(__name__)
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
                           enforce_eager=enforce_eager)

    def generate(self, prompts, max_tokens, temperature, seed):
        from vllm import SamplingParams
        self.llm.collective_rpc(partial(_memory, reset=True))
        # Distinct streams for repeated prompts, even with an explicit batch seed.
        params = [SamplingParams(n=1, max_tokens=max_tokens, temperature=temperature,
                  top_p=1.0, top_k=-1, min_p=0.0,
                  seed=None if seed is None else (seed + i) % 2**32,
                  stop_token_ids=self.eos_token_ids, include_stop_str_in_output=True)
                  for i in range(len(prompts))]
        rows = self.llm.generate([{"prompt_token_ids": tokens} for tokens in prompts],
                                 params, use_tqdm=False)
        return [Completion(list(r.outputs[0].token_ids),
                           "length" if r.outputs[0].finish_reason == "length" else "eos")
                for r in rows], {"backend": "vllm", "model_load_s": self.load_s,
                    "peak_gpu_memory_bytes": max(self.llm.collective_rpc(_memory)), **self.config}

    def validate_weights(self, weights):
        validate_weights(weights, self.schema, self.tied)

    def load_weights(self, weights):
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
