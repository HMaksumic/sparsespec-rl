"""Small synchronous generation API. GPU dependencies are imported on construction."""

import math
import threading
import time
from dataclasses import dataclass


@dataclass
class Completion:
    completion_token_ids: list[int]
    finish_reason: str


@dataclass
class GenerationBatch:
    outputs: dict
    metrics: dict


def create_inference_backend(mode, model_path, **engine_config):
    """One single-GPU engine per process; prompts are {caller_key: token_ids}."""
    if mode == "sparsespec_fixed":
        from .sparsespec import SparseSpec
        engine = SparseSpec(model_path, **engine_config)
    elif mode == "vllm":
        from .vllm import VLLM
        engine = VLLM(model_path, **engine_config)
    else:
        raise ValueError("mode must be 'sparsespec_fixed' or 'vllm'")
    return InferenceBackend(engine)


class InferenceBackend:
    def __init__(self, engine):
        self._engine = engine
        self._lock = threading.Lock()
        self._ready = True

    def generate(self, prompts, num_samples=1, *, max_new_tokens=128,
                 temperature=1.0, seed=None):
        """Return outputs[key][sample_index]; no padding, masks, or log probabilities.

        EOS is included in tokens. seed=None advances the engine's RNG; an integer
        explicitly reseeds this call. Only temperature sampling is supported.
        """
        start = time.perf_counter()
        if type(num_samples) is not int or num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError("seed must be None or an integer in [0, 2**32)")
        keys, requests = [], []
        for key, tokens in prompts.items():
            tokens = list(tokens)
            if not tokens or any(type(t) is not int or t < 0 for t in tokens):
                raise ValueError("each prompt must contain nonnegative integer token IDs")
            keys.append(key)
            requests.extend([tokens] * num_samples)
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("generation or weight loading is already running")
        try:
            self._check_ready()
            if any(t >= self._engine.vocab_size for tokens in requests for t in tokens):
                raise ValueError("prompt token ID exceeds model vocabulary")
            completions, metrics = self._engine.generate(
                requests, max_new_tokens, temperature, seed
            ) if requests else ([], {})
            if len(completions) != len(requests):
                raise RuntimeError("engine returned an incomplete batch")
            if any(len(c.completion_token_ids) > max_new_tokens or c.finish_reason not in ("eos", "length")
                   or any(not 0 <= t < self._engine.vocab_size for t in c.completion_token_ids)
                   for c in completions):
                raise RuntimeError("engine returned invalid completion tokens or termination")
            outputs = {key: completions[i * num_samples:(i + 1) * num_samples]
                       for i, key in enumerate(keys)}
            count = sum(len(c.completion_token_ids) for c in completions)
            elapsed = time.perf_counter() - start
            metrics = {**metrics, "wall_s": elapsed, "output_tokens": count,
                       "output_tok_s": count / elapsed, "prompts": len(keys),
                       "completions": len(completions), "num_samples": num_samples,
                       "temperature": temperature, "max_new_tokens": max_new_tokens,
                       "seed": seed, "input_tokens": sum(map(len, requests)),
                       "eos_count": sum(c.finish_reason == "eos" for c in completions),
                       "length_count": sum(c.finish_reason == "length" for c in completions)}
            return GenerationBatch(outputs, metrics)
        finally:
            self._lock.release()

    def load_weights(self, weights_or_checkpoint):
        """Install a complete HF state_dict or local HF checkpoint directory.

        The caller owns delivery/versioning. A failed update blocks generation
        until a complete valid update succeeds.
        """
        from .weights import read_weights
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("generation or weight loading is already running")
        try:
            if self._engine is None:
                raise RuntimeError("inference_backend is closed")
            start = time.perf_counter()
            weights = read_weights(weights_or_checkpoint)
            self._engine.validate_weights(weights)
            self._ready = False
            self._engine.load_weights(weights)
            self._ready = True
            return {"load_weights_s": time.perf_counter() - start}
        finally:
            self._lock.release()

    def _check_ready(self):
        if self._engine is None or not self._ready:
            raise RuntimeError("inference_backend is closed or needs a complete weight reload")

    def close(self):
        with self._lock:
            if self._engine is not None:
                self._engine.close()
                self._engine = None
