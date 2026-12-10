"""Small synchronous generation API. GPU dependencies are imported on construction."""

from __future__ import annotations

import threading
import time
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TYPE_CHECKING

from ..results import json_compatible

if TYPE_CHECKING:
    from torch import Tensor
    from .sparsespec import SparseSpec
    from .vllm import VLLM


@dataclass
class Response:
    """One unpadded response; the trainer consumes IDs and interprets termination."""
    response_token_ids: list[int]
    finish_reason: Literal["eos", "length"]


@dataclass
class GenerationBatch:
    """Caller-keyed sample groups plus measurements for this generation call."""
    outputs: dict[Hashable, list[Response]]
    metrics: dict[str, Any]


def create_inference_backend(mode: str, model_path: str | Path,
                             **engine_config: Any) -> InferenceBackend:
    """One single-GPU engine per process; prompts are {caller_key: token_ids}."""
    engine: SparseSpec | VLLM
    if mode in ("sparsespec_fixed", "sparsespec_adaptive", "sparsespec_dense"):
        from .sparsespec import SparseSpec
        engine = SparseSpec(model_path, mode=mode, **engine_config)
    elif mode == "vllm":
        from .vllm import VLLM
        engine = VLLM(model_path, **engine_config)
    else:
        raise ValueError("mode must be sparsespec_fixed, sparsespec_adaptive, sparsespec_dense, or vllm")
    return InferenceBackend(engine)


class InferenceBackend:
    """Shared trainer-facing API around one resident engine.

    This layer owns sample regrouping, serialization of model access, and raw
    metrics. Adapters own native execution and weight layouts.
    """
    def __init__(self, engine: SparseSpec | VLLM) -> None:
        self._engine: SparseSpec | VLLM | None = engine
        self._lock = threading.Lock()
        self._ready = True

    def generate(self, prompts: Mapping[Hashable, Sequence[int]], num_samples: int = 1,
                 *, max_new_tokens: int = 128, temperature: float = 1.0,
                 seed: int | None = None) -> GenerationBatch:
        """Return outputs[key][sample_index]; no padding, masks, or log probabilities.

        EOS is included in tokens. seed=None advances the engine's RNG; an integer
        explicitly reseeds this call. Only temperature sampling is supported.
        Callers supply nonempty prompts, positive counts, nonnegative finite
        temperature, and a seed in [0, 2**32) or None.
        """
        start = time.perf_counter()
        keys, requests = [], []
        # Flatten prompt-major/sample-minor so native request order can be mapped
        # back to the caller's keys without retokenizing or guessing associations.
        for key, tokens in prompts.items():
            tokens = list(tokens)
            keys.append(key)
            requests.extend([tokens] * num_samples)
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("generation or weight loading is already running")
        try:
            engine = self._check_ready()
            responses, metrics = engine.generate(
                requests, max_new_tokens, temperature, seed
            ) if requests else ([], {})
            # Reconstruct exactly G responses per input key, including duplicate
            # prompt texts supplied under different keys by the GRPO caller.
            outputs = {key: responses[i * num_samples:(i + 1) * num_samples]
                       for i, key in enumerate(keys)}
            count = sum(len(c.response_token_ids) for c in responses)
            elapsed = time.perf_counter() - start
            metrics = {**metrics, "wall_s": elapsed, "output_tokens": count,
                       "output_tok_s": count / elapsed, "prompts": len(keys),
                       "responses": len(responses), "num_samples": num_samples,
                       "temperature": temperature, "max_new_tokens": max_new_tokens,
                       "seed": seed, "input_tokens": sum(map(len, requests)),
                       "eos_count": sum(c.finish_reason == "eos" for c in responses),
                       "length_count": sum(c.finish_reason == "length" for c in responses)}
            # Use one backend-provided timing origin per call. A group finishes
            # when its last sample finishes; unavailable request timing stays None.
            request_metrics = {r['request_id']: r for r in metrics.get('requests', [])}
            metrics['groups'] = []
            for i, key in enumerate(keys):
                rows = [request_metrics.get(j, {}) for j in range(i * num_samples, (i + 1) * num_samples)]
                latencies = [r.get('latency_s') for r in rows]
                metrics['groups'].append({
                    'prompt_key': str(key),
                    'prompt_index': i,
                    'latency_s': max(latencies) if all(t is not None for t in latencies) else None,
                    'ttft_s': [r.get('ttft_s') for r in rows]})
            return GenerationBatch(outputs, json_compatible(metrics))
        finally:
            self._lock.release()

    def load_weights(self, weights_or_checkpoint: Mapping[str, Tensor] | str | Path) -> dict[str, float]:
        """Install a complete HF state_dict or local HF checkpoint directory.

        The caller owns delivery/versioning. Validation failures leave the previous
        model usable. Once installation begins, a failure blocks generation until
        a complete valid update succeeds.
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
            # Validation has not touched the resident model. From here an engine
            # may copy only some tensors before failing, so never generate from a
            # possibly mixed A/B snapshot until a full reload acknowledges success.
            self._ready = False
            self._engine.load_weights(weights)
            self._ready = True
            return {"load_weights_s": time.perf_counter() - start}
        finally:
            self._lock.release()

    def _check_ready(self) -> SparseSpec | VLLM:
        if self._engine is None or not self._ready:
            raise RuntimeError("inference_backend is closed or needs a complete weight reload")
        return self._engine

    def close(self) -> None:
        """Wait for model access to finish and release the adapter once."""
        with self._lock:
            if self._engine is not None:
                self._engine.close()
                self._engine = None
