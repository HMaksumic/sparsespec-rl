"""Synthetic GRPO-style request sets: groups of samples per prompt, long-tailed outputs.

Exact speculative sampling preserves the output distribution, so all configurations
can be compared on the *same* request set (same prompt and output lengths). That is the
simulator's version of "matched comparisons".
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class RequestSpec:
    request_id: int
    prompt_tokens: int
    output_tokens: int


def sample_requests(
    n_prompts: int,
    group_size: int,
    seed: int,
    *,
    prompt_median: int = 200,
    output_median: int = 2048,
    output_sigma: float = 0.8,
    max_output: int = 8192,
    min_output: int = 16,
) -> list[RequestSpec]:
    rng = random.Random(seed)
    out = []
    for p in range(n_prompts):
        prompt = max(16, int(prompt_median * math.exp(rng.gauss(0.0, 0.4))))
        for g in range(group_size):
            length = int(output_median * math.exp(rng.gauss(0.0, output_sigma)))
            out.append(RequestSpec(p * group_size + g, prompt, min(max_output, max(min_output, length))))
    return out
