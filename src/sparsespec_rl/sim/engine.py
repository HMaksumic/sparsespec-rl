"""A request-level rollout simulator implementing :class:`EngineAdapter`.

Each active request has a context length and a remaining output length. In a
speculative round every request draws its accepted-draft count from a truncated
geometric distribution with the model's per-token acceptance at *its own* context,
then commits accepted + 1 tokens (the correction or bonus token). In a dense round
every request commits one token per AR step. Finished requests leave the batch, and
queued ones are admitted at round boundaries up to ``max_concurrency``, as continuous
batching does. That is what makes B and M drift during a rollout.

Randomness: each request has its own RNG stream, seeded from (seed, request_id), and
timing noise has a separate stream. So a run is fully determined by its seed and the
controller's choices.
"""

from __future__ import annotations

import math
import random
from collections import deque
from typing import Sequence

from ..controller.budget import total_retained_tokens
from ..types import Budget, RoundResult, WorkloadState, is_dense, validate_budget
from .model import OutcomeModel
from .workload import RequestSpec


class SimulatedEngine:
    def __init__(
        self,
        requests: Sequence[RequestSpec],
        model: OutcomeModel,
        *,
        max_concurrency: int = 256,
        seed: int = 0,
        dense_steps_per_round: int | None = None,
        timing_noise: float = 0.0,
    ):
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.model = model
        self.k = model.k
        self.max_concurrency = max_concurrency
        self.dense_steps_per_round = dense_steps_per_round or (model.k + 1)
        self.timing_noise = timing_noise
        self.seed = seed
        self._pending = deque(sorted(requests, key=lambda q: q.request_id))
        self._active: list[list[int]] = []  # [request_id, context_tokens, remaining_output]
        self._rngs: dict[int, random.Random] = {}
        self._timing_rng = random.Random(seed * 1_000_003 + 999_983)
        self._budget: Budget | None = None
        self.total_output_tokens = sum(q.output_tokens for q in requests)
        self._admit()

    # -- helpers --------------------------------------------------------------------
    def _admit(self) -> None:
        while self._pending and len(self._active) < self.max_concurrency:
            q = self._pending.popleft()
            self._active.append([q.request_id, q.prompt_tokens, q.output_tokens])
            self._rngs[q.request_id] = random.Random(self.seed * 1_000_003 + q.request_id)

    def _noise(self) -> float:
        return math.exp(self._timing_rng.gauss(0.0, self.timing_noise)) if self.timing_noise > 0 else 1.0

    def _kv(self) -> int:
        return sum(a[1] for a in self._active)

    def _accepted(self, rid: int, alpha: float) -> int:
        if alpha >= 1.0:
            return self.k
        if alpha <= 0.0:
            return 0
        u = 1.0 - self._rngs[rid].random()  # (0, 1]
        return min(self.k, int(math.log(u) / math.log(alpha)))

    def _retire(self) -> None:
        self._active = [a for a in self._active if a[2] > 0]
        self._admit()

    # -- EngineAdapter --------------------------------------------------------------
    def done(self) -> bool:
        return not self._active and not self._pending

    def state(self, round_index: int) -> WorkloadState:
        contexts = tuple(a[1] for a in self._active)
        return WorkloadState(round_index, len(contexts), sum(contexts), contexts)

    def set_budget(self, budget: Budget) -> float:
        budget = validate_budget(budget)
        t = self.model.switch_time(self._budget, budget) * self._noise()
        self._budget = budget
        return t

    def run_round(self, round_index: int) -> RoundResult:
        if self._budget is None:
            raise RuntimeError("set_budget must be called before the first round")
        B, M = len(self._active), self._kv()
        if is_dense(self._budget):
            t, committed, steps = 0.0, 0, 0
            for _ in range(self.dense_steps_per_round):
                if not self._active:
                    break
                t += self.model.dense_step_time(len(self._active), self._kv()) * self._noise()
                for a in self._active:
                    a[1] += 1
                    a[2] -= 1
                committed += len(self._active)
                steps += 1
                self._active = [a for a in self._active if a[2] > 0]
            self._admit()
            return RoundResult(round_index, self._budget, B, M, committed, t_dense_s=t, dense_steps=steps)

        s = float(self._budget)
        draft_kv = total_retained_tokens(s, (a[1] for a in self._active), self.model.num_min_budget)
        t_draft = self.k * self.model.draft_step_time(B, draft_kv) * self._noise()
        t_verify = self.model.verify_time(B, M) * self._noise()
        committed = accepted = 0
        for a in self._active:
            n = self._accepted(a[0], self.model.acceptance(s, a[1]))
            c = min(n + 1, a[2])
            a[1] += c
            a[2] -= c
            committed += c
            accepted += min(n, c)
        self._retire()
        return RoundResult(
            round_index,
            self._budget,
            B,
            M,
            committed,
            t_draft_s=t_draft,
            t_verify_s=t_verify,
            drafted_tokens=self.k * B,
            accepted_tokens=accepted,
            draft_kv_tokens=draft_kv,
        )
