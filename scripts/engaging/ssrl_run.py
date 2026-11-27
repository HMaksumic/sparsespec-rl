#!/usr/bin/env python3
"""Run SparseSpec's serve/run.py under our budget controller, with a per-iteration log.

    torchrun --standalone --nproc_per_node=1 ssrl_run.py <run.py args...>

Same arguments as run.py (they are passed through untouched and validated by run.py's
own parser). Our options come from the environment, so they can't collide:

  SSRL_POLICY    JSON: {"type": "fixed", "budget": 0.05}                (A..C; budget defaults
                 to --budget_ratio), {"type": "rotate", "budgets": [...], "period": 4}
                 (profiling), {"type": "adaptive", ...}                  (D, once calibrated)
  SSRL_WINDOW    iterations per controller decision (default 8 = one async draft cycle, k=6)
  SSRL_ITER_LOG  JSONL output: one row per iteration, then decisions, then a summary
  SSRL_DATASET   "dapo" to replace run.py's prompts with DAPO-Math-17k, chat-templated,
                 SSRL_GROUP (default 8) consecutive samples per prompt, as a GRPO rollout
                 batch would be; prompts drawn with SSRL_PROMPT_SEED (default 0) from
                 SSRL_DAPO_FILE (default $SSRL_SCRATCH/data/dapo_math17k_unique.jsonl,
                 written by scripts/prep_dapo.py: the HF dataset repeats each prompt ~100x).
                 Unset: run.py's own --dataset_name prompts, unchanged.

SparseSpec's checkout is not modified: SpecScheduler is patched in memory
(sparsespec_rl.sparsespec_hook), and the DAPO prompts are supplied through
datasets.load_dataset, which run.py's get_req_queue calls.
"""

from __future__ import annotations

import json
import os
import random
import runpy
import sys
import time
from pathlib import Path

from sparsespec_rl.controller.base import FixedController, RotatingController
from sparsespec_rl.sparsespec_hook import install

DAPO_REPO = "BytedTsinghua-SIA/DAPO-Math-17k"


def _arg(argv: list[str], name: str, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def make_controller_factory(policy: dict, argv: list[str]):
    kind = policy.get("type", "fixed")
    if kind == "fixed":
        budget = policy.get("budget")
        budget = float(_arg(argv, "--budget_ratio", 0.05)) if budget is None else budget
        return lambda: FixedController(budget)
    if kind == "rotate":
        return lambda: RotatingController(policy["budgets"], period=int(policy.get("period", 4)))
    if kind == "adaptive":  # (D): needs the latency fit from profiling runs first
        raise NotImplementedError("adaptive policy is not wired up yet: calibrate from profiling logs first")
    raise ValueError(f"unknown SSRL_POLICY type {kind!r}")


def dapo_prompts(tokenizer: str, n: int, group: int, seed: int, path: str) -> tuple[list[str], list[int]]:
    """n chat-templated prompt strings: ceil(n / group) distinct DAPO-Math problems (sampled
    with `seed` from the deduplicated file scripts/prep_dapo.py writes), each repeated
    `group` times consecutively, like one GRPO rollout batch. Also returns the problem ids."""
    from transformers import AutoTokenizer

    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    k = -(-n // group)
    if k > len(rows):
        raise ValueError(f"need {k} distinct prompts, {path} has {len(rows)}")
    picked = random.Random(seed).sample(rows, k=k)
    tok = AutoTokenizer.from_pretrained(tokenizer)
    out, ids = [], []
    for row in picked:
        text = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        out.extend([text] * group)
        ids.extend([row["id"]] * group)
    return out[:n], ids[:n]


def patch_dataset(argv: list[str]) -> dict:
    """Make run.py's get_req_queue load DAPO prompts. Returns what was done, for the log."""
    import datasets

    n = int(_arg(argv, "--num_requests"))
    group = int(os.environ.get("SSRL_GROUP", "8"))
    seed = int(os.environ.get("SSRL_PROMPT_SEED", "0"))
    path = os.environ.get("SSRL_DAPO_FILE") or os.path.join(os.environ["SSRL_SCRATCH"], "data", "dapo_math17k_unique.jsonl")
    # One tokenizer for every checkpoint (the base model's, = SSRL_MODEL): identical prompt token ids
    # across early/late checkpoints, so comparisons are matched. They share Qwen3's vocabulary.
    tokenizer = os.environ.get("SSRL_PROMPT_TOKENIZER") or os.environ.get("SSRL_MODEL") or _arg(argv, "--model_name")
    prompts, ids = dapo_prompts(tokenizer, n, group, seed, path)
    real = datasets.load_dataset

    def load_dataset(*a, **kw):  # run.py: dataset["train"][i % len(...)]["problem"]
        return {"train": [{"problem": p} for p in prompts]}

    datasets.load_dataset = load_dataset
    datasets._ssrl_real_load_dataset = real
    return {"dataset": "dapo", "repo": DAPO_REPO, "file": path, "prompt_tokenizer": tokenizer, "num_requests": n, "group": group,
            "prompt_seed": seed, "unique_prompts": len(set(ids)), "prompt_ids": sorted(set(ids))}


def main() -> int:
    argv = sys.argv[1:]
    serve = Path(os.environ["SSRL_SPARSESPEC_DIR"]) / "serve"
    run_py = serve / "run.py"
    policy = json.loads(os.environ.get("SSRL_POLICY", '{"type": "fixed"}'))
    window = int(os.environ.get("SSRL_WINDOW", "8"))
    log_path = os.environ.get("SSRL_ITER_LOG")
    meta = {"policy": policy, "window": window, "argv": argv, "started": time.time()}

    if os.environ.get("SSRL_DATASET") == "dapo":
        meta["workload"] = patch_dataset(argv)

    hooks: list = []
    if _arg(argv, "--kv_cache", "full") != "full":
        from serve.scheduler.spec_scheduler import SpecScheduler  # needs the GPU stack; import after env setup

        install(SpecScheduler, make_controller_factory(policy, argv), window=window, log_path=log_path, registry=hooks)

    sys.argv = [str(run_py), *argv]
    sys.path.insert(0, str(serve))
    try:
        runpy.run_path(str(run_py), run_name="__main__")
    finally:
        for h in hooks:
            s = h.finish(meta)
            print("SSRL_SUMMARY " + json.dumps({k: s[k] for k in ("controller", "iterations", "committed_tok_s",
                                                                  "decide_s", "by_budget")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
