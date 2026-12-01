#!/usr/bin/env python3
"""Run SparseSpec's serve/run.py under our budget controller, with a per-iteration log.

    torchrun --standalone --nproc_per_node=1 ssrl_run.py <run.py args...>

Same arguments as run.py (they are passed through untouched and validated by run.py's
own parser). Our options come from the environment, so they can't collide:

  SSRL_POLICY    JSON: {"type": "fixed", "budget": 0.05}                (A..C; budget defaults
                 to --budget_ratio), {"type": "rotate", "budgets": [...], "period": 4}
                 (profiling), {"type": "adaptive", "model": "<calibration json>", "budgets": [...]}
                 (D, v1), {"type": "anchored", "model": "<calibration json>", <AnchoredConfig fields>}
                 (D, v2), {"type": "shadow", "inner": <policy>, "budget": 0.05} (decides with the
                 inner policy but runs the fixed budget)
  SSRL_WINDOW    iterations per controller decision (default 8 = one async draft cycle, k=6)
  SSRL_HOOK      "fast" (default), "legacy" (the original six-pass snapshot) or "none" (nothing
                 patched, fixed budget only: stock SparseSpec on the same prompts)
  SSRL_SYNC_TIMER  "0" disables timing the host's waits on the GPU (stream_forward.synchronize)
  SSRL_ITER_LOG  JSONL output: one row per iteration, then decisions, then a summary
  SSRL_DATASET   "dapo" to replace run.py's prompts with DAPO-Math-17k, chat-templated,
                 SSRL_GROUP (default 8) consecutive samples per prompt, as a GRPO rollout
                 batch would be; prompts drawn with SSRL_PROMPT_SEED (default 0) from
                 SSRL_DAPO_FILE (default $SSRL_SCRATCH/data/dapo_math17k_unique.jsonl,
                 written by scripts/prep_dapo.py: the HF dataset repeats each prompt ~100x).
                 Unset: run.py's own --dataset_name prompts, unchanged.
  SSRL_PROMPT_FILE  JSONL of {"text": ...}: use these prompt strings verbatim (already templated,
                 e.g. a prompt plus an 8K-token continuation, scripts/make_bundles.py), in file order.
  SSRL_IGNORE_EOS  "1": requests stop only at --clip_length new tokens (fixed-length timing, as in
                 the S3R paper's budget sweep).
  SSRL_MAX_DRAFT_KV  int: size of SparseSpec's draft-KV index buffer (PillarCachePtr.MAX_TOTAL_DRAFT_KV_LEN,
                 131,072 at 5c9616c). Budgets s >= 0.2 at B = 64, S = 8K need more; with asserts off
                 (PYTHONOPTIMIZE) an overflow would not be caught, so the runner sizes it from the plan.

SparseSpec's checkout is not modified: SpecScheduler is patched in memory
(sparsespec_rl.sparsespec_hook), and the DAPO prompts are supplied through
datasets.load_dataset, which run.py's get_req_queue calls.
"""

from __future__ import annotations

import dataclasses
import json
import os
import random
import runpy
import sys
import time
from pathlib import Path

from sparsespec_rl.controller.base import FixedController, RotatingController, ShadowController
from sparsespec_rl.sparsespec_hook import IMPLS, install, install_dense, install_sync_timer

DAPO_REPO = "BytedTsinghua-SIA/DAPO-Math-17k"
HOOKS = (*IMPLS, "none")
SUMMARY_KEYS = ("controller", "iterations", "committed_tok_s", "decide_s", "by_budget", "overhead", "hook",
                "controller_stats")


def _arg(argv: list[str], name: str, default=None):
    """The value argparse will use: the last occurrence. The runner appends plan flags (e.g. the
    paper's --num_min_budget 192) after COMMON_FLAGS' defaults."""
    for i in range(len(argv) - 2, -1, -1):
        if argv[i] == name:
            return argv[i + 1]
    return default


def _calibration(policy: dict) -> Path:
    path = Path(policy["model"])
    return path if path.is_absolute() else Path(__file__).resolve().parents[2] / path


def hook_impl(spec: str | None) -> str:
    impl = spec or "fast"
    if impl not in HOOKS:
        raise ValueError(f"SSRL_HOOK must be one of {HOOKS}, got {spec!r}")
    return impl


def make_controller_factory(policy: dict, argv: list[str]):
    kind = policy.get("type", "fixed")
    if kind == "fixed":
        budget = policy.get("budget")
        budget = float(_arg(argv, "--budget_ratio", 0.05)) if budget is None else budget
        return lambda: FixedController(budget)
    if kind == "rotate":
        return lambda: RotatingController(policy["budgets"], period=int(policy.get("period", 4)))
    if kind == "adaptive":  # (D, v1): WindowAdaptiveController from a calibration file (scripts/fit_window_model.py)
        from sparsespec_rl.controller.window import WindowAdaptiveController, WindowModel

        path = _calibration(policy)
        budgets = policy.get("budgets", [0.03, 0.05, 0.10])
        kw = {k: policy[k] for k in ("explore_every", "explore_max_regret", "alpha_halflife", "refit_every") if k in policy}
        return lambda: WindowAdaptiveController(WindowModel.load(path), budgets, **kw)
    if kind == "anchored":  # (D, v2): AnchoredWindowController on a frozen calibration
        from sparsespec_rl.controller.anchored import AnchoredConfig, AnchoredWindowController
        from sparsespec_rl.controller.window import WindowModel

        path = _calibration(policy)
        tunable = {f.name for f in dataclasses.fields(AnchoredConfig)}
        cfg = AnchoredConfig(**{k: v for k, v in policy.items() if k in tunable})
        # The run's own k and floor: calibration files fit before --num_min_budget existed say 128.
        k = int(_arg(argv, "--spec_stride", 0)) or None
        floor = int(_arg(argv, "--num_min_budget", 0)) or None
        return lambda: AnchoredWindowController(WindowModel.load(path), cfg, k=k, num_min_budget=floor)
    if kind == "shadow":  # overhead ladder: the inner policy decides, a fixed budget runs
        inner = make_controller_factory(policy["inner"], argv)
        budget = policy.get("budget")
        budget = float(_arg(argv, "--budget_ratio", 0.05)) if budget is None else budget
        return lambda: ShadowController(inner(), budget)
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


def read_prompt_file(path: str, n: int) -> list[str]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if len(rows) < n:
        raise ValueError(f"{path} has {len(rows)} prompts, --num_requests is {n}")
    return [r["text"] for r in rows[:n]]


def patch_prompt_file(argv: list[str], path: str) -> dict:
    """Make run.py's get_req_queue load the prompt strings of `path` verbatim."""
    import datasets

    n = int(_arg(argv, "--num_requests"))
    prompts = read_prompt_file(path, n)
    datasets.load_dataset = lambda *a, **kw: {"train": [{"problem": p} for p in prompts]}
    return {"dataset": "prompt_file", "file": path, "num_requests": n}


def patch_ignore_eos(base_scheduler_cls) -> None:
    """Requests then end only at their output length (BaseScheduler.__init__ is the one place
    eos_token_id is stored; SpecScheduler inherits it)."""
    orig_init = base_scheduler_cls.__init__

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        self.eos_token_id = []

    base_scheduler_cls.__init__ = __init__


def main() -> int:
    argv = sys.argv[1:]
    serve = Path(os.environ["SSRL_SPARSESPEC_DIR"]) / "serve"
    run_py = serve / "run.py"
    policy = json.loads(os.environ.get("SSRL_POLICY", '{"type": "fixed"}'))
    window = int(os.environ.get("SSRL_WINDOW", "8"))
    log_path = os.environ.get("SSRL_ITER_LOG")
    impl = hook_impl(os.environ.get("SSRL_HOOK"))
    if impl == "none" and policy.get("type", "fixed") != "fixed":
        raise ValueError("SSRL_HOOK=none runs stock SparseSpec, which only supports a fixed budget")
    meta = {"policy": policy, "window": window, "argv": argv, "started": time.time(), "hook": {"impl": impl}}

    if os.environ.get("SSRL_DATASET") == "dapo":
        meta["workload"] = patch_dataset(argv)
    elif os.environ.get("SSRL_PROMPT_FILE"):
        meta["workload"] = patch_prompt_file(argv, os.environ["SSRL_PROMPT_FILE"])
    if os.environ.get("SSRL_MAX_DRAFT_KV"):
        from serve.request.kv_cache_ptr.pillar import PillarCachePtr  # run.py imports it by this path too

        PillarCachePtr.MAX_TOTAL_DRAFT_KV_LEN = int(os.environ["SSRL_MAX_DRAFT_KV"])
        meta["max_draft_kv"] = PillarCachePtr.MAX_TOTAL_DRAFT_KV_LEN
    if os.environ.get("SSRL_IGNORE_EOS") == "1":
        from serve.scheduler.scheduler import BaseScheduler

        patch_ignore_eos(BaseScheduler)
        meta["ignore_eos"] = True

    hooks: list = []
    if impl != "none":
        if _arg(argv, "--kv_cache", "full") != "full":
            from serve.scheduler.spec_scheduler import SpecScheduler  # needs the GPU stack; import after env setup

            install(SpecScheduler, make_controller_factory(policy, argv), window=window, log_path=log_path,
                    registry=hooks, impl=impl)
        else:  # dense: no controller, but the same per-iteration log (dense time vs (B, M) for the fallback)
            from serve.scheduler.scheduler import BaseScheduler

            install_dense(BaseScheduler, log_path=log_path, registry=hooks, impl=impl)
        if os.environ.get("SSRL_SYNC_TIMER", "1") != "0":
            meta["hook"]["sync_timer"] = install_sync_timer()

    sys.argv = [str(run_py), *argv]
    sys.path.insert(0, str(serve))
    try:
        runpy.run_path(str(run_py), run_name="__main__")
    finally:
        if impl == "none":  # the runner expects a summary line from every ssrl launch
            print("SSRL_SUMMARY " + json.dumps({"controller": "none", "hook": meta["hook"]}), flush=True)
        for h in hooks:
            s = h.finish(meta)
            print("SSRL_SUMMARY " + json.dumps({k: s.get(k) for k in SUMMARY_KEYS}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
