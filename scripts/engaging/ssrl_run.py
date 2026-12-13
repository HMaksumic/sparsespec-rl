#!/usr/bin/env python3
"""Run SparseSpec's serve/run.py under our budget controller, with a per-iteration log.

    torchrun --standalone --nproc_per_node=1 ssrl_run.py <run.py args...>

Same arguments as run.py (they are passed through untouched and validated by run.py's
own parser). Our options come from the environment, so they can't collide:

  SSRL_POLICY    JSON: {"type": "fixed", "budget": 0.05}                (A..C; budget defaults
                 to --budget_ratio), {"type": "rotate", "budgets": [...], "period": 4}
                 (profiling), {"type": "adaptive", "model": "<calibration json>", "budgets": [...]}
                 (D, v1), {"type": "anchored", "model": "<calibration json>", <AnchoredConfig fields>} (D, v2)
  SSRL_WINDOW    iterations per controller decision (default 8 = one async draft cycle, k=6;
                 the runner sets k + 2 for other --spec_stride values)
  SSRL_K_POLICY  JSON: {"type": "shadow", "model": "<k_model json>" (optional), <KConfig fields>}: a
                 draft-length controller that decides k every window and logs it (k_decision rows)
                 without changing the engine's --spec_stride. Unset: no k controller.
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
  SSRL_OPTS      JSON of sparsespec_rl.optim.OptConfig fields: throughput optimizations, e.g.
                 {"graph_buckets": "fine", "mirror_gib": 127, "verify_kv": 524288, "score_share": 2,
                 "large_graphs": true}. Buffer guards are always installed for sparse runs.
  SSRL_SMOKE_CHECKS  "1": exit non-zero unless acceptance and GPU memory headroom are sane (smoke cells).
  SSRL_PROBE     JSON of sparsespec_rl.probe.ProbeConfig fields: measurement probes (layer selection overlap,
                 kernel traces), written to --result_dir. They slow the run: don't read throughput from them.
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

from sparsespec_rl.controller.base import FixedController, RotatingController
from sparsespec_rl.sparsespec_hook import install, install_dense, install_sync_timer

DAPO_REPO = "BytedTsinghua-SIA/DAPO-Math-17k"


def _arg(argv: list[str], name: str, default=None):
    """The value argparse uses: the last occurrence (the runner appends plan flags, e.g. the paper's
    --num_min_budget 192, after COMMON_FLAGS' defaults)."""
    for i in range(len(argv) - 2, -1, -1):
        if argv[i] == name:
            return argv[i + 1]
    return default


def make_controller_factory(policy: dict, argv: list[str]):
    kind = policy.get("type", "fixed")
    if kind == "fixed":
        budget = policy.get("budget")
        budget = float(_arg(argv, "--budget_ratio", 0.05)) if budget is None else budget
        return lambda: FixedController(budget)
    if kind == "rotate":
        return lambda: RotatingController(policy["budgets"], period=int(policy.get("period", 4)))
    if kind == "adaptive":  # (D): WindowAdaptiveController from a calibration file (scripts/fit_window_model.py)
        from sparsespec_rl.controller.window import WindowAdaptiveController, WindowModel

        path = Path(policy["model"])
        path = path if path.is_absolute() else Path(__file__).resolve().parents[2] / path
        budgets = policy.get("budgets", [0.03, 0.05, 0.10])
        kw = {k: policy[k] for k in ("explore_every", "explore_max_regret", "alpha_halflife", "refit_every") if k in policy}
        return lambda: WindowAdaptiveController(WindowModel.load(path), budgets, **kw)
    if kind == "anchored":  # (D, v2): AnchoredWindowController on the same calibration file, never refit
        from sparsespec_rl.controller.anchored import AnchoredConfig, AnchoredWindowController
        from sparsespec_rl.controller.window import WindowModel

        path = Path(policy["model"])
        path = path if path.is_absolute() else Path(__file__).resolve().parents[2] / path
        fields = {f.name for f in dataclasses.fields(AnchoredConfig)}
        cfg = AnchoredConfig(**{k: v for k, v in policy.items() if k in fields})
        k, floor = int(_arg(argv, "--spec_stride", 0)) or None, int(_arg(argv, "--num_min_budget", 0)) or None
        return lambda: AnchoredWindowController(WindowModel.load(path), cfg, k=k, num_min_budget=floor)
    raise ValueError(f"unknown SSRL_POLICY type {kind!r}")


def make_k_controller_factory(policy: dict | None, argv: list[str]):
    """Shadow draft-length controller (sparsespec_rl.controller.draft_length), or None."""
    if not policy:
        return None
    kind = policy.get("type", "shadow")
    if kind == "actuate":
        raise NotImplementedError(
            "switching k mid-run needs per-request spec_stride support in SparseSpec's SpecScheduler "
            "(staggering, the cur_spec_idx assert and verify buffers all use one global spec_stride); "
            "use {\"type\": \"shadow\"} to log decisions, or a fixed --spec_stride per run")
    if kind != "shadow":
        raise ValueError(f"unknown SSRL_K_POLICY type {kind!r}")
    from sparsespec_rl.controller.draft_length import DraftLengthController, KConfig, KModel

    model = KModel()
    if policy.get("model"):
        path = Path(policy["model"])
        path = path if path.is_absolute() else Path(__file__).resolve().parents[2] / path
        model = KModel.load(path)
    fields = {f.name for f in dataclasses.fields(KConfig)}
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in policy.items() if k in fields}
    cfg = KConfig(**kw)
    k_engine = int(_arg(argv, "--spec_stride", 6))
    floor = int(_arg(argv, "--num_min_budget", 0)) or None
    return lambda: DraftLengthController(model, cfg, k_engine=k_engine, num_min_budget=floor)


def apply_opts(opts, sparse: bool, meta: dict) -> None:
    """Install sparsespec_rl.optim patches; must run before run.py builds the model and its CUDA graphs."""
    from sparsespec_rl import optim

    out: dict = {"config": dataclasses.asdict(opts)}
    if sparse:
        from serve.request.kv_cache_ptr.pillar import PillarCachePtr

        optim.install_buffer_guards(PillarCachePtr)
        out["guards"] = True
        if opts.verify_kv:
            PillarCachePtr.MAX_TOTAL_VERIFY_KV_LEN = int(opts.verify_kv)
            out["verify_kv"] = PillarCachePtr.MAX_TOTAL_VERIFY_KV_LEN
        if opts.shares:
            out["score_share"] = optim.install_score_share(PillarCachePtr, opts.score_share, opts.own_first,
                                                           opts.share_src)
    elif opts.verify_kv or opts.shares:
        raise ValueError("verify_kv / score_share apply to sparse runs only")
    if opts.mirror_gib:
        import torch
        from serve.model.model import KVPool

        out["mirror"] = optim.install_mirror_cap(KVPool, torch, int(opts.mirror_gib * 2**30))
    buckets = opts.buckets()
    if buckets:
        from serve.model.graph_model import CUDAGraphModelWrapper

        optim.install_graph_buckets(CUDAGraphModelWrapper, buckets)
        out["graph_buckets"] = buckets
    meta["opts"] = out


def install_probes(argv: list[str], sparse: bool, meta: dict) -> dict:
    """sparsespec_rl.probe from SSRL_PROBE; after apply_opts (the overlap probe wraps any score-sharing patch)."""
    from sparsespec_rl.probe import ProbeConfig, install_kernel_profiler, install_overlap_probe

    cfg = ProbeConfig.from_dict(json.loads(os.environ.get("SSRL_PROBE") or "{}"))
    out: dict = {"config": dataclasses.asdict(cfg), "result_dir": _arg(argv, "--result_dir", ".")}
    if cfg.overlap_every:
        if not sparse:
            raise ValueError("the overlap probe needs a sparse (pillar) run")
        from serve.request.kv_cache_ptr.pillar import PillarCachePtr

        out["overlap"] = install_overlap_probe(PillarCachePtr, cfg)
    if cfg.kernel_windows:
        from serve.profiler import Profiler

        out["kernels"] = install_kernel_profiler(Profiler, cfg, out["result_dir"])
    if cfg.active:
        meta["probe"] = {"config": out["config"]}
    return out


def finish_probes(probes: dict, meta: dict) -> None:
    from sparsespec_rl.probe import write_json

    if "overlap" in probes:
        res = probes["overlap"].result()
        write_json(os.path.join(probes["result_dir"], "probe_overlap.json"), {**res, "opts": meta.get("opts")})
        meta["probe"]["overlap"] = {k: res.get(k) for k in ("samples", "rows", "calls", "mean_k")}
        print("SSRL_PROBE overlap " + json.dumps(meta["probe"]["overlap"]), flush=True)
    if "kernels" in probes:
        st = probes["kernels"]
        write_json(os.path.join(st["dir"], "windows.json"), st)
        meta["probe"]["kernels"] = {"traces": len(st["traces"]), "recorded_steps": len(st["recorded"])}
        print("SSRL_PROBE kernels " + json.dumps(meta["probe"]["kernels"]), flush=True)


def gpu_memory() -> dict:
    try:
        import torch

        free, total = torch.cuda.mem_get_info()
        reserved = torch.cuda.max_memory_reserved()
        return {"total_gib": total / 2**30, "max_reserved_gib": reserved / 2**30, "free_end_gib": free / 2**30,
                "headroom_gib": (total - reserved) / 2**30}
    except Exception as e:  # noqa: BLE001 - measurement only
        return {"error": f"{type(e).__name__}: {e}"}


def smoke_problems(summary: dict, mem: dict, min_acceptance: float = 0.6, min_headroom_gib: float = 3.0) -> list[str]:
    """What a smoke cell must show before the long jobs that depend on it start."""
    out = []
    drafted = sum(b.get("drafted", 0) for b in (summary.get("by_budget") or {}).values())
    accepted = sum(b.get("accepted", 0) for b in (summary.get("by_budget") or {}).values())
    if drafted and accepted / drafted < min_acceptance:
        out.append(f"acceptance {accepted / drafted:.3f} < {min_acceptance} (a broken draft selection?)")
    if summary.get("iterations", 0) < 100:
        out.append(f"only {summary.get('iterations')} iterations logged")
    if "error" in mem:
        out.append(f"GPU memory unreadable: {mem['error']}")
    else:
        low = min(mem["headroom_gib"], mem["free_end_gib"])
        if low < min_headroom_gib:
            out.append(f"GPU memory headroom {low:.1f} GiB < {min_headroom_gib} GiB")
    return out


def check_spec_stride(k: int, max_spec_len: int) -> int:
    """SpecScheduler's own check is an assert, which PYTHONOPTIMIZE (asserts off, as the runner sets) removes:
    a verify of k + 1 tokens past RejectionSampler.MAX_SPEC_LEN would then write out of bounds. Call it with
    the value in force when the scheduler is built: run.py raises MAX_SPEC_LEN (10 at 5c9616c) to a multiple
    of 4 when k + 1 >= 10, after this script starts."""
    k = int(k)
    if k < 1 or k + 1 > max_spec_len:
        raise ValueError(f"spec_stride {k}: need 1 <= k and k + 1 <= RejectionSampler.MAX_SPEC_LEN = {max_spec_len}")
    return k


def guard_spec_stride(spec_scheduler_cls, rejection_sampler_cls, meta: dict) -> None:
    """Check every SpecScheduler's stride against MAX_SPEC_LEN as run.py left it (i.e. at construction)."""
    orig_init = spec_scheduler_cls.__init__

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        meta["spec_stride"] = check_spec_stride(self.spec_stride, rejection_sampler_cls.MAX_SPEC_LEN)
        meta["max_spec_len"] = int(rejection_sampler_cls.MAX_SPEC_LEN)

    spec_scheduler_cls.__init__ = __init__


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
    meta = {"policy": policy, "window": window, "argv": argv, "started": time.time()}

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

    from sparsespec_rl.optim import OptConfig

    sparse = _arg(argv, "--kv_cache", "full") != "full"
    opts = OptConfig.from_dict(json.loads(os.environ.get("SSRL_OPTS") or "{}"))
    if sparse or opts.active:
        apply_opts(opts, sparse, meta)
    probes = install_probes(argv, sparse, meta)

    hooks: list = []
    if sparse:
        from serve.sampling.rejection_sampler import RejectionSampler
        from serve.scheduler.spec_scheduler import SpecScheduler  # needs the GPU stack; import after env setup

        k_policy = json.loads(os.environ.get("SSRL_K_POLICY") or "null")
        meta["k_policy"] = k_policy
        install(SpecScheduler, make_controller_factory(policy, argv), window=window, log_path=log_path, registry=hooks,
                k_controller_factory=make_k_controller_factory(k_policy, argv))
        guard_spec_stride(SpecScheduler, RejectionSampler, meta)  # outermost: runs after the hook's __init__
    else:  # dense: no controller, but the same per-iteration log (dense time vs (B, M) for the fallback)
        from serve.scheduler.scheduler import BaseScheduler

        install_dense(BaseScheduler, log_path=log_path, registry=hooks)
    meta["sync_timer"] = install_sync_timer()  # how long the host waits on the GPU: is hook time hidden?

    sys.argv = [str(run_py), *argv]
    sys.path.insert(0, str(serve))
    problems: list[str] = []
    try:
        runpy.run_path(str(run_py), run_name="__main__")
    finally:
        meta["gpu_memory"] = gpu_memory()
        finish_probes(probes, meta)
        keys = ("controller", "iterations", "committed_tok_s", "decide_s", "by_budget", "overhead", "controller_stats",
                "k_engine", "verify_calls_per_request", "k_controller_stats")
        for h in hooks:
            s = h.finish(meta)
            print("SSRL_SUMMARY " + json.dumps({**{k: s.get(k) for k in keys}, "gpu_memory": meta["gpu_memory"],
                                                "opts": meta.get("opts")}, default=str), flush=True)
            if os.environ.get("SSRL_SMOKE_CHECKS") == "1":
                problems += smoke_problems(s, meta["gpu_memory"])
    if problems:
        print("SSRL_SMOKE_CHECK FAILED: " + "; ".join(problems), flush=True)
        return 3
    if os.environ.get("SSRL_SMOKE_CHECKS") == "1":
        print("SSRL_SMOKE_CHECK OK " + json.dumps(meta["gpu_memory"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
