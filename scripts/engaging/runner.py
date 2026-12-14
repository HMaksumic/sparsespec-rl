#!/usr/bin/env python3
"""Resumable SparseSpec benchmark runner for MIT Engaging.

A *plan* is a list of *cells*; one cell is one SparseSpec ``serve/run.py`` call (one
config x batch size x repetition). All jobs working on a plan share one output dir, so a
job can time out, be preempted, land on a bad node or run next to other jobs without
losing or repeating finished work:

    <out>/cells/<tag>/lock            held by the job running the cell (O_EXCL create)
    <out>/cells/<tag>/attempts.jsonl  one row per attempt and its outcome
    <out>/cells/<tag>/attempt<N>.log  run.py output (attempt<N>/ is its --result_dir)
    <out>/cells/<tag>/result.json     final: status ok | failed (atomic write)
    <out>/HALT                        systemic failure: no job starts another cell
    <out>/runs.jsonl, summary.json    rebuilt from the result.json files by `status`

Commands:
    runner.py check  --plan P [--out D]   login node, no GPU: dry-run what the jobs will do
    runner.py run    --plan P --out D     GPU job: run cells until none is left or time is up
    runner.py status --plan P --out D     progress; rewrites runs.jsonl and summary.json
    runner.py mark-smoke-passed --out D   record a passing smoke for this environment
    runner.py smoke-ok                    exit 0 iff a smoke passed in this exact environment

`run` exit codes: 0 nothing left to claim, 75 out of time (cells left), 76 node problem
(resubmit elsewhere), 77 plan halted, 1 other error.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import hashlib
import io
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))

import kv_cap  # noqa: E402
from parse_run_log import parse as parse_run_log  # noqa: E402

EXIT_OK, EXIT_ERROR, EXIT_OUT_OF_TIME, EXIT_NODE, EXIT_HALTED = 0, 1, 75, 76, 77
MAX_ATTEMPTS = 2  # counted failures before a cell is marked failed
MAX_CONSECUTIVE_FAILURES = 3  # in one job, then the plan halts
SAFETY_S = 120  # never start a cell that would end closer than this to the job's time limit
PINNED_SPARSESPEC = "5c9616c"
EXPECTED_VERSIONS = {"torch": "2.8.0", "transformers": "4.57.1"}
LOCKFILE = HERE / "requirements.lock"

# Flags shared by every cell. Smoke and sweep use the same ones so the smoke exercises
# the sweep's code paths (async CPU, CUDA graphs, offloading admission, greedy batching).
COMMON_FLAGS = (
    "--tp_ranks", "1", "--dtype", "bfloat16", "--chunk_size", "2048", "--mem_fraction", "0.9",
    "--temperature", "0.6", "--admit_policy", "offloading", "--batch_policy", "greedy",
    "--dataset_name", "aime", "--spec_stride", str(kv_cap.K), "--num_min_budget", str(kv_cap.NUM_MIN_BUDGET),
    "--cuda_graph", "--async_cpu",
)
CONFIGS = ("dense", *(f"{b:.2f}" for b in kv_cap.BUDGETS))  # s=0.20 dropped: docs/decisions/2026-11-27-drop-s020.md


# ---------------------------------------------------------------------------------------
# plans
@dataclasses.dataclass(frozen=True)
class Cell:
    tag: str
    block: str  # cells of one block run back to back on one GPU when possible
    config: str  # "dense" or a sparse budget such as "0.05"
    max_batch_size: int
    num_requests: int
    clip_length: int
    rep: int
    est_s: int  # duration guess until a cell of the same shape has finished
    timeout_s: int
    asserts: bool  # True keeps Python asserts on; False runs with PYTHONOPTIMIZE=1 like SparseSpec's benchmarks
    # adapter cells (scripts/engaging/ssrl_run.py); the defaults are stock run.py
    launcher: str = "run.py"  # "run.py" | "ssrl"
    policy: str = ""  # SSRL_POLICY JSON for launcher=ssrl ("" = fixed at budget_ratio)
    dataset: str = "aime"  # "aime" (run.py's own) | "dapo" (DAPO-Math-17k, chat template, `group` per prompt)
    group: int = 8
    model: str = ""  # checkpoint dir overriding SSRL_MODEL; $VARS expanded at run time
    temperature: float = 0.6  # 0 = greedy (exactness plan)
    prompt_seed: int = 0  # DAPO prompt sample: 0 = validation (profiling, tuning C), 1 = evaluation
    min_budget: int = kv_cap.NUM_MIN_BUDGET  # SparseSpec --num_min_budget (S3R paper: 192)
    prompt_file: str = ""  # launcher=ssrl: JSONL {"text"} prompts used verbatim ($VARS expanded at run time)
    ignore_eos: bool = False  # launcher=ssrl: every request generates exactly clip_length tokens
    k: int = kv_cap.K  # SparseSpec --spec_stride (draft length); launcher=ssrl windows follow it (k + 2 iterations)
    k_policy: str = ""  # launcher=ssrl: SSRL_K_POLICY JSON (shadow draft-length controller); "" = none
    opts: str = ""  # launcher=ssrl: SSRL_OPTS JSON (sparsespec_rl.optim.OptConfig); mirror_gib selects the big pool
    smoke_checks: bool = False  # launcher=ssrl: fail unless acceptance and GPU memory headroom are sane
    probe: str = ""  # launcher=ssrl: SSRL_PROBE JSON (sparsespec_rl.probe.ProbeConfig); throughput not comparable
    cuda_graph: bool = True  # False drops --cuda_graph (eager kernel launches; kernel-probe fallback)

    @property
    def opt_dict(self) -> dict:
        return json.loads(self.opts) if self.opts else {}

    @property
    def big_pool(self) -> bool:
        return bool(self.opt_dict.get("mirror_gib"))

    @property
    def window(self) -> int:
        """Iterations per controller window: one async draft cycle (k drafts, verify, stall)."""
        return self.k + 2

    @property
    def kv_cache(self) -> str:
        return "full" if self.config == "dense" else "pillar"

    @property
    def budget_ratio(self) -> float:
        return 0.05 if self.config == "dense" else float(self.config)  # ignored by kv_cache=full

    @property
    def shape(self) -> tuple:
        return (self.max_batch_size, self.num_requests, self.clip_length, self.dataset)

    def model_path(self, default: str) -> str:
        return os.path.expandvars(self.model) if self.model else default


def plan_smoke() -> list[Cell]:
    # Small dense and sparse runs, then the worst case for the draft-KV assert: B=256, s=S_MAX (0.10),
    # more KV demand than the capped pool holds. Asserts stay on. The first cell also
    # JIT-compiles FlashInfer (cached in ~/.cache/flashinfer/90 afterwards).
    spec = [("B16_dense", "dense", 16, 16), ("B16_0.05", "0.05", 16, 16), ("B256_0.10", "0.10", 256, 256)]
    return [Cell(tag, "smoke", cfg, b, n, 2048, 1, est_s=600, timeout_s=1500, asserts=True) for tag, cfg, b, n in spec]


def plan_sweep_fixed(reps: int = 2, batches: Iterable[int] = (32, 128, 256), clip: int = 8192) -> list[Cell]:
    # {dense, s} x B x reps, N = 2B, same AIME prompts. Config order rotates per block so
    # that drift over time doesn't line up with one config.
    cells, block = [], 0
    for rep in range(1, reps + 1):
        for b in batches:
            for i in range(len(CONFIGS)):
                cfg = CONFIGS[(i + block) % len(CONFIGS)]
                cells.append(Cell(f"rep{rep}_B{b}_{cfg}", f"rep{rep}_B{b}", cfg, b, 2 * b, clip, rep,
                                  est_s=900, timeout_s=2400, asserts=False))
            block += 1
    return cells


ROTATE_ALL = json.dumps({"type": "rotate", "budgets": list(kv_cap.BUDGETS), "period": 4})
LATE_CKPT = "$SSRL_SCRATCH/models/dapo-step-1400/Qwen3-1.7B"  # jaygala24/Qwen3-1.7B-DAPO-math-reasoning@step-1400


def plan_adapter_smoke() -> list[Cell]:
    # The budget hook on the GPU: (1) stock run.py and (2) the same run through ssrl_run.py
    # measure hook overhead; (3) budgets rotating every 4 windows on GRPO-shaped DAPO prompts
    # exercise switching; (4) the late RL checkpoint loads and runs. Asserts on.
    base = dict(block="adapter", max_batch_size=64, num_requests=128, clip_length=4096, rep=1, est_s=500,
                timeout_s=1500, asserts=True)
    return [
        Cell("B64_0.05_runpy", config="0.05", **base),
        Cell("B64_0.05_hook", config="0.05", launcher="ssrl", **base),
        Cell("B64_rotate_dapo", config="0.05", launcher="ssrl", policy=ROTATE_ALL, dataset="dapo", **base),
        Cell("B64_0.05_dapo_step1400", config="0.05", launcher="ssrl", dataset="dapo", model=LATE_CKPT, **base),
    ]


def plan_exactness() -> list[Cell]:
    # Greedy (temperature 0): with one-hot target and draft distributions, SparseSpec's rejection
    # sampler accepts a draft token iff it is the target's argmax, so speculative output must equal
    # dense greedy output for ANY budget sequence. bf16 kernels differ between verify (k+1 tokens)
    # and dense decode (1 token), so near-ties can flip late; scripts/exactness.py reports where.
    # rotate vs fixed 0.05 isolates our change: same verify path, only the drafts differ.
    # greedy_dense_B1 is the control: dense at batch 1 vs dense at batch 8 shows how early bf16 batch
    # numerics alone make greedy outputs diverge (11-27 run: sparse vs dense diverged by token 12).
    base = dict(block="exact", max_batch_size=8, num_requests=8, clip_length=2048, rep=1, est_s=300, timeout_s=1200,
                asserts=True, launcher="ssrl", dataset="dapo", group=1, temperature=0.0)
    return [Cell("greedy_dense", config="dense", **base),
            Cell("greedy_dense_B1", config="dense", **{**base, "max_batch_size": 1}),
            Cell("greedy_0.05", config="0.05", **base),
            Cell("greedy_0.10", config="0.10", **base),
            Cell("greedy_rotate", config="0.05", policy=json.dumps({"type": "rotate", "budgets": list(kv_cap.BUDGETS),
                                                                    "period": 1}), **base)]


CHECKPOINTS = {"base": "", "step1400": LATE_CKPT}  # "" = SSRL_MODEL (Qwen/Qwen3-1.7B, step 0 of that RL run)


def plan_profile_rollout(batches: Iterable[int] = (64, 256), clip: int = 16384, prompts: int = 64,
                         group: int = 8) -> list[Cell]:
    # Within-rollout dynamics on GRPO-shaped batches: `prompts` DAPO-Math problems x `group` samples,
    # natural lengths up to `clip` so the active batch drains into a long tail. Speculative cells rotate
    # all budgets every 4 windows (32 iterations), so each s is measured at matched (B, M); dense cells
    # log the same per-iteration fields, for the fallback crossover. Asserts off, as in the sweep.
    cells = []
    for ck, path in CHECKPOINTS.items():
        for b in batches:
            base = dict(block=f"{ck}_B{b}", max_batch_size=b, num_requests=prompts * group, clip_length=clip, rep=1,
                        est_s=1200, timeout_s=3600, asserts=False, launcher="ssrl", dataset="dapo", group=group,
                        model=path)
            cells += [Cell(f"{ck}_B{b}_rotate", config="0.05", policy=ROTATE_ALL, **base),
                      Cell(f"{ck}_B{b}_dense", config="dense", **base)]
    return cells


WINDOW_MODEL = "results/calibration/window_model.json"  # scripts/fit_window_model.py on profile_rollout's rotate logs
ADAPTIVE = json.dumps({"type": "adaptive", "model": WINDOW_MODEL, "budgets": list(kv_cap.BUDGETS), "explore_every": 16})
EVAL_CONFIGS = ("dense", *(f"{b:.2f}" for b in kv_cap.BUDGETS), "adaptive")


def plan_eval_adaptive(reps: int = 2, batches: Iterable[int] = (64, 256), clip: int = 16384, prompts: int = 64,
                       group: int = 8) -> list[Cell]:
    # A (dense), B (s=0.05), every fixed s (C = the one best on the validation prompts, i.e. on the
    # profiling runs, seed 0), D (adaptive). Evaluation prompts: seed 1, the same for every config.
    # Same workload shape as profile_rollout; config order rotates per block against drift.
    cells, block = [], 0
    for rep in range(1, reps + 1):
        for ck, path in CHECKPOINTS.items():
            for b in batches:
                base = dict(block=f"rep{rep}_{ck}_B{b}", max_batch_size=b, num_requests=prompts * group,
                            clip_length=clip, rep=rep, est_s=1200, timeout_s=3600, asserts=False, launcher="ssrl",
                            dataset="dapo", group=group, model=path, prompt_seed=1)
                for i in range(len(EVAL_CONFIGS)):
                    cfg = EVAL_CONFIGS[(i + block) % len(EVAL_CONFIGS)]
                    if cfg == "adaptive":
                        cells.append(Cell(f"rep{rep}_{ck}_B{b}_adaptive", config="0.05", policy=ADAPTIVE, **base))
                    else:
                        cells.append(Cell(f"rep{rep}_{ck}_B{b}_{cfg}", config=cfg, **base))
                block += 1
    return cells


# --- reproduction of S3R (arXiv 2610.13202) rollout settings, Qwen3-1.7B ----------------------
# Their rollouts: DAPO-Math-17k, chat template (thinking on), G = 8, temperature 1.0 (no top-p/k),
# 16K max response, k = 6, s = 0.05, minimum draft budget 192 (paper App. C.2).
PAPER = dict(temperature=1.0, min_budget=192)
PAPER_MIN_BUDGET = PAPER["min_budget"]


def plan_paper_rollout(reps: int = 2, batch: int = 256, prompts: int = 64, group: int = 8,
                       clip: int = 16384) -> list[Cell]:
    # Phase 2: RL-shaped rollouts at the paper's settings on base Qwen3-1.7B (their step 0; responses ~10K
    # tokens, in their 6.5-10K regime). Up to 256 concurrent requests, like one of their rollout replicas.
    # dense vs s = 0.05 reproduces the rollout speedup (target ~1.5-1.6x, App. F.3 / Table 1). The rotate
    # cell measures every budget at matched states: the controller's calibration data at these settings
    # (scripts/fit_window_model.py, scripts/analyze_rotation.py). Profiling prompts (seed 0).
    cells, block = [], 0
    for rep in range(1, reps + 1):
        base = dict(block=f"rep{rep}_base_B{batch}", max_batch_size=batch, num_requests=prompts * group,
                    clip_length=clip, rep=rep, est_s=1200, timeout_s=3600, asserts=False, launcher="ssrl",
                    dataset="dapo", group=group, **PAPER)
        pair = [Cell(f"rep{rep}_base_B{batch}_dense", config="dense", **base),
                Cell(f"rep{rep}_base_B{batch}_0.05", config="0.05", **base)]
        cells += pair[::-1] if block % 2 else pair  # alternate order against drift
        block += 1
    cells.append(Cell(f"base_B{batch}_rotate", block=f"rotate_base_B{batch}", config="0.05", policy=ROTATE_ALL,
                      max_batch_size=batch, num_requests=prompts * group, clip_length=clip, rep=1, est_s=1200,
                      timeout_s=3600, asserts=False, launcher="ssrl", dataset="dapo", group=group, **PAPER))
    return cells


BUNDLE_DIR = "$SSRL_SCRATCH/data/bundles"  # scripts/make_bundles.py writes <ckpt>_b<i>.jsonl here
BUNDLE_SOURCES = {"base": ""}  # checkpoint -> path; continuations come from the model being timed
BUNDLE_LEN, BUNDLE_SIZE, N_BUNDLES = 8192, 64, 3


def plan_bundles(n: int = 384) -> list[Cell]:
    # Continuations for the budget sweep (paper App. F.2.3: "three fixed bundles of mathematical continuations
    # sampled at temperature one"). One sample per DAPO prompt (seed 2: disjoint from profiling/evaluation draws),
    # natural stopping, cap BUNDLE_LEN tokens (run.py's clip_length bounds prompt + output); make_bundles.py keeps
    # those that reach the cap. s = 0.05 gives
    # dense-distributed samples, faster.
    return [Cell(f"gen_{ck}", block=f"gen_{ck}", config="0.05", max_batch_size=256, num_requests=n,
                 clip_length=BUNDLE_LEN, rep=1, est_s=900, timeout_s=3000, asserts=False, launcher="ssrl",
                 dataset="dapo", group=1, prompt_seed=2, model=path, **PAPER)
            for ck, path in BUNDLE_SOURCES.items()]


SWEEP_BUDGETS = ("0.03", "0.05", "0.10", "0.20", "0.35", "0.50")  # paper Fig. 12
SWEEP_CONFIGS = ("dense", *SWEEP_BUDGETS)
SWEEP_DRAFT_KV = 512 * 1024  # s = 0.5 x 64 requests x ~10K context ~ 330K drafted KV in the worst iteration


def plan_budget_sweep(new_tokens: int = 2048) -> list[Cell]:
    # Paper Fig. 12 / App. F.2.3: B = 64 requests starting at S ~ 8K, fixed concurrency, EOS disabled, no
    # offloading (64 x 10.4K = 666K tokens fits the 785K pool), k = 6, minimum budget 192, temperature 1.
    # One run per bundle and config; config order rotates per bundle. Speedup = steady-state committed tok/s
    # vs dense on the same bundle (scripts/analyze_budget_sweep.py).
    cells, block = [], 0
    for ck, path in BUNDLE_SOURCES.items():
        for i in range(1, N_BUNDLES + 1):
            for j in range(len(SWEEP_CONFIGS)):
                cfg = SWEEP_CONFIGS[(j + block) % len(SWEEP_CONFIGS)]
                # clip_length bounds prompt + output (run.py): ~8K context + new_tokens generated
                cells.append(Cell(f"{ck}_b{i}_{cfg}", block=f"{ck}_b{i}", config=cfg, max_batch_size=BUNDLE_SIZE,
                                  num_requests=BUNDLE_SIZE, clip_length=BUNDLE_LEN + new_tokens, rep=i, est_s=300, timeout_s=1500,
                                  asserts=False, launcher="ssrl", model=path, ignore_eos=True,
                                  prompt_file=f"{BUNDLE_DIR}/{ck}_b{i}.jsonl", **PAPER))
            block += 1
    return cells


CALIB_PAPER = "results/calibration/window_model_paper.json"  # fit_window_model.py --num_min_budget 192, rotate log


def plan_controller_v2(reps: int = 3) -> list[Cell]:
    # D (v2, anchored) against B (fixed 0.05), the 11-27 controller (v1) and A (dense) at the paper's rollout
    # settings, on the evaluation prompts (seed 1). Config order rotates per repetition against drift.
    v2 = json.dumps({"type": "anchored", "model": CALIB_PAPER, "budgets": [0.03, 0.05]})
    v1 = json.dumps({"type": "adaptive", "model": CALIB_PAPER, "budgets": list(kv_cap.BUDGETS), "explore_every": 16})
    arms = [("0.05", "0.05", ""), ("anchored", "0.05", v2), ("adaptive", "0.05", v1), ("dense", "dense", "")]
    cells = []
    for rep in range(1, reps + 1):
        base = dict(block=f"rep{rep}", max_batch_size=256, num_requests=512, clip_length=16384, rep=rep, est_s=1200,
                    timeout_s=3600, asserts=False, launcher="ssrl", dataset="dapo", group=8, prompt_seed=1, **PAPER)
        for i in range(len(arms)):
            name, config, policy = arms[(i + rep) % len(arms)]
            cells.append(Cell(f"rep{rep}_paper_{name}", config=config, policy=policy, **base))
    return cells


K_SWEEP = (4, 6, 8, 10, 12)  # k = 12 still keeps the 784,873-token pool (draft-KV cap 791,030 at m = 192)
K_SHADOW = json.dumps({"type": "shadow", "candidates": list(K_SWEEP), "default": kv_cap.K})


def plan_k_sweep(reps: int = 2) -> list[Cell]:
    # Draft-length profiling at the paper's rollout settings (B = 256, DAPO G = 8, 16K, T = 1, m = 192) with
    # s = 0.05 fixed: committed tok/s per k (model: best fixed k = 8-9, +3-5% over k = 6), per-position acceptance
    # measured up to position 12 (k = 6 runs see only 1-6), and the cost fit across k. Every cell also runs the
    # draft-length controller in shadow mode (logged, never applied). Profiling prompts (seed 0); k order rotates
    # per repetition against drift. scripts/analyze_k_sweep.py reads the results.
    cells = []
    for rep in range(1, reps + 1):
        base = dict(block=f"rep{rep}", config="0.05", max_batch_size=256, num_requests=512, clip_length=16384, rep=rep,
                    est_s=1200, timeout_s=3600, asserts=False, launcher="ssrl", dataset="dapo", group=8,
                    prompt_seed=0, k_policy=K_SHADOW, **PAPER)
        shift = (rep - 1) * 2
        for i in range(len(K_SWEEP)):
            k = K_SWEEP[(i + shift) % len(K_SWEEP)]
            cells.append(Cell(f"rep{rep}_k{k}", k=k, **base))
    return cells


# --- throughput optimizations (sparsespec_rl.optim), paper rollout settings, s = 0.05, k = 6 ------------------
OPT_GRAPHS = {"graph_buckets": "fine"}
OPT_POOL = {"mirror_gib": kv_cap.BIG_POOL_MIRROR_GIB, "verify_kv": 512 * 1024}
OPT_SHARE2 = {"score_share": 2}
OPT_SHARE4 = {"score_share": 4}
OPT_SHARE7 = {"score_share": 7}
OPT_B384 = {"large_graphs": True}  # with max_batch_size = 384: iterations reach ~620-1000 tokens
B_LARGE = 384
# arm -> (max_batch_size, opts) or (max_batch_size, opts, config); config defaults to "0.05"
ABLATION_ARMS = {
    "base": (256, {}),
    "graphs": (256, OPT_GRAPHS),
    "pool": (256, OPT_POOL),
    "share2": (256, OPT_SHARE2),
    "share4": (256, OPT_SHARE4),
    "b384": (B_LARGE, OPT_B384),
}
SYSTEM_ARMS = {
    "base": (256, {}),
    "full_s2": (B_LARGE, {**OPT_GRAPHS, **OPT_POOL, **OPT_SHARE2, **OPT_B384}),
    "full_s4": (B_LARGE, {**OPT_GRAPHS, **OPT_POOL, **OPT_SHARE4, **OPT_B384}),
    "full_s2_b256": (256, {**OPT_GRAPHS, **OPT_POOL, **OPT_SHARE2}),
}


def _opt_cells(arms: dict, reps: int, est_s: int, prompt_seed: int = 0) -> list[Cell]:
    # One block per repetition: all of its arms run back to back on one GPU (nodes differ by ~9%, so arms are
    # compared within a block). Arm order rotates per repetition against drift.
    cells, names = [], list(arms)
    for rep in range(1, reps + 1):
        for i in range(len(names)):
            name = names[(i + rep - 1) % len(names)]
            batch, opts, config = (*arms[name], "0.05")[:3]
            cells.append(Cell(f"rep{rep}_{name}", block=f"rep{rep}", config=config, max_batch_size=batch,
                              num_requests=512, clip_length=16384, rep=rep, est_s=est_s, timeout_s=3600, asserts=False,
                              launcher="ssrl", dataset="dapo", group=8, prompt_seed=prompt_seed,
                              opts=json.dumps(opts, sort_keys=True) if opts else "", **PAPER))
    return cells


def plan_opt_ablation(reps: int = 2) -> list[Cell]:
    # Each optimization alone against the stock system (base), at the paper's rollout settings.
    return _opt_cells(ABLATION_ARMS, reps, est_s=780)


def plan_opt_system(reps: int = 3) -> list[Cell]:
    # Optimizations combined: with 384 or 256 concurrent requests, selection shared over 2 or 4 layers.
    return _opt_cells(SYSTEM_ARMS, reps, est_s=780)


# Final measurement, all at B = 256 (B = 384 gained nothing in opt_ablation / opt_system and halves GPU headroom):
# dense and stock SparseSpec (= the S3R configuration we reproduced) against pool + graphs with score sharing over
# 1 (none), 2, 4 and 7 layers. gp_s4 is the proposed system. Every block runs all arms on one GPU.
FINAL_GP = {**OPT_GRAPHS, **OPT_POOL}
FINAL_ARMS = {
    "dense": (256, {}, "dense"),
    "base": (256, {}),
    "gp": (256, FINAL_GP),
    "gp_s2": (256, {**FINAL_GP, **OPT_SHARE2}),
    "gp_s4": (256, {**FINAL_GP, **OPT_SHARE4}),
    "gp_s7": (256, {**FINAL_GP, **OPT_SHARE7}),
}


def plan_opt_final(reps: int = 4) -> list[Cell]:
    # Headline (dense / base / gp_s4) with an error bar, and the sharing-stride trade-off, in one set of blocks.
    return _opt_cells(FINAL_ARMS, reps, est_s=600)


# Confirmatory replication (docs/decisions/2026-12-12-mechanism-predictions.md §7): S3R against the proposed
# system (groups of 4) and the fastest grouping (7) on 64 problems opt_final never saw (prompt seed 1). Blocks of 3
# arms (~55 min) fit one 90-minute job, so every block runs on one node and the comparison is paired by node,
# which opt_final managed for only 2 of 4 blocks.
CONFIRM_ARMS = {k: FINAL_ARMS[k] for k in ("base", "gp_s4", "gp_s7")}


def plan_opt_confirm(reps: int = 5) -> list[Cell]:
    return _opt_cells(CONFIRM_ARMS, reps, est_s=1200, prompt_seed=1)


def plan_exact_opt() -> list[Cell]:
    # Greedy exactness of score sharing, as plan_exactness: with temperature 0 any draft policy must reproduce the
    # target's greedy output up to bf16 numerics. greedy_dense_B1 vs greedy_dense measures how early numerics alone
    # diverge (20261201-control: same positions as sparse vs dense). greedy_s4/s2 vs greedy_0.05 isolates sharing:
    # same verify path, only the drafts differ.
    base = dict(block="exact", max_batch_size=16, num_requests=16, clip_length=2048, rep=1, est_s=300, timeout_s=1500,
                asserts=True, launcher="ssrl", dataset="dapo", group=1, temperature=0.0)
    return [Cell("greedy_dense", config="dense", **base),
            Cell("greedy_dense_B1", config="dense", **{**base, "max_batch_size": 1, "est_s": 600, "timeout_s": 2400}),
            Cell("greedy_0.05", config="0.05", **base),
            Cell("greedy_s4", config="0.05", opts=json.dumps({**OPT_GRAPHS, **OPT_SHARE4}, sort_keys=True), **base),
            Cell("greedy_s2", config="0.05", opts=json.dumps({**OPT_GRAPHS, **OPT_SHARE2}, sort_keys=True), **base)]


def plan_dense_check() -> list[Cell]:
    # Why does dense decoding answer 13.5 points worse than every speculative arm (opt_final/20261211-1215,
    # controller_v2/20261201-v2)? Exact speculative sampling makes both draw from the same distribution, so one path
    # is wrong. Same 64 DAPO problems as opt_final (prompt_seed 0), 4 samples each, temperature 1, 16K.
    #   dense_b16 / base_b16: no memory pressure (16 x 16K = 262K tokens << 766K pool): no offloading at all.
    #                         Dense recovers here -> the offload/restore path of the full KV cache is suspect.
    #   dense_eager:          opt_final's dense cell (512 requests, batch 256, offloading) with CUDA graphs off.
    #                         Recovers -> graph replay of the dense path.
    # The independent reference (HuggingFace sampling, same prompts) is scripts/engaging/hf_reference.sbatch:
    # whichever SparseSpec path matches it samples the model's distribution.
    base = dict(block="dense_check", num_requests=256, clip_length=16384, rep=1, timeout_s=5400, asserts=False,
                launcher="ssrl", dataset="dapo", group=4, prompt_seed=0, **PAPER)
    return [Cell("dense_b16", config="dense", max_batch_size=16, est_s=2400, **base),
            Cell("base_b16", config="0.05", max_batch_size=16, est_s=1500, **base),
            Cell("dense_eager", config="dense", **{**base, "max_batch_size": 256, "num_requests": 512, "group": 8,
                                                   "est_s": 1800}, cuda_graph=False)]


# --- mechanism experiments (docs/runbooks/2026-12-12-mechanism-jobs.md) ----------------------------------------
# Probe cells measure; they are slower than plain runs, so their throughput is never compared.
PROBE_OVERLAP = {"overlap_every": 16, "overlap_requests": 32}
# 4 windows of 20 iterations, from iteration ~15K to ~51K of a ~55-63K-iteration rollout (busy start to the tail)
PROBE_KERNELS = {"kernel_windows": 4, "kernel_first": 3000, "kernel_every": 12000, "kernel_warmup": 5,
                 "kernel_active": 20}


def _mech_cell(tag: str, opts: dict, probe: dict, *, config: str = "0.05", prompt_seed: int = 0, est_s: int = 900,
               model: str = "", cuda_graph: bool = True) -> Cell:
    return Cell(tag, block="mech", config=config, max_batch_size=256, num_requests=512, clip_length=16384, rep=1,
                est_s=est_s, timeout_s=max(3600, 3 * est_s), asserts=False, launcher="ssrl", dataset="dapo", group=8,
                prompt_seed=prompt_seed, model=model, opts=json.dumps(opts, sort_keys=True) if opts else "",
                probe=json.dumps(probe, sort_keys=True), cuda_graph=cuda_graph, **PAPER)


def plan_mech_probe() -> list[Cell]:
    # (1) Layer selection overlap in stock SparseSpec (every layer selects for itself), on the validation prompts
    # and on held-out prompts. (2) Kernel traces for the cost model's two terms, measured directly: attention and
    # score-kernel time per verify-KV token, at 28 / 15 / 9 / 6 scoring layers, plus dense decoding's attention.
    return [_mech_cell("overlap_seed0", {}, PROBE_OVERLAP),
            _mech_cell("overlap_seed1", {}, PROBE_OVERLAP, prompt_seed=1),
            _mech_cell("kern_base", {}, PROBE_KERNELS),
            _mech_cell("kern_s2", OPT_SHARE2, PROBE_KERNELS),
            _mech_cell("kern_s4", OPT_SHARE4, PROBE_KERNELS),
            _mech_cell("kern_s7", OPT_SHARE7, PROBE_KERNELS),
            _mech_cell("kern_dense", {}, PROBE_KERNELS, config="dense", est_s=1200)]
    # No eager fallback cells: the profiler does record kernels replayed from CUDA graphs (probe_smoke
    # 20261213-0020, smoke_kernels_s4), and SparseSpec's speculative scheduler without CUDA graphs fails with an
    # illegal memory access (smoke_kernels_eager, same run).


def plan_probe_smoke() -> list[Cell]:
    # The probes' GPU code paths, short (4K-token answers), before mech_probe / exact_b1 (submit those with --after
    # this job; any failure halts it and cancels them). Overlap sampled often; two short kernel windows; one greedy
    # batch-1 sharing cell (asserts on, as exact_b1 runs). The eager kernel cell is gone (see plan_mech_probe).
    def cell(tag, opts, probe, cuda_graph=True):
        return Cell(f"smoke_{tag}", block="smoke", config="0.05", max_batch_size=256, num_requests=512,
                    clip_length=4096, rep=1, est_s=420, timeout_s=1800, asserts=False, launcher="ssrl", dataset="dapo",
                    group=8, prompt_seed=0, opts=json.dumps(opts, sort_keys=True) if opts else "",
                    probe=json.dumps(probe, sort_keys=True), cuda_graph=cuda_graph, smoke_checks=True, **PAPER)
    short_kernels = {"kernel_windows": 2, "kernel_first": 300, "kernel_every": 1500, "kernel_warmup": 5,
                     "kernel_active": 10}
    return [cell("overlap", {}, {"overlap_every": 4, "overlap_requests": 32}),
            cell("kernels_s4", OPT_SHARE4, short_kernels),
            Cell("smoke_b1_s4", block="smoke", config="0.05", max_batch_size=1, num_requests=2, clip_length=1024, rep=1,
                 est_s=300, timeout_s=1200, asserts=True, launcher="ssrl", dataset="dapo", group=1, temperature=0.0,
                 min_budget=PAPER_MIN_BUDGET, opts=json.dumps(OPT_SHARE4))]


def plan_exact_b1() -> list[Cell]:
    # Exactness without bf16 batch effects. At batch 1 every verification processes the same k + 1 = 7 tokens
    # whatever was drafted, so the target's GEMM shapes (and CUDA graph) are the same with and without sharing:
    # greedy outputs should be bit-identical to stock SparseSpec for the whole answer. At batch 16 (as exact_opt),
    # graphs-only and sharing-only against stock separate the two causes of the early divergence seen there.
    base = dict(block="exact", num_requests=16, clip_length=2048, rep=1, asserts=True, launcher="ssrl",
                dataset="dapo", group=1, temperature=0.0, config="0.05")
    b1 = dict(base, max_batch_size=1, est_s=900, timeout_s=3000)
    b16 = dict(base, max_batch_size=16, est_s=300, timeout_s=1500)

    def o(opts):
        return json.dumps(opts, sort_keys=True) if opts else ""
    return [Cell("b1_stock", **b1),
            Cell("b1_s2", opts=o(OPT_SHARE2), **b1),
            Cell("b1_s4", opts=o(OPT_SHARE4), **b1),
            Cell("b1_s7", opts=o(OPT_SHARE7), **b1),
            Cell("b1_gp_s4", opts=o({**FINAL_GP, **OPT_SHARE4}), **b1),
            Cell("b16_stock", **b16),
            Cell("b16_graphs", opts=o(OPT_GRAPHS), **b16),
            Cell("b16_s4", opts=o(OPT_SHARE4), **b16)]


MODEL_8B = "Qwen/Qwen3-8B"  # 36 layers, 32 query / 8 KV heads; download on the login node first (runbook)
OPT_8B_ARMS = {  # sharing alone on stock SparseSpec (the big-pool fix gains nothing here: host and GPU caps coincide)
    "dense": (256, {}, "dense"),
    "base": (256, {}),
    "s2": (256, OPT_SHARE2),
    "s4": (256, OPT_SHARE4),
}


def plan_opt_8b(reps: int = 3) -> list[Cell]:
    # Does score sharing carry over to a deeper model? Same workload and prompts (one Qwen3 tokenizer).
    cells = [dataclasses.replace(c, est_s=2400 if c.config == "dense" else 1500, timeout_s=5000)
             for c in _opt_cells(OPT_8B_ARMS, reps, est_s=1500)]
    return [*cells, dataclasses.replace(_mech_cell("overlap_8b", {}, PROBE_OVERLAP, est_s=1800), block="mech8b"),
            dataclasses.replace(_mech_cell("kern_8b_base", {}, PROBE_KERNELS, est_s=1800), block="mech8b"),
            dataclasses.replace(_mech_cell("kern_8b_s4", OPT_SHARE4, PROBE_KERNELS, est_s=1800), block="mech8b")]


def plan_opt_8b_confirm(reps: int = 4) -> list[Cell]:
    # opt_8b put base and s4 on one node in only 1 of 3 blocks. Node-paired replication on 64 new problems (prompt
    # seed 1): blocks of base + s4 (~40 min) fit one 90-minute job. Prediction: §9 (P5.3), unchanged.
    arms = {k: OPT_8B_ARMS[k] for k in ("base", "s4")}
    return [dataclasses.replace(c, timeout_s=5000) for c in _opt_cells(arms, reps, est_s=1500, prompt_seed=1)]


def plan_opt_8b_smoke() -> list[Cell]:
    # Every 8B code path once, short, before plan_opt_8b (submit it with --after this job): offloading, sharing at
    # 36 layers, acceptance and GPU memory headroom checked.
    def cell(tag, opts, config="0.05"):
        return Cell(f"smoke8b_{tag}", block="smoke", config=config, max_batch_size=256, num_requests=512,
                    clip_length=4096, rep=1, est_s=600, timeout_s=2400, asserts=False, launcher="ssrl", dataset="dapo",
                    group=8, prompt_seed=0, opts=json.dumps(opts, sort_keys=True) if opts else "",
                    smoke_checks=True, **PAPER)
    return [cell("s4", OPT_SHARE4), cell("base", {}), cell("dense", {}, "dense")]


SHARE_PLAN = "results/calibration/share_plan_qwen3-1.7b.json"  # scripts/analyze_overlap.py --write-plan


def load_share_plan(path: str = SHARE_PLAN) -> dict:
    p = ROOT / path
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run mech_probe, then scripts/analyze_overlap.py --write-plan {path}")
    return json.loads(p.read_text())


def plan_opt_overlap(reps: int = 3) -> list[Cell]:
    # Sources chosen from measured overlap against the fixed middle-of-group sources, at the same number of
    # scoring layers (9 and 15), on top of pool + graphs as in opt_final. Prediction (runbook): higher acceptance
    # at equal verification cost.
    return _opt_cells(plan_opt_overlap_arms(), reps, est_s=600)


def plan_opt_overlap_arms() -> dict:
    sp = load_share_plan()
    return {"gp": (256, FINAL_GP),
            "gp_s4": (256, {**FINAL_GP, **OPT_SHARE4}),
            "gp_ovl9": (256, {**FINAL_GP, "share_src": sp["L9"]["src"]}),
            "gp_s2": (256, {**FINAL_GP, **OPT_SHARE2}),
            "gp_ovl15": (256, {**FINAL_GP, "share_src": sp["L15"]["src"]})}


def plan_opt_overlap2(reps: int = 4) -> list[Cell]:
    # Re-test of P4.3 (predictions §11): in opt_overlap, rep1_gp_s4 and rep2_gp_s4 lost ~110 s each to multi-second
    # stalls while two jobs shared node4803, leaving one clean gp_s4 cell (on another node than its gp_ovl9). Only
    # the two arms P4.3 compares, on 64 new problems (prompt seed 1), so no problem from opt_overlap is reused.
    arms = {k: v for k, v in plan_opt_overlap_arms().items() if k in ("gp_s4", "gp_ovl9")}
    return _opt_cells(arms, reps, est_s=900, prompt_seed=1)


def plan_opt_smoke() -> list[Cell]:
    # GPU check of every new code path before the long plans (submit them with --after <this job>), run exactly
    # as those plans run: asserts OFF. (SparseSpec's KVPool.free_page_cpu asserts `idx not in self._free_cpu`, a
    # linear scan of the ~1.2M-entry CPU free list per page, so with asserts on every 1024-token restore takes
    # 12-18 s and the cell times out once offloading starts: jobs 32557628 and 32581731. Our own guards raise.)
    # 512 short requests (fills the pool, exercises offloading), acceptance and GPU memory headroom checked.
    # Also JIT-compiles the 512K-verify score kernel once, before parallel jobs would race to build it.
    def cell(tag, batch, opts):
        return Cell(f"smoke_{tag}", block="smoke", config="0.05", max_batch_size=batch, num_requests=512,
                    clip_length=4096, rep=1, est_s=420, timeout_s=1800, asserts=False, launcher="ssrl", dataset="dapo",
                    group=8, prompt_seed=0, opts=json.dumps(opts, sort_keys=True), smoke_checks=True, **PAPER)
    return [cell("full_s4", B_LARGE, SYSTEM_ARMS["full_s4"][1]),
            cell("full_s2_b256", 256, SYSTEM_ARMS["full_s2_b256"][1]),
            cell("guards", 256, {"graph_buckets": ""})]


PLANS: dict[str, Callable[[], list[Cell]]] = {"smoke": plan_smoke, "sweep_fixed": plan_sweep_fixed,
                                              "adapter_smoke": plan_adapter_smoke,
                                              "profile_rollout": plan_profile_rollout, "exactness": plan_exactness,
                                              "eval_adaptive": plan_eval_adaptive,
                                              "paper_rollout": plan_paper_rollout, "bundles": plan_bundles,
                                              "budget_sweep": plan_budget_sweep, "controller_v2": plan_controller_v2,
                                              "k_sweep": plan_k_sweep, "opt_smoke": plan_opt_smoke,
                                              "opt_ablation": plan_opt_ablation, "opt_system": plan_opt_system,
                                              "opt_final": plan_opt_final, "exact_opt": plan_exact_opt,
                                              "mech_probe": plan_mech_probe, "exact_b1": plan_exact_b1,
                                              "probe_smoke": plan_probe_smoke,
                                              "opt_8b_smoke": plan_opt_8b_smoke, "opt_8b": plan_opt_8b,
                                              "opt_8b_confirm": plan_opt_8b_confirm,
                                              "opt_overlap": plan_opt_overlap, "opt_overlap2": plan_opt_overlap2,
                                              "dense_check": plan_dense_check,
                                              "opt_confirm": plan_opt_confirm}
OPT_PLANS = ("opt_smoke", "opt_ablation", "opt_system", "opt_final", "mech_probe", "probe_smoke", "opt_8b_smoke",
             "opt_8b", "opt_overlap", "opt_overlap2", "opt_confirm", "opt_8b_confirm")
# Plans whose cells need a file another plan's analysis writes (their check fails until it exists).
PLAN_NEEDS_FILE = {"opt_overlap": SHARE_PLAN, "opt_overlap2": SHARE_PLAN}
# Model of a plan when it isn't SSRL_MODEL (env.sh). Prompts are still tokenized with SSRL_MODEL's tokenizer.
PLAN_MODEL: dict[str, str] = {"opt_8b_smoke": MODEL_8B, "opt_8b": MODEL_8B, "opt_8b_confirm": MODEL_8B}
PAPER_PLANS = ("paper_rollout", "bundles", "budget_sweep", "controller_v2", "k_sweep", "dense_check", *OPT_PLANS)
# Plans whose blocks must stay on one node: a job never takes a cell of a block another live job is running (in
# opt_overlap a job that had finished its own block ran rep3_gp_s4 on another node than rep3_gp_ovl9).
PLAN_KEEP_BLOCKS = {"opt_overlap2"}
# Plans in which any failed cell halts the plan (the job then exits non-zero, cancelling --after dependents).
PLAN_HALT_ON_FAILURE = {"opt_smoke", "opt_8b_smoke", "probe_smoke"}
# Largest budget a plan may use; it sets the KV pool cap (kv_cap.compute). Default kv_cap.S_MAX = 0.10.
PLAN_S_MAX: dict[str, float] = {"budget_sweep": max(map(float, SWEEP_BUDGETS)), **{p: 0.05 for p in (*OPT_PLANS, "dense_check")}}
# Minimum draft budget a plan uses (enters the draft-KV cap). Default kv_cap.NUM_MIN_BUDGET = 128.
PLAN_MIN_BUDGET: dict[str, int] = {p: PAPER_MIN_BUDGET for p in PAPER_PLANS}
# SparseSpec's draft-KV buffer for a plan (raised in memory via SSRL_MAX_DRAFT_KV). Default 131,072.
PLAN_DRAFT_KV: dict[str, int] = {"budget_sweep": SWEEP_DRAFT_KV}
# Largest --spec_stride a plan uses (each drafting request loads up to m + k - 1 extra tokens). Default kv_cap.K = 6.
PLAN_K_MAX: dict[str, int] = {"k_sweep": max(K_SWEEP)}
# Largest --max_batch_size a plan uses (enters the draft-KV cap). Default kv_cap.MAX_BATCH_SIZE = 256.
PLAN_MAX_BATCH: dict[str, int] = {p: B_LARGE for p in ("opt_smoke", "opt_ablation", "opt_system")}  # others: B = 256


def plan_model(plan: str) -> str:
    if plan in PLAN_MODEL:
        return os.environ.get("SSRL_PAPER_MODEL_8B") or PLAN_MODEL[plan]
    return os.environ.get("SSRL_PAPER_MODEL") or os.environ.get("SSRL_MODEL", "Qwen/Qwen3-1.7B")


def plan_cap(plan: str, model: str) -> dict:
    kw = dict(s_max=PLAN_S_MAX.get(plan, kv_cap.S_MAX), k=PLAN_K_MAX.get(plan, kv_cap.K),
              max_batch_size=PLAN_MAX_BATCH.get(plan, kv_cap.MAX_BATCH_SIZE),
              num_min_budget=PLAN_MIN_BUDGET.get(plan, kv_cap.NUM_MIN_BUDGET),
              max_draft_kv=PLAN_DRAFT_KV.get(plan, kv_cap.MAX_TOTAL_DRAFT_KV_LEN))
    cap = kv_cap.compute(model, **kw)
    if any(c.big_pool for c in PLANS[plan]()):
        big = kv_cap.compute(model, **kw, mirror_gib=kv_cap.BIG_POOL_MIRROR_GIB, gpu_max_mem_gb=kv_cap.BIG_POOL_MAX_MEM_GB)
        cap["big_pool"] = big
        cap["host_mem_need_gib"] = max(cap["host_mem_need_gib"], big["host_mem_need_gib"])  # the job's need
    return cap


def cell_cap(cap: dict, cell: Cell) -> dict:
    """The KV cap a cell runs with: the plan's, or its big pool (capped host mirror) when it has one."""
    if cell.big_pool:
        if "big_pool" not in cap:
            raise KeyError(f"{cell.tag}: big-pool cell but the plan's cap has no big_pool entry")
        return cap["big_pool"]
    return cap


def run_py_args(cell: Cell, model: str, max_mem_gb: int, result_dir: str) -> list[str]:
    return [
        "--model_name", model, "--num_requests", str(cell.num_requests), "--max_batch_size", str(cell.max_batch_size),
        "--clip_length", str(cell.clip_length), "--max_mem_per_rank", str(max_mem_gb), "--kv_cache", cell.kv_cache,
        "--budget_ratio", f"{cell.budget_ratio:g}",
        *(COMMON_FLAGS if cell.cuda_graph else tuple(f for f in COMMON_FLAGS if f != "--cuda_graph")),
        "--result_dir", result_dir,
        # argparse keeps the last --temperature: only cells that differ from COMMON_FLAGS' 0.6 add one
        *([] if cell.temperature == 0.6 else ["--temperature", f"{cell.temperature:g}"]),
        *([] if cell.min_budget == kv_cap.NUM_MIN_BUDGET else ["--num_min_budget", str(cell.min_budget)]),
        *([] if cell.k == kv_cap.K else ["--spec_stride", str(cell.k)]),
    ]


# ---------------------------------------------------------------------------------------
# failure classification (searched in the tail of a failed attempt's log)
NODE_PATTERNS = [
    (r"uncorrectable ECC|ECC error", "GPU ECC error"),
    (r"busy or unavailable|cudaErrorDevicesUnavailable", "GPU busy or unavailable"),
    (r"Found no NVIDIA driver|NVIDIA-SMI has failed", "no NVIDIA driver"),
    (r"Stale file handle|Transport endpoint is not connected|Input/output error", "filesystem error"),
    (r"No space left on device", "local disk full"),
]
ENV_PATTERNS = [  # the same failure would hit every cell: halt the plan
    (r"ModuleNotFoundError|ImportError: ", "import error"),
    (r"run\.py: error: ", "run.py rejected its arguments"),
    (r"Missing required HF config fields", "HF config incompatible with SparseSpec"),
    (r"undefined symbol", "binary/ABI mismatch"),
    (r"version `(GLIBCXX|GLIBC|CXXABI)_[0-9.]+' not found", "C/C++ runtime too old (gcc 12 lib64 not on LD_LIBRARY_PATH?)"),
    (r"cannot open shared object file", "shared library missing"),
    (r"std::bad_alloc", "std::bad_alloc (was a vLLM wheel ABI mismatch before)"),
    # not "offline mode is enabled" alone: datasets prints that as a warning when it uses the cache fine
    (r"LocalEntryNotFoundError|OfflineModeIsEnabled|Couldn't reach .*offline", "model or dataset missing from the HF cache"),
    (r"no kernel image is available", "kernels not built for this GPU"),
    (r"CUDA driver version is insufficient", "driver too old"),
    (r"Disk quota exceeded", "disk quota exceeded"),
]
CELL_FATAL_PATTERNS = [(r"AssertionError", "SparseSpec assertion failed"),  # deterministic: don't retry
                       (r"SSRL_SMOKE_CHECK FAILED", "smoke check failed"),
                       (r"BufferOverflow", "SparseSpec index buffer would overflow")]
CELL_PATTERNS = [
    (r"OutOfMemoryError|CUDA out of memory", "GPU out of memory"),
    (r"illegal memory access", "illegal memory access"),
    (r"Signal 9 \(SIGKILL\)|exitcode\s*:\s*-9\b", "killed by SIGKILL"),
    (r"Traceback \(most recent call last\)", "python exception"),
]


def classify_failure(log_tail: str) -> tuple[str, str]:
    """-> (kind, reason); kind is node | env | cell_fatal | failed."""
    for kind, patterns in (("node", NODE_PATTERNS), ("env", ENV_PATTERNS), ("cell_fatal", CELL_FATAL_PATTERNS),
                           ("failed", CELL_PATTERNS)):
        for pat, reason in patterns:
            if re.search(pat, log_tail):
                return kind, reason
    return "failed", "non-zero exit"


# ---------------------------------------------------------------------------------------
# shared state
def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def me() -> dict:
    return {"job": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(), "pid": os.getpid(),
            "node": os.environ.get("SLURMD_NODENAME")}


def slurm_owner_alive(owner: dict) -> bool:
    """Is the process holding a lock still running? Unknown counts as alive (never double-run)."""
    mine, job = me(), owner.get("job")
    if not job or job == mine["job"]:
        # No Slurm, or a lock left by an earlier run of this same (requeued) job: check the pid.
        if owner.get("host") != mine["host"]:
            return not job  # requeued onto another host -> dead; no Slurm, other host -> can't tell
        try:
            os.kill(int(owner["pid"]), 0)
            return True
        except PermissionError:
            return True
        except (ProcessLookupError, ValueError, KeyError, TypeError):
            return False
    try:
        p = subprocess.run(["squeue", "-h", "-j", str(owner["job"]), "-o", "%T"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return True
    if p.returncode != 0:
        return "Invalid job id" not in p.stderr
    return p.stdout.strip() in {"RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "STOPPED"}


class Store:
    def __init__(self, out: Path, cells: list[Cell], owner_alive: Callable[[dict], bool] = slurm_owner_alive):
        self.out, self.cells, self.owner_alive = Path(out), cells, owner_alive
        self.keep_blocks = False  # never take a cell of a block another live job is running (PLAN_KEEP_BLOCKS)
        (self.out / "cells").mkdir(parents=True, exist_ok=True)

    def dir(self, tag: str) -> Path:
        d = self.out / "cells" / tag
        d.mkdir(parents=True, exist_ok=True)
        return d

    def result(self, tag: str) -> dict | None:
        p = self.dir(tag) / "result.json"
        return json.loads(p.read_text()) if p.exists() else None

    def attempts(self, tag: str) -> list[dict]:
        p = self.dir(tag) / "attempts.jsonl"
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []

    def counted_failures(self, tag: str) -> int:
        return sum(a["outcome"] in {"failed", "timeout", "cell_fatal"} for a in self.attempts(tag))

    def lock_owner(self, tag: str) -> dict | None:
        p = self.dir(tag) / "lock"
        try:
            text = p.read_text()
            return json.loads(text) if text.strip() else {"_empty": True, "age_s": time.time() - p.stat().st_mtime}
        except FileNotFoundError:
            return None
        except json.JSONDecodeError:
            return {"_empty": True, "age_s": 0.0}

    def _alive(self, owner: dict) -> bool:
        if owner.get("_empty"):  # being written right now, or its writer died mid-write
            return owner["age_s"] < 120
        return self.owner_alive(owner)

    def state(self, tag: str) -> str:
        r = self.result(tag)
        if r:
            return "done" if r["status"] == "ok" else "failed"
        owner = self.lock_owner(tag)
        return "running" if owner is not None and self._alive(owner) else "pending"

    def try_claim(self, tag: str) -> bool:
        d, owner = self.dir(tag), me()
        stale = self.lock_owner(tag)
        if stale is not None:
            if self._alive(stale):
                return False
            try:  # rename, never delete: two jobs breaking the same stale lock can't both win
                os.replace(d / "lock", d / f"lock.stale-{int(time.time())}-{os.getpid()}")
            except FileNotFoundError:
                return False
            self.record_attempt(tag, {"outcome": "abandoned", "reason": "owner died", "owner": stale})
        try:
            fd = os.open(d / "lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps({**owner, "t": time.time()}))
        if self.result(tag) is not None:  # another job finished it between our look and our claim
            self.release(tag)
            return False
        return True

    def release(self, tag: str) -> None:
        with contextlib.suppress(FileNotFoundError):
            os.replace(self.dir(tag) / "lock", self.dir(tag) / f"lock.released-{int(time.time())}-{os.getpid()}")

    def record_attempt(self, tag: str, row: dict) -> None:
        _append_jsonl(self.dir(tag) / "attempts.jsonl", {"t": time.time(), **me(), **row})

    def finish(self, tag: str, result: dict) -> None:
        _atomic_write(self.dir(tag) / "result.json", json.dumps(result, indent=2, default=str) + "\n")

    def halted(self) -> dict | None:
        p = self.out / "HALT"
        return json.loads(p.read_text()) if p.exists() else None

    def halt(self, reason: str, **detail) -> None:
        if not self.halted():
            _atomic_write(self.out / "HALT", json.dumps({"reason": reason, "t": time.time(), **me(), **detail}, indent=2))

    def estimate_s(self, cell: Cell) -> float:
        seen = [r["duration_s"] for c in self.cells if c.shape == cell.shape and (r := self.result(c.tag)) and r["status"] == "ok"]
        return max(seen) * 1.2 + 60 if seen else cell.est_s

    def next_cell(self, current_block: str | None, time_left_s: float) -> Cell | str | None:
        """The next cell to run, "out_of_time" if cells are waiting but none fits, or None."""
        states = {c.tag: self.state(c.tag) for c in self.cells}
        pending = [c for c in self.cells if states[c.tag] == "pending"]
        if not pending:
            return None
        fits = [c for c in pending if self.estimate_s(c) + SAFETY_S <= time_left_s]
        if not fits:
            return "out_of_time"
        untouched = {c.block for c in self.cells} - {c.block for c in self.cells if states[c.tag] != "pending"}
        busy = {c.block for c in self.cells if states[c.tag] == "running"} - {current_block}
        rest = [c for c in fits if c.block not in busy] if self.keep_blocks else fits
        for pick in ([c for c in fits if c.block == current_block], [c for c in fits if c.block in untouched], rest):
            if pick:
                return pick[0]
        return None

    def summary(self) -> dict:
        states = {c.tag: self.state(c.tag) for c in self.cells}
        counts = {s: sum(v == s for v in states.values()) for s in ("done", "failed", "running", "pending")}
        halted = self.halted()
        return {"out": str(self.out), "n_cells": len(self.cells), **counts, "halted": halted,
                "pending_runnable": 0 if halted else counts["pending"], "states": states}


# ---------------------------------------------------------------------------------------
# running cells inside a job
_INTERRUPTED = False


def _on_signal(signum, _frame):  # Slurm time limit / preemption / scancel
    global _INTERRUPTED
    _INTERRUPTED = True


def time_left_s() -> float:
    end = os.environ.get("SLURM_JOB_END_TIME")
    if end and end.isdigit():
        return int(end) - time.time()
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return math.inf
    try:
        t = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%L"], capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return math.inf
    if not t or not t[0].isdigit():
        return math.inf
    days = 0
    if "-" in t:
        d, t = t.split("-")
        days = int(d)
    parts = [int(x) for x in t.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return days * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def gpu_mem_used_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60, check=True).stdout
        return max(int(x) for x in out.split())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _gib(b: int | None) -> str:
    return "unknown" if b is None else f"{b / 2**30:.0f} GiB"


CGROUP_ROOT = Path("/sys/fs/cgroup")


def _job_cgroup_dirs(proc_cgroup: str | None = None, root: Path = CGROUP_ROOT) -> list[tuple[str, Path]]:
    """(version, dir) for this process's memory cgroup and its ancestors, nearest first.

    cgroup v2: the "0::<path>" line, files memory.max / memory.events. cgroup v1 (Engaging's
    compute nodes, RHEL 8): the "<n>:...memory...:<path>" line under <root>/memory, files
    memory.limit_in_bytes / memory.oom_control. A v2-only reader saw nothing there, so job
    30703499's host OOM went undetected and was retried as a plain SIGKILL.
    """
    try:
        text = proc_cgroup if proc_cgroup is not None else Path("/proc/self/cgroup").read_text()
    except OSError:
        return []
    found: list[tuple[str, Path]] = []
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, ctrls, rel = parts
        if "memory" in ctrls.split(","):
            found = [("v1", root / "memory" / rel.lstrip("/"))]
            break
        if ctrls == "" and not found:
            found = [("v2", root / rel.lstrip("/"))]
    out = []
    for ver, d in found:
        base = root / "memory" if ver == "v1" else root
        while d != base and d != d.parent:
            out.append((ver, d))
            d = d.parent
    return out


def job_mem_limit_bytes(proc_cgroup: str | None = None, root: Path = CGROUP_ROOT) -> int | None:
    """The tightest memory limit above us, else Slurm's --mem; None outside a limited job."""
    limits = []
    for ver, d in _job_cgroup_dirs(proc_cgroup, root):
        with contextlib.suppress(OSError, ValueError):
            v = (d / ("memory.max" if ver == "v2" else "memory.limit_in_bytes")).read_text().strip()
            if v != "max" and int(v) < 2**60:  # v1 reports "unlimited" as ~2^63
                limits.append(int(v))
    if limits:
        return min(limits)
    mb = os.environ.get("SLURM_MEM_PER_NODE")
    return int(mb) * 2**20 if mb and mb.isdigit() else None


def oom_kill_count(proc_cgroup: str | None = None, root: Path = CGROUP_ROOT) -> int | None:
    """Host OOM kills in this job so far (both versions count descendants' kills)."""
    counts = []
    for ver, d in _job_cgroup_dirs(proc_cgroup, root):
        with contextlib.suppress(OSError, ValueError):
            for l in (d / ("memory.events" if ver == "v2" else "memory.oom_control")).read_text().splitlines():
                key, _, v = l.partition(" ")
                if key == "oom_kill":
                    counts.append(int(v))
    return max(counts) if counts else None


class NodeProblem(RuntimeError):
    pass


class Runner:
    def __init__(self, store: Store, model: str, serve_dir: Path, cap: dict,
                 time_left: Callable[[], float] = time_left_s, check_gpu_free: bool = True,
                 mem_limit: Callable[[], int | None] = job_mem_limit_bytes,
                 oom_kills: Callable[[], int | None] = oom_kill_count):
        self.store, self.model, self.serve_dir, self.cap = store, model, Path(serve_dir), cap
        self.time_left, self.check_gpu_free = time_left, check_gpu_free
        self.mem_limit, self.oom_kills = mem_limit, oom_kills
        self.halt_on_failure = False  # set for PLAN_HALT_ON_FAILURE plans

    # overridden in tests
    def execute(self, cell: Cell, argv: list[str], log: Path, timeout_s: float, env: dict) -> tuple[int | None, str]:
        """Run argv; -> (returncode or None, "ok" | "timeout" | "interrupted")."""
        with open(log, "w") as f:
            p = subprocess.Popen(argv, cwd=self.serve_dir, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            deadline = time.time() + timeout_s
            while True:
                try:
                    return p.wait(timeout=5), "ok"
                except subprocess.TimeoutExpired:
                    if _INTERRUPTED or time.time() > deadline:
                        self._kill(p)
                        return p.returncode, "interrupted" if _INTERRUPTED else "timeout"

    @staticmethod
    def _kill(p: subprocess.Popen) -> None:
        for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 30)):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, sig)
            try:
                p.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def _wait_gpu_free(self) -> None:
        if not self.check_gpu_free:
            return
        for _ in range(12):
            used = gpu_mem_used_mib()
            if used is None:
                raise NodeProblem("nvidia-smi stopped responding")
            if used < 2048:
                return
            time.sleep(5)
        raise NodeProblem(f"GPU memory still in use ({used} MiB) after the previous run exited")

    def run_cell(self, cell: Cell) -> str:
        """-> outcome: ok | failed | timeout | cell_fatal | env | node | interrupted."""
        st, d = self.store, self.store.dir(cell.tag)
        n = len(st.attempts(cell.tag)) + 1
        # absolute: run.py runs with cwd=SparseSpec/serve, so relative paths landed in its checkout
        log, rdir = d / f"attempt{n}.log", (d / f"attempt{n}").resolve()
        script = "run.py" if cell.launcher == "run.py" else str(HERE / "ssrl_run.py")
        argv = ["torchrun", "--standalone", "--nproc_per_node=1", script,
                *run_py_args(cell, cell.model_path(self.model), cell_cap(self.cap, cell)["max_mem_per_rank_gb"], str(rdir))]
        env = dict(os.environ, PYTHONFAULTHANDLER="1")
        env.pop("PYTHONOPTIMIZE", None)
        for k in ("SSRL_POLICY", "SSRL_ITER_LOG", "SSRL_DATASET", "SSRL_GROUP", "SSRL_PROMPT_SEED", "SSRL_PROMPT_FILE",
                  "SSRL_IGNORE_EOS", "SSRL_MAX_DRAFT_KV", "SSRL_WINDOW", "SSRL_K_POLICY", "SSRL_OPTS", "SSRL_SMOKE_CHECKS",
                  "SSRL_PROBE"):
            env.pop(k, None)
        if cell.launcher == "ssrl":
            env.update(SSRL_POLICY=cell.policy or json.dumps({"type": "fixed"}), SSRL_ITER_LOG=str(rdir / "iterations.jsonl"))
            if cell.k != kv_cap.K:  # ssrl_run's default window (8) is one cycle at k = 6
                env["SSRL_WINDOW"] = str(cell.window)
            if cell.k_policy:
                env["SSRL_K_POLICY"] = cell.k_policy
            if cell.opts:
                env["SSRL_OPTS"] = cell.opts
            if cell.smoke_checks:
                env["SSRL_SMOKE_CHECKS"] = "1"
            if cell.probe:
                env["SSRL_PROBE"] = cell.probe
            draft_kv = cell_cap(self.cap, cell).get("max_draft_kv", kv_cap.MAX_TOTAL_DRAFT_KV_LEN)
            if draft_kv != kv_cap.MAX_TOTAL_DRAFT_KV_LEN:  # the pool cap assumed this buffer size
                env["SSRL_MAX_DRAFT_KV"] = str(draft_kv)
            if cell.prompt_file:
                env["SSRL_PROMPT_FILE"] = os.path.expandvars(cell.prompt_file)
            if cell.ignore_eos:
                env["SSRL_IGNORE_EOS"] = "1"
        if cell.dataset == "dapo":
            env.update(SSRL_DATASET="dapo", SSRL_GROUP=str(cell.group), SSRL_PROMPT_SEED=str(cell.prompt_seed))
        if not cell.asserts:
            env["PYTHONOPTIMIZE"] = "1"
        timeout = max(60.0, min(cell.timeout_s, self.time_left() - SAFETY_S / 2))
        self._wait_gpu_free()
        t0 = time.time()
        oom0 = self.oom_kills()
        print(f"==== [{time.strftime('%H:%M:%S')}] {cell.tag} attempt {n} (timeout {timeout:.0f}s)", flush=True)
        rc, how = self.execute(cell, argv, log, timeout, env)
        dur = time.time() - t0
        oom1 = self.oom_kills()
        text = log.read_text(errors="replace") if log.exists() else ""
        row = parse_run_log(text)
        base = {"attempt": n, "rc": rc, "duration_s": round(dur, 1), "log": str(log)}

        if oom0 is not None and oom1 is not None and oom1 > oom0 and how != "interrupted":
            why = (f"host RAM OOM-kill (job memory limit {_gib(self.mem_limit())}, "
                   f"needs ~{self.cap.get('host_mem_need_gib', '?')} GiB incl. pinned KV mirror)")
            st.record_attempt(cell.tag, {**base, "outcome": "env", "reason": why})
            st.halt(f"{why} in {cell.tag}", log=str(log))
            return "env"
        if how in {"interrupted", "timeout"}:
            st.record_attempt(cell.tag, {**base, "outcome": how, "reason": how})
            return how
        hook = next((json.loads(l[13:]) for l in reversed(text.splitlines()) if l.startswith("SSRL_SUMMARY ")), None)
        hook_missing = cell.launcher == "ssrl" and hook is None
        if rc == 0 and row["completed"] and not hook_missing:
            pool_k, ccap = row.get("pool_tokens_k"), cell_cap(self.cap, cell)["cap_tokens"]
            if pool_k is None or pool_k * 1024 > ccap:
                why = "no 'tokens per rank' line in the log" if pool_k is None else f"pool {pool_k}K > cap {ccap}"
                st.record_attempt(cell.tag, {**base, "outcome": "env", "reason": why})
                st.halt(f"KV pool check failed in {cell.tag}: {why}", log=str(log))
                return "env"
            from sparsespec_rl.results import run_metadata

            st.finish(cell.tag, {
                "status": "ok", "cell": dataclasses.asdict(cell), "kv_cache": cell.kv_cache, "budget_ratio": cell.budget_ratio,
                "hook_summary": hook, "model": cell.model_path(self.model),
                "attempt": n, "duration_s": round(dur, 1), "parsed": row, "run_py_args": argv, "kv_cap": self.cap,
                "python_optimize": not cell.asserts, "log": str(log), "result_dir": str(rdir), "cell_cap": cell_cap(self.cap, cell),
                "meta": run_metadata(seed=330, checkpoint_id=f"base:{self.model}", config={"plan_cell": cell.tag}),
            })
            st.record_attempt(cell.tag, {**base, "outcome": "ok", "output_tok_s": row["output_tok_s"]})
            return "ok"
        tail = "\n".join(text.splitlines()[-200:])
        if rc != 0:
            kind, reason = classify_failure(tail)
        else:
            kind, reason = "failed", ("no SSRL_SUMMARY: hook did not run" if row["completed"] else "exit 0 but no results table")
        st.record_attempt(cell.tag, {**base, "outcome": kind, "reason": reason})
        if kind == "env":
            st.halt(f"{reason} in {cell.tag}", log=str(log))
        if kind in {"failed", "cell_fatal"} and (kind == "cell_fatal" or st.counted_failures(cell.tag) >= MAX_ATTEMPTS):
            st.finish(cell.tag, {"status": "failed", "cell": dataclasses.asdict(cell), "reason": reason,
                                 "attempts": st.attempts(cell.tag)})
        return kind

    def host_mem_problem(self) -> str | None:
        need, limit = self.cap.get("host_mem_need_gib"), self.mem_limit()
        if need is None or limit is None or limit >= need * 2**30:
            return None
        return (f"job memory limit {_gib(limit)} < ~{need} GiB needed (SparseSpec pins "
                f"{self.cap.get('host_pinned_gib')} GiB of host RAM for the KV pool): raise #SBATCH --mem")

    def run(self) -> int:
        st, block, consecutive = self.store, None, 0
        why = self.host_mem_problem()
        if why and not st.halted():
            st.halt(why)  # running would hang the node in pinned allocation, then OOM-kill
        while True:
            if _INTERRUPTED:
                return EXIT_OUT_OF_TIME
            if st.halted():
                print(f"HALTED: {st.halted()['reason']}", flush=True)
                return EXIT_HALTED
            nxt = st.next_cell(block, self.time_left())
            if nxt is None:
                return EXIT_OK
            if nxt == "out_of_time":
                print(f"out of time: {self.time_left():.0f}s left, cells still waiting", flush=True)
                return EXIT_OUT_OF_TIME
            if not st.try_claim(nxt.tag):
                time.sleep(1)
                continue
            try:
                outcome = self.run_cell(nxt)
            except NodeProblem as e:
                st.record_attempt(nxt.tag, {"outcome": "node", "reason": str(e)})
                print(f"NODE PROBLEM: {e}", flush=True)
                return EXIT_NODE
            except OSError as e:  # results dir on scratch went away mid-run
                print(f"NODE PROBLEM (filesystem): {e}", flush=True)
                return EXIT_NODE
            finally:
                st.release(nxt.tag)
            block = nxt.block
            print(f"     -> {outcome}", flush=True)
            if outcome == "ok":
                consecutive = 0
            elif outcome == "node":
                return EXIT_NODE
            elif outcome == "interrupted":
                return EXIT_OUT_OF_TIME
            elif outcome in {"failed", "timeout", "cell_fatal"}:
                if self.halt_on_failure:
                    st.halt(f"{nxt.tag}: {outcome} (any failure halts this plan)")
                    continue
                consecutive += 1
                if consecutive >= MAX_CONSECUTIVE_FAILURES:
                    st.halt(f"{consecutive} consecutive failed cells in job {me()['job']}")


# ---------------------------------------------------------------------------------------
# environment fingerprint and smoke marker
def fingerprint_from_freeze(freeze: str, sparsespec_commit: str) -> str:
    """Hash of the installed packages, excluding this repo, independent of where it's computed.

    pip writes an editable git submodule's `&subdirectory=` relative to a host-dependent
    directory: `../../../3rdparty/vllm` on the login node but
    `../../../../../../../../../home/example/src/SparseSpec/3rdparty/vllm` in a job, for the same
    install. The URL and commit before it identify the package, so the suffix is dropped.
    """
    lines = sorted(re.sub(r"&subdirectory=\S*", "", line) for line in freeze.splitlines()
                   if line.strip() and not line.startswith("#") and "sparsespec-rl" not in line.lower()
                   and "sparsespec_rl" not in line.lower())
    blob = "\n".join([sparsespec_commit, *lines])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def env_fingerprint() -> str:
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=300, check=True)
    return fingerprint_from_freeze(freeze.stdout, os.environ.get("SSRL_SPARSESPEC_COMMIT", "?"))


def smoke_marker_dir() -> Path:
    return ROOT / "results" / "smoke" / "passed"


# ---------------------------------------------------------------------------------------
# login-node dry run
def extract_run_py(run_py: Path) -> tuple[argparse.ArgumentParser, list[ast.stmt], ast.FunctionDef | None]:
    """run.py's argparse parser, the asserts right after parse_args() and get_req_queue,
    taken from its source: importing run.py needs a GPU."""
    tree = ast.parse(run_py.read_text())

    def is_main(test: ast.expr) -> bool:
        return (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == "__name__"
                and any(isinstance(c, ast.Constant) and c.value == "__main__" for c in test.comparators))

    main = next(n for n in tree.body if isinstance(n, ast.If) and is_main(n.test))
    body = [s for s in main.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]

    def parse_call(s: ast.stmt) -> str | None:
        if (isinstance(s, ast.Assign) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute)
                and s.value.func.attr == "parse_args" and isinstance(s.value.func.value, ast.Name)):
            return s.value.func.value.id
        return None

    i = next(k for k, s in enumerate(body) if parse_call(s))
    name = parse_call(body[i])
    ns: dict = {"argparse": argparse}
    exec(compile(ast.Module(body=body[:i], type_ignores=[]), str(run_py), "exec"), ns)
    asserts = []
    for s in body[i + 1:]:
        if not isinstance(s, ast.Assert):
            break
        asserts.append(s)
    grq = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_req_queue"), None)
    return ns[name], asserts, grq


def validate_run_py_args(parser: argparse.ArgumentParser, asserts: list[ast.stmt], argv: list[str]) -> argparse.Namespace:
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        try:
            args = parser.parse_args(argv)
        except SystemExit:
            raise ValueError(err.getvalue().strip().splitlines()[-1]) from None
    exec(compile(ast.Module(body=asserts, type_ignores=[]), "run.py asserts", "exec"), {"args": args})
    return args


PROBE_IMPORTS = ["torch", "transformers", "datasets", "tabulate", "vllm", "vllm._C", "flashinfer",
                 "serve.model.config", "serve.utils", "serve.request.kv_cache_ptr.pillar"]


def cmd_probe(a: argparse.Namespace) -> int:
    """Runs in a subprocess with CUDA's stub libcuda: imports, model config, tokenizer, dataset."""
    sys.path.insert(0, os.environ["SSRL_SPARSESPEC_DIR"])
    rep: dict = {}
    import importlib

    for m in PROBE_IMPORTS:
        try:
            mod = importlib.import_module(m)
            rep[f"import {m}"] = ["ok", str(getattr(mod, "__version__", "")), str(getattr(mod, "__file__", ""))]
        except BaseException as e:  # noqa: BLE001 - report everything, including SystemExit from C extensions
            rep[f"import {m}"] = ["FAIL", f"{type(e).__name__}: {e}", ""]
    # dlopen every compiled FlashInfer JIT kernel and the RAPIDS libs they link to. Imports alone
    # miss these: pillar's top-k kernel is loaded only when a sparse KVPool is built, and in job
    # 30640664 it failed with `GLIBCXX_3.4.29' not found` (/lib64's libstdc++ is too old).
    import ctypes
    import glob

    sos = sorted(glob.glob(os.path.expanduser("~/.cache/flashinfer/*/cached_ops/*/*.so")))
    sos += sorted(glob.glob(os.path.join(sys.prefix, "lib", "librapids*.so")))
    bad = []
    for so in sos:
        try:
            ctypes.CDLL(so)
        except OSError as e:
            bad.append(f"{Path(so).name[:50]}: {str(e)[:160]}")
    n_topk = sum("topk" in s for s in sos)
    rep["native libs"] = ["FAIL" if bad else "ok", {"loaded": len(sos) - len(bad), "failed": bad, "topk_kernels": n_topk}]
    try:
        from serve.model.config import ModelArgs

        cfg = ModelArgs.from_name(a.model)
        rep["model_config"] = ["ok", {"max_position_embeddings": getattr(cfg, "max_position_embeddings", None),
                                      "element_size": cfg.element_size()}]
    except BaseException as e:  # noqa: BLE001
        rep["model_config"] = ["FAIL", f"{type(e).__name__}: {e}"]
    try:
        from datasets import load_dataset
        from transformers import AutoTokenizer

        _, _, grq = extract_run_py(Path(os.environ["SSRL_SPARSESPEC_DIR"]) / "serve" / "run.py")

        class Request:  # stand-in for serve.request.Request (which needs a GPU to import)
            def __init__(self, token_ids, desired_output_length):
                self.token_ids, self.desired_output_length = token_ids, desired_output_length

        ns = {"load_dataset": load_dataset, "Request": Request}
        exec(compile(ast.Module(body=[grq], type_ignores=[]), "run.py:get_req_queue", "exec"), ns)
        tok = AutoTokenizer.from_pretrained(a.model)
        reqs = ns["get_req_queue"](num_requests=a.num_requests, dataset_name="aime", tokenizer=tok, clip_length=a.clip)
        lens = [len(r.token_ids) for r in reqs]
        ok = len(reqs) == a.num_requests and min(lens) > 0
        rep["requests"] = ["ok" if ok else "FAIL", {"n": len(reqs), "max_prompt_tokens": max(lens), "min": min(lens)}]
    except BaseException as e:  # noqa: BLE001
        rep["requests"] = ["FAIL", f"{type(e).__name__}: {e}"]
    print("PROBE " + json.dumps(rep, default=str))
    return 0


PLAN_SCRIPTS = {"smoke": "smoke.sbatch", "sweep_fixed": "sweep_fixed.sbatch", "adapter_smoke": "sweep_fixed.sbatch",
                "profile_rollout": "sweep_fixed.sbatch", "exactness": "sweep_fixed.sbatch",
                "eval_adaptive": "sweep_fixed.sbatch", "paper_rollout": "sweep_fixed.sbatch",
                "bundles": "sweep_fixed.sbatch", "budget_sweep": "sweep_fixed.sbatch",
                "controller_v2": "sweep_fixed.sbatch", "k_sweep": "sweep_fixed.sbatch",
                "exact_opt": "sweep_fixed.sbatch", "exact_b1": "sweep_fixed.sbatch", "dense_check": "sweep_fixed.sbatch",
                **{p: "sweep_fixed.sbatch" for p in OPT_PLANS}}
ARCH_KEYS = ("architectures", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
             "head_dim", "intermediate_size", "vocab_size")


def sbatch_mem_gib(script_text: str) -> float | None:
    """GiB from the script's '#SBATCH --mem=<n>[K|M|G|T]' (Slurm default unit: M)."""
    m = re.search(r"^#SBATCH\s+--mem[= ](\d+(?:\.\d+)?)([KMGT]?)B?\s*$", script_text, re.M | re.I)
    if not m:
        return None
    return float(m.group(1)) * {"K": 2**-20, "M": 2**-10, "": 2**-10, "G": 1, "T": 1024}[m.group(2).upper()]


def _sh(cmd: list[str], timeout: int = 300, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)


def cmd_check(a: argparse.Namespace) -> int:
    cells = PLANS[a.plan]()
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    rows: list[tuple[str, str, str]] = []

    def add(name: str, fn: Callable[[], str]) -> None:
        try:
            detail = fn()
            rows.append((name, "warn" if detail.startswith("WARN") else "ok", detail))
        except Exception as e:  # noqa: BLE001
            rows.append((name, "FAIL", f"{type(e).__name__}: {e}"))

    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise AssertionError(msg)

    env = os.environ
    model = plan_model(a.plan)
    ss_dir = Path(env.get("SSRL_SPARSESPEC_DIR", "/nonexistent"))

    def c_env() -> str:
        missing = [v for v in ("SSRL_SPARSESPEC_DIR", "SSRL_SPARSESPEC_COMMIT", "SSRL_MODEL", "SSRL_SCRATCH",
                               "SSRL_PROVIDER", "HF_HOME", "CUDA_HOME") if not env.get(v)]
        need(not missing, f"unset: {missing} (source env.sh)")
        return f"provider={env['SSRL_PROVIDER']} model={model}"

    def c_sparsespec() -> str:
        head = _sh(["git", "-C", str(ss_dir), "rev-parse", "HEAD"]).stdout.strip()
        need(head.startswith(PINNED_SPARSESPEC), f"SparseSpec HEAD {head} is not {PINNED_SPARSESPEC}")
        need(head == env.get("SSRL_SPARSESPEC_COMMIT"), "env.sh SSRL_SPARSESPEC_COMMIT differs from HEAD")
        dirty = _sh(["git", "-C", str(ss_dir), "status", "--porcelain", "--untracked-files=no"]).stdout.strip()
        need(not dirty, f"tracked files modified: {dirty[:200]}")
        sub = _sh(["git", "-C", str(ss_dir), "submodule", "status", "--recursive"]).stdout.splitlines()
        bad = [s for s in sub if s[:1] in "+-U"]
        need(not bad, f"submodules off their pinned commits: {bad}")
        return f"{head[:12]}, {len(sub)} submodules pinned"

    def c_pip() -> str:
        p = _sh([sys.executable, "-m", "pip", "check"])
        need(p.returncode == 0, (p.stdout + p.stderr).strip()[:400])
        return "pip check clean"

    def c_lock() -> str:
        if not LOCKFILE.exists():
            return "WARN no requirements.lock (bash scripts/engaging/setup.sh lock)"
        want = {l for l in LOCKFILE.read_text().splitlines() if l.strip() and not l.startswith("#")}
        have = set(_sh([sys.executable, "-m", "pip", "freeze", "--exclude-editable"]).stdout.splitlines())
        have = {l for l in have if l.strip() and not l.startswith("#")}
        drift = sorted(want ^ have)
        need(not drift, f"{len(drift)} lines differ from requirements.lock: {drift[:8]}")
        return f"{len(want)} packages match requirements.lock"

    probe: dict = {}

    def c_probe() -> str:
        cuda = env.get("CUDA_HOME", "")
        stub = Path(cuda) / "lib64" / "stubs" / "libcuda.so"
        with tempfile.TemporaryDirectory() as td:
            penv = dict(env)
            if not Path("/dev/nvidia0").exists():  # login node: CUDA's stub driver lets the extensions load
                need(stub.exists(), f"no CUDA stub at {stub}")
                os.symlink(stub, Path(td) / "libcuda.so.1")
                penv["LD_LIBRARY_PATH"] = f"{td}:{env.get('LD_LIBRARY_PATH', '')}"
            n = max(c.num_requests for c in cells)
            clip = max(c.clip_length for c in cells)
            p = _sh([sys.executable, __file__, "_probe", "--model", model, "--num-requests", str(n), "--clip", str(clip)],
                    timeout=1200, env=penv)
        line = next((l for l in p.stdout.splitlines() if l.startswith("PROBE ")), None)
        need(line is not None, f"probe crashed (rc {p.returncode}): {(p.stderr or p.stdout)[-600:]}")
        probe.update(json.loads(line[6:]))
        return "ran"

    def c_imports() -> str:
        bad = {k: v[1] for k, v in probe.items() if k.startswith("import") and v[0] != "ok"}
        need(not bad, f"{bad}")
        v = {k.split()[1]: probe[k][1] for k in probe if k.startswith("import")}
        for pkg, want in EXPECTED_VERSIONS.items():
            need(v.get(pkg, "").startswith(want), f"{pkg} {v.get(pkg)} != {want}")
        fi, vl = probe["import flashinfer"][2], probe["import vllm"][2]
        need("3rdparty/flashinfer" in fi, f"flashinfer is not SparseSpec's fork: {fi}")
        need("3rdparty/vllm" in vl, f"vllm is not SparseSpec's fork: {vl}")
        return f"{len(PROBE_IMPORTS)} modules (torch {v['torch']}, transformers {v['transformers']}, forks of vllm+flashinfer)"

    def c_native() -> str:
        status, info = probe["native libs"]
        need(status == "ok", f"{len(info['failed'])} libraries fail to load (is gcc 12's lib64 on LD_LIBRARY_PATH? "
                             f"lib.sh ssrl_env sets it): {info['failed'][:3]}")
        if not info["topk_kernels"]:
            return f"WARN {info['loaded']} libs load, but no top-k kernel is cached yet (built on first sparse run)"
        return f"{info['loaded']} FlashInfer/RAPIDS libs load ({info['topk_kernels']} top-k kernels)"

    def c_model() -> str:
        status, info = probe["model_config"]
        need(status == "ok", info)
        mpe = info["max_position_embeddings"]
        need(mpe is None or max(c.clip_length for c in cells) <= mpe, f"clip_length > max_position_embeddings {mpe}")
        return f"ModelArgs.from_name ok, max_position_embeddings={mpe}"

    def c_requests() -> str:
        status, info = probe["requests"]
        need(status == "ok", str(info))
        return f"tokenizer + AIME offline: {info}"

    cap: dict = {}

    def c_kvcap() -> str:
        cap.update(plan_cap(a.plan, model))
        for c in cells:
            need(c.max_batch_size <= cap["max_batch_size"], f"{c.tag}: B {c.max_batch_size} > cap's {cap['max_batch_size']}")
            need(c.budget_ratio <= cap["s_max"] + 1e-12, f"{c.tag}: s {c.budget_ratio} > cap's s_max {cap['s_max']}")
            need(c.k <= cap["k"], f"{c.tag}: k {c.k} > cap's k {cap['k']}")
            cc = cell_cap(cap, c)
            need(c.max_batch_size <= cc["max_batch_size"], f"{c.tag}: B {c.max_batch_size} > its cap's {cc['max_batch_size']}")
            need(cc["pool_tokens"] <= cc["cap_tokens"], f"{c.tag}: pool {cc['pool_tokens']} > cap {cc['cap_tokens']}")
        big = cap.get("big_pool")
        extra = (f"; big pool: max_mem_per_rank={big['max_mem_per_rank_gb']} GB, pool {big['pool_tokens']} "
                 f"(mirror {big['mirror_tokens']} tokens, {big['host_pinned_gib']} GiB pinned)") if big else ""
        return f"max_mem_per_rank={cap['max_mem_per_rank_gb']} GB, pool {cap['pool_tokens']} <= cap {cap['cap_tokens']}{extra}"

    def c_hostmem() -> str:
        script = HERE / PLAN_SCRIPTS[a.plan]
        gib = sbatch_mem_gib(script.read_text())
        need(gib is not None, f"no '#SBATCH --mem=' in {script.name}")
        need(gib >= cap["host_mem_need_gib"],
             f"{script.name} asks --mem={gib:g}G but runs need ~{cap['host_mem_need_gib']} GiB "
             f"({cap['host_pinned_gib']} GiB pinned KV mirror + overhead): this hangs the node")
        return f"{script.name} --mem={gib:g}G >= {cap['host_mem_need_gib']} GiB ({cap['host_pinned_gib']} GiB pinned)"

    def c_adapter() -> str:
        ad = [c for c in cells if c.launcher != "run.py" or c.dataset != "aime" or c.model]
        if not ad:
            return "no adapter cells"
        notes = []
        if any(c.launcher == "ssrl" for c in cells):
            need((HERE / "ssrl_run.py").exists(), "scripts/engaging/ssrl_run.py missing")
            p = _sh([sys.executable, "-c", "import sparsespec_rl.sparsespec_hook, sparsespec_rl.controller.base"])
            need(p.returncode == 0, f"sparsespec_rl hook does not import: {p.stderr[-300:]}")
            for c in cells:
                if c.policy:
                    pol = json.loads(c.policy)
                    need(pol.get("type") in {"fixed", "rotate", "adaptive", "anchored"},
                         f"{c.tag}: unknown policy type {pol.get('type')}")
                    if pol.get("type") in ("adaptive", "anchored"):
                        mp = ROOT / pol["model"]
                        need(mp.exists(), f"{c.tag}: calibration {mp} missing: run scripts/fit_window_model.py on profiling logs")
                        from sparsespec_rl.controller.window import WindowModel  # noqa: PLC0415

                        wm = WindowModel.load(mp)
                        need(all(f"s={b:g}" in wm.alpha for b in pol["budgets"]), f"{c.tag}: calibration lacks some budgets")
                    for b in pol.get("budgets", [pol.get("budget")] if pol.get("budget") is not None else []):
                        need(0 < float(b) <= cap["s_max"] + 1e-12, f"{c.tag}: budget {b} outside (0, s_max={cap['s_max']}]")
            for c in cells:
                if c.k_policy:
                    kp = json.loads(c.k_policy)
                    need(kp.get("type") == "shadow", f"{c.tag}: k policy {kp.get('type')!r}: only shadow runs here")
                    need(c.launcher == "ssrl" and c.kv_cache == "pillar", f"{c.tag}: a k policy needs launcher=ssrl, sparse")
                    from sparsespec_rl.controller.draft_length import KConfig, KModel  # noqa: PLC0415

                    fields = {f.name for f in dataclasses.fields(KConfig)}
                    KConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in kp.items() if k in fields})
                    if kp.get("model"):
                        KModel.load(ROOT / kp["model"])
            for c in cells:
                if c.opts:
                    from sparsespec_rl.optim import OptConfig  # noqa: PLC0415

                    o = OptConfig.from_dict(c.opt_dict)  # raises on unknown keys / bad values
                    need(c.launcher == "ssrl", f"{c.tag}: opts need launcher=ssrl")
                    need(c.kv_cache == "pillar" or not (o.verify_kv or o.score_share > 1),
                         f"{c.tag}: verify_kv / score_share need a sparse cell")
                    need(c.max_batch_size <= 256 or o.large_graphs,
                         f"{c.tag}: B {c.max_batch_size} > 256 without large_graphs (iterations would run eager)")
            if any(c.opts for c in cells):
                for name in ("model/model.py", "model/graph_model.py", "request/kv_cache_ptr/pillar.py"):
                    need((ss_dir / "serve" / name).exists(), f"SparseSpec file {name} missing")
                src = (ss_dir / "serve" / "model" / "graph_model.py").read_text()
                need("captured_args = [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640]" in src,
                     "graph_model.py no longer hard-codes the stock CUDA graph sizes (graph_buckets would do nothing)")
                need("pin_memory=True" in (ss_dir / "serve" / "model" / "model.py").read_text(),
                     "KVPool no longer pins its mirror with torch.empty(pin_memory=True) (mirror_gib would not apply)")
                need("self._free_cpu = array.array(\"i\", range(self._MAX_CPU_CAPACITY))" in
                     (ss_dir / "serve" / "model" / "model.py").read_text(), "KVPool's CPU free list changed (mirror_gib)")
                pil = (ss_dir / "serve" / "request" / "kv_cache_ptr" / "pillar.py").read_text()
                need("attn_core_wrapper.rematerialize_scores(" in pil and "topk_wrapper.run(" in pil,
                     "pillar.py's score/top-k path changed (score_share patch would not match)")
                notes.append("opts valid; SparseSpec code paths for graph_buckets/mirror_gib/score_share present")
            ks = sorted({c.k for c in cells if c.kv_cache == "pillar"})
            if ks != [kv_cap.K]:  # the stride check is an assert, off under PYTHONOPTIMIZE: check the bound here
                rs = ss_dir / "serve" / "sampling" / "rejection_sampler.py"
                m = re.search(r"MAX_SPEC_LEN\s*(?::\s*\w+\s*)?=\s*(\d+)", rs.read_text()) if rs.exists() else None
                need(m is not None, f"MAX_SPEC_LEN not found in {rs}")
                base = int(m.group(1))
                # run.py (5c9616c, l.354) raises it to the next multiple of 4 when spec_stride + 1 >= MAX_SPEC_LEN
                resizes = bool(re.search(r"RejectionSampler\.MAX_SPEC_LEN\s*=\s*math\.ceil\(\s*\(\s*spec_stride\s*\+\s*1\s*\)\s*/\s*4\s*\)\s*\*\s*4",
                                         (ss_dir / "serve" / "run.py").read_text()))
                eff = {k: (math.ceil((k + 1) / 4) * 4 if resizes and k + 1 >= base else base) for k in ks}
                bad = [k for k in ks if k + 1 > eff[k]]
                need(not bad, f"k {bad}: k + 1 > RejectionSampler.MAX_SPEC_LEN {base} and run.py does not resize it")
                notes.append(f"k {ks}: MAX_SPEC_LEN {base}" + (" (run.py resizes: " + ", ".join(
                    f"k={k}->{eff[k]}" for k in ks if eff[k] != base) + ")" if any(eff[k] != base for k in ks) else ""))
            notes.append("hook imports")
        if any(c.dataset == "dapo" for c in cells):
            f = Path(env.get("SSRL_DAPO_FILE") or Path(env.get("SSRL_SCRATCH", "/nonexistent")) / "data" / "dapo_math17k_unique.jsonl")
            need(f.exists(), f"{f} missing: run scripts/prep_dapo.py --out {f}")
            n = sum(1 for _ in f.open())
            for c in cells:
                if c.dataset == "dapo":
                    need(-(-c.num_requests // c.group) <= n, f"{c.tag}: needs {-(-c.num_requests // c.group)} prompts, file has {n}")
            sys.path.insert(0, str(HERE))
            import ssrl_run  # noqa: PLC0415 - the exact prompt builder the GPU job uses

            prompts, _ = ssrl_run.dapo_prompts(model, 2 * 8, 8, 0, str(f))  # raises if the tokenizer has no chat template
            need(prompts[0].rstrip().endswith("<|im_start|>assistant"), f"unexpected chat template output: {prompts[0][-80:]!r}")
            notes.append(f"DAPO file {n} prompts, chat template ok ({model} tokenizer for all checkpoints)")
        from transformers import AutoConfig

        ref = AutoConfig.from_pretrained(model).to_dict()
        for path in sorted({c.model_path(model) for c in cells if c.model}):
            need(Path(path, "config.json").exists(), f"checkpoint {path} missing (download it on the login node)")
            need(path.rstrip("/").split("-")[-1].lower() == "1.7b", f"{path}: SparseSpec sizes models by the name suffix; end the dir in -1.7B")
            got = AutoConfig.from_pretrained(path).to_dict()
            diff = {k: (ref.get(k), got.get(k)) for k in ARCH_KEYS if ref.get(k) != got.get(k)}
            need(not diff, f"{path}: architecture differs from {model}: {diff}")
            need(any(Path(path).glob("*.safetensors")), f"{path}: no safetensors weights")
            notes.append(f"{Path(path).parent.name} matches {model}")
        return "; ".join(notes)

    def c_args() -> str:
        parser, asserts, _ = extract_run_py(ss_dir / "serve" / "run.py")
        for c in cells:
            argv = run_py_args(c, model, cell_cap(cap, c)["max_mem_per_rank_gb"], "/tmp/x")
            ns = validate_run_py_args(parser, asserts, argv)
            got = (ns.max_batch_size, ns.num_requests, ns.clip_length, ns.kv_cache, ns.max_mem_per_rank, ns.spec_stride)
            want = (c.max_batch_size, c.num_requests, c.clip_length, c.kv_cache, cell_cap(cap, c)["max_mem_per_rank_gb"], c.k)
            need(got == want, f"{c.tag}: run.py parsed {got}, expected {want}")
            need(math.isclose(ns.budget_ratio, c.budget_ratio), f"{c.tag}: budget_ratio parsed as {ns.budget_ratio}")
        return f"{len(cells)} cells accepted by run.py's parser and asserts"

    def c_paths() -> str:
        res = ROOT / "results"
        need(res.is_dir(), f"{res} missing (scratch not mounted here?)")
        (res / ".write_test").write_text(f"{socket.gethostname()} {time.time()}\n")
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
        return f"results -> {res.resolve()} writable"

    def c_tests() -> str:
        p = _sh([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], timeout=600)
        need(p.returncode == 0, p.stdout[-600:])
        return p.stdout.strip().splitlines()[-1]

    for name, fn in [("env.sh", c_env), ("sparsespec checkout", c_sparsespec), ("pip check", c_pip),
                     ("lockfile", c_lock), ("probe (stub libcuda)", c_probe), ("imports + versions", c_imports),
                     ("native libs", c_native), ("model config", c_model), ("tokenizer + dataset", c_requests), ("kv cap", c_kvcap),
                     ("host memory", c_hostmem), ("adapter cells", c_adapter), ("run.py args", c_args), ("results dir", c_paths),
                     ("unit tests", c_tests)]:
        if name in {"imports + versions", "native libs", "model config", "tokenizer + dataset"} and not probe:
            rows.append((name, "FAIL", "probe did not run"))
            continue
        if name in {"run.py args", "host memory", "adapter cells"} and not cap:
            rows.append((name, "FAIL", "kv cap unavailable"))
            continue
        add(name, fn)
        print(f"  {rows[-1][1]:4}  {name:22} {rows[-1][2]}", flush=True)
    failed = [r for r in rows if r[1] == "FAIL"]
    with contextlib.suppress(OSError):
        p = ROOT / "results" / "checks" / f"check-{a.plan}-{time.strftime('%Y%m%d-%H%M%S')}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"plan": a.plan, "host": socket.gethostname(), "rows": rows, "passed": not failed}, indent=2))
    print(f"dry run ({a.plan}): {'PASS' if not failed else f'FAIL ({len(failed)} checks)'}")
    return 0 if not failed else 1


# ---------------------------------------------------------------------------------------
def cmd_run(a: argparse.Namespace) -> int:
    for s in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(s, _on_signal)
    model = plan_model(a.plan)
    store = Store(Path(a.out), PLANS[a.plan]())
    store.keep_blocks = a.plan in PLAN_KEEP_BLOCKS
    cap = plan_cap(a.plan, model)
    _atomic_write(Path(a.out) / "kv_cap.json", json.dumps(cap, indent=2))
    runner = Runner(store, model, Path(os.environ["SSRL_SPARSESPEC_DIR"]) / "serve", cap)
    runner.halt_on_failure = a.plan in PLAN_HALT_ON_FAILURE
    try:
        rc = runner.run()
    except NodeProblem as e:
        print(f"NODE PROBLEM: {e}")
        rc = EXIT_NODE
    write_status(store, a.plan)
    return rc


def write_status(store: Store, plan: str) -> dict:
    s = store.summary()
    rows = []
    for c in store.cells:
        r = store.result(c.tag)
        if r and r["status"] == "ok":
            m = r.get("meta", {})
            rows.append({"tag": c.tag, "block": c.block, "config": c.config, "kv_cache": c.kv_cache,
                         "budget_ratio": c.budget_ratio, "max_batch_size": c.max_batch_size, "num_requests": c.num_requests,
                         "clip_length": c.clip_length, "rep": c.rep, "duration_s": r["duration_s"], "attempt": r["attempt"],
                         "job": m.get("slurm_job_id"), "node": m.get("slurm_node"), "gpu": m.get("gpu_type"),
                         "sparsespec": m.get("sparsespec_commit"), "python_optimize": r["python_optimize"],
                         "max_mem_per_rank_gb": r["kv_cap"]["max_mem_per_rank_gb"], **r["parsed"]})
    with contextlib.suppress(OSError):
        _atomic_write(store.out / "runs.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
        _atomic_write(store.out / "summary.json", json.dumps({"plan": plan, **s, "runs": rows}, indent=2, default=str))
    return s


def cmd_status(a: argparse.Namespace) -> int:
    s = write_status(Store(Path(a.out), PLANS[a.plan]()), a.plan)
    if a.field:
        print(s[a.field] if not isinstance(s[a.field], (dict, list)) else json.dumps(s[a.field]))
        return 0
    halted = f"  HALTED: {s['halted']['reason']}" if s["halted"] else ""
    print(f"{a.plan} @ {a.out}: {s['done']}/{s['n_cells']} done, {s['failed']} failed, "
          f"{s['running']} running, {s['pending']} pending{halted}")
    return 0


def cmd_mark_smoke_passed(a: argparse.Namespace) -> int:
    store = Store(Path(a.out), plan_smoke())
    s = store.summary()
    if s["done"] != s["n_cells"]:
        print(f"smoke not passed: {s['states']}")
        return 1
    fp = env_fingerprint()
    d = smoke_marker_dir()
    d.mkdir(parents=True, exist_ok=True)
    _atomic_write(d / f"{fp}.json", json.dumps({"fingerprint": fp, "out": a.out, **me(), "t": time.time()}, indent=2))
    print(f"smoke passed; environment fingerprint {fp}")
    return 0


def cmd_smoke_ok(_a: argparse.Namespace) -> int:
    fp = env_fingerprint()
    p = smoke_marker_dir() / f"{fp}.json"
    print(f"smoke for environment {fp}: {'passed (' + json.loads(p.read_text())['out'] + ')' if p.exists() else 'none'}")
    return 0 if p.exists() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "run", "status"):
        p = sub.add_parser(name)
        p.add_argument("--plan", choices=sorted(PLANS), required=True)
        p.add_argument("--out", required=name != "check")
        if name == "status":
            p.add_argument("--field", choices=["done", "failed", "running", "pending", "pending_runnable", "n_cells", "halted"])
    sub.add_parser("mark-smoke-passed").add_argument("--out", required=True)
    sub.add_parser("smoke-ok")
    sub.add_parser("fingerprint")
    pr = sub.add_parser("_probe")
    pr.add_argument("--model", required=True)
    pr.add_argument("--num-requests", type=int, required=True)
    pr.add_argument("--clip", type=int, required=True)
    a = ap.parse_args()
    if a.cmd == "fingerprint":
        print(env_fingerprint())
        return 0
    return {"check": cmd_check, "run": cmd_run, "status": cmd_status, "mark-smoke-passed": cmd_mark_smoke_passed,
            "smoke-ok": cmd_smoke_ok, "_probe": cmd_probe}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
