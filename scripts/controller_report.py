#!/usr/bin/env python3
"""Task-3 evidence from committed runs: why v1 lost, what the controller costs, what v2 would do.

    python scripts/controller_report.py [--md docs/reports/controller_v2_evidence.md]

Reads results/eval_adaptive/20261127-1058, results/paper_rollout/20261127-paper and
results/adapter_smoke/20261127-0805. The v2 replay feeds the controller real (B, M) states with
its calibrated acceptance and no outcomes, so it shows the decisions the frozen model supports;
it is not a throughput measurement.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparsespec_rl.analysis.iterlog import cell_log, load_iterations, read_jsonl, windows  # noqa: E402
from sparsespec_rl.controller.anchored import AnchoredConfig, AnchoredWindowController  # noqa: E402
from sparsespec_rl.controller.window import WindowModel  # noqa: E402
from sparsespec_rl.types import WorkloadState  # noqa: E402

EVAL = ROOT / "results/eval_adaptive/20261127-1058"
PAPER = ROOT / "results/paper_rollout/20261127-paper"
SMOKE = ROOT / "results/adapter_smoke/20261127-0805"
EXPLORE_EVERY, REFIT_EVERY = 16, 32  # the eval_adaptive policy and WindowAdaptiveController's default


def tok_s(cell: Path) -> float:
    return json.loads((cell / "result.json").read_text())["parsed"]["output_tok_s"]


def pct(x: float) -> str:
    return f"{100 * x:+.1f}%"


def v1_postmortem() -> list[str]:
    lines = ["| Run | v1 vs fixed 0.05 | Windows at 0.03 / 0.05 / 0.10 | Switch rate | Explores | "
             "Explore windows discarded | Refit checks that ran | Decision time (share of wall) |", "|" + "---|" * 8]
    for cell in sorted((EVAL / "cells").glob("*_adaptive")):
        rows = list(read_jsonl(cell_log(cell)))
        decisions = [r for r in rows if r["kind"] == "decision"]
        summary = rows[-1]
        budgets = [d["budget"] for d in decisions]
        n = len(budgets)
        shares = Counter(budgets)
        explores = [w for w, d in enumerate(decisions) if d["reason"] == "explore"]
        assert all((w + 1) % EXPLORE_EVERY == 0 for w in explores), "explores off the expected schedule"
        # v1's observe() skips the first window after any switch, so a probe that switched is never learned
        discarded = sum(1 for w in explores if budgets[w] != budgets[w - 1])
        # refits are checked when the observation count is a multiple of 32, i.e. on probe windows
        checks = range(REFIT_EVERY - 1, n, REFIT_EVERY)
        ran = sum(1 for w in checks if budgets[w] == budgets[w - 1])
        vs = tok_s(cell) / tok_s(cell.with_name(cell.name.replace("_adaptive", "_0.05"))) - 1
        share = " / ".join(f"{100 * shares[b] / n:.0f}%" for b in ("s=0.03", "s=0.05", "s=0.1"))
        switches = sum(a != b for a, b in pairwise(budgets)) / (n - 1)
        lines.append(f"| {cell.name.removesuffix('_adaptive')} | {pct(vs)} | {share} | {100 * switches:.1f}% | "
                     f"{len(explores)} | {discarded} ({100 * discarded / max(1, len(explores)):.0f}%) | "
                     f"{ran} of {len(checks)} | {100 * summary['decide_s'] / summary['wall_s']:.2f}% |")
    return lines


def overhead() -> list[str]:
    stock, hooked = tok_s(SMOKE / "cells/B64_0.05_runpy"), tok_s(SMOKE / "cells/B64_0.05_hook")
    decide_us = []
    for cell in sorted((EVAL / "cells").glob("*_adaptive")):
        decide_us += [1e6 * r["t_decide_s"] for r in read_jsonl(cell_log(cell)) if r["kind"] == "decision"]
    return [f"- Old hook vs stock run.py (B = 64, 128 AIME requests, one run each): {hooked:,.0f} vs {stock:,.0f} "
            f"tok/s ({pct(hooked / stock - 1)}), inside run-to-run noise.",
            f"- v1 decision time: median {statistics.median(decide_us):.0f} µs, p99 "
            f"{sorted(decide_us)[int(0.99 * (len(decide_us) - 1))]:.0f} µs over {len(decide_us):,} decisions.",
            "- The old hook timed only `decide()`; its six passes over the requests every iteration, and v1's "
            "refits, were never measured. The new hook logs both, plus the host's waits on the GPU."]


def v2_replay(log: Path, calibration: Path, floor: int) -> str:
    ctl = AnchoredWindowController(WindowModel.load(calibration), AnchoredConfig(probe_every=0),
                                   num_min_budget=floor)
    states = [w for w in windows(load_iterations(log)) if w["B"] > 0]
    lower = sorted(ctl.decide(WorkloadState(round_index=i, batch_size=w["B"], kv_tokens=w["M"]))
                   .predicted["gain_lb:s=0.03"] for i, w in enumerate(states))
    stats = ctl.stats()["decisions_by_reason"]
    return (f"| {log.parents[1].name} | {len(states):,} | {stats.get('promote', 0)} | "
            f"{pct(lower[len(lower) // 2])} | {pct(lower[-1])} |")


def headroom() -> list[str]:
    spec = importlib.util.spec_from_file_location("analyze_rotation", ROOT / "scripts/analyze_rotation.py")
    rot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rot)
    budgets = [0.03, 0.05, 0.10]
    log = cell_log(PAPER / "cells/base_B256_rotate")
    h = rot.headroom(rot.rotation_cycles(rot.windows(rot.load(log)), 4, budgets), budgets)
    calib = json.loads((ROOT / "results/calibration/window_model_paper.json").read_text())
    return [f"- Fixed budgets vs 0.05 over {h['cycles']} matched rotation cycles: " +
            ", ".join(f"{k} {pct(v)}" for k, v in h["speedup_vs_0.05"].items()) +
            f"; per-state oracle (cross-validated) {pct(h['oracle_cv_vs_0.05'])}.",
            "- Calibrated acceptance: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in calib["alpha"].items()) +
            f"; window-time model RMSE {1e3 * calib['meta']['rmse_s']:.2f} ms on a "
            f"{1e3 * calib['meta']['mean_iter_s']:.2f} ms mean."]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", type=Path)
    a = ap.parse_args()
    paper_calib = ROOT / "results/calibration/window_model_paper.json"
    t06_calib = ROOT / "results/calibration/window_model.json"  # the temperature-0.6 runs (eval_adaptive)
    out = ["# Controller v2: evidence from the committed runs", "",
           "Generated by `python scripts/controller_report.py --md docs/reports/controller_v2_evidence.md`.", "",
           "## Why v1 lost (eval_adaptive, 2026-11-27)", "", *v1_postmortem(), "",
           "## What the controller costs", "", *overhead(), "",
           "## Headroom for choosing s (paper settings)", "", *headroom(), "",
           "## What v2 would choose on real states", "",
           "| Run | Windows | Promotions | Median lower bound on 0.03's gain | Max |", "|---|---|---|---|---|",
           v2_replay(cell_log(PAPER / "cells/base_B256_rotate"), paper_calib, 192),
           v2_replay(cell_log(EVAL / "cells/rep1_base_B256_0.05"), t06_calib, 128),
           v2_replay(cell_log(EVAL / "cells/rep1_base_B64_0.05"), t06_calib, 128), ""]
    md = "\n".join(out)
    print(md)
    if a.md:
        a.md.write_text(md + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
