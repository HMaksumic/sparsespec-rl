"""Numbers and figures for the rollout-optimization report, rebuilt from run directories.

    python scripts/make_report.py --out docs/reports/figures/rollout-opt \\
        --runs results/remote/engaging/results/opt_ablation/20261210-2138 \\
               results/remote/engaging/results/opt_system/20261210-2139 \\
        --dense-runs results/remote/engaging/results/controller_v2/20261201-v2 \\
        --gt results/remote/engaging/data/dapo_gt_seed0_1.json \\
        --exclude opt_system/20261210-2139/rep2_base opt_system/20261210-2139/rep3_full_s4

Writes numbers.json (every figure in the report) and three PNGs: throughput per configuration (one dot per run),
verify cost per KV token against the number of layers that compute selection scores (with the linear model and
the dense cost), and the accuracy difference to stock per configuration. --exclude drops cells by
<plan>/<run id>/<cell> (the two cells that ran during the node5200 slowdown of 2026-12-11 05:51-06:16).
Add the opt_final run to --runs when it exists; its arms (gp, gp_s2, gp_s4, gp_s7, dense) are labelled too.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import analyze_cost  # noqa: E402
import analyze_quality  # noqa: E402

NUM_LAYERS = 28
# Layers that compute verify-time selection scores (source layers): stock 28; score_share_plan(28, S, own_first=2).
SCORE_LAYERS = {1: 28, 2: 15, 4: 9, 7: 6}
LABELS = {  # arm -> (label, score-share stride, is the proposed system)
    "base": ("Stock SparseSpec (S3R setup)", 1, False),
    "graphs": ("+ finer CUDA graphs", 1, False),
    "pool": ("+ bigger KV pool", 1, False),
    "share2": ("+ score sharing /2", 2, False),
    "share4": ("+ score sharing /4", 4, False),
    "b384": ("+ batch 384", 1, False),
    "full_s2": ("All, sharing /2, B=384", 2, False),
    "full_s2_b256": ("All, sharing /2, B=256", 2, False),
    "full_s4": ("All, sharing /4, B=384", 4, True),
    "gp": ("Pool + graphs", 1, False),
    "gp_s2": ("Pool + graphs, sharing /2", 2, False),
    "gp_s4": ("Pool + graphs, sharing /4", 4, True),
    "gp_s7": ("Pool + graphs, sharing /7", 7, False),
}
ORDER = ["base", "graphs", "pool", "share2", "share4", "b384", "gp", "gp_s2", "gp_s4", "gp_s7",
         "full_s2", "full_s2_b256", "full_s4"]

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ACCENT, NEUTRAL = "#257de0", "#8c8c8c"


def arm_of(tag: str) -> str:
    return analyze_cost.arm_of(tag).replace("paper_", "").replace("0.05", "base")


def collect(runs: list[Path], exclude: set[str]) -> list[dict]:
    cells = []
    for run in runs:
        nodes = {}
        if (run / "runs.jsonl").exists():
            for line in (run / "runs.jsonl").read_text().splitlines():
                r = json.loads(line)
                nodes[r.get("cell") or r.get("tag")] = r.get("node")
        for cell in sorted((run / "cells").iterdir()):
            key = f"{run.parent.name}/{run.name}/{cell.name}"
            res_p = cell / "result.json"
            if key in exclude or not res_p.exists():
                continue
            res = json.loads(res_p.read_text())
            if res.get("status") != "ok":
                continue
            h = res.get("hook_summary") or {}
            p = res.get("parsed") or {}
            bb = next(iter((h.get("by_budget") or {}).values()), {})
            cells.append({"key": key, "run": run, "cell": cell, "arm": arm_of(cell.name), "block": res["cell"]["block"],
                          "node": nodes.get(cell.name), "config": res["cell"]["config"],
                          "tok_s": h.get("committed_tok_s") or p.get("output_tok_s"),
                          "wall_s": bb.get("wall_s") or p.get("time_s"), "acceptance": bb.get("acceptance_rate"),
                          "headroom_gib": (h.get("gpu_memory") or {}).get("headroom_gib"),
                          "pad_pct": p.get("graph_padded_ratio"), "clip": res["cell"]["clip_length"],
                          "prompt_seed": res["cell"].get("prompt_seed", 0)})
    return cells


def mean_sd(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_throughput(cells, out: Path, base_mean: float):
    arms = [a for a in ORDER if any(c["arm"] == a for c in cells)]
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(arms) + 1.3))
    for i, arm in enumerate(arms):
        v = [c["tok_s"] for c in cells if c["arm"] == arm]
        label, _, ours = LABELS[arm]
        col = ACCENT if ours else NEUTRAL
        y = len(arms) - 1 - i
        ax.scatter(v, [y] * len(v), s=36, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        m = float(np.mean(v))
        ax.plot([m, m], [y - 0.28, y + 0.28], color=INK if ours else INK2, linewidth=2, zorder=4)
        ax.text(max(v) + 120, y, f"{m:,.0f}  ({100 * (m / base_mean - 1):+.0f}%)", va="center", fontsize=8.5, color=INK)
    ax.axvline(base_mean, color=INK2, linewidth=1, linestyle=(0, (3, 3)), zorder=2)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([LABELS[a][0] for a in reversed(arms)], fontsize=9, color=INK)
    style(ax)
    ax.set_xlabel("Rollout throughput (committed tokens/s)", color=INK2, fontsize=9)
    lo = min(c["tok_s"] for c in cells if c["arm"] in arms)
    hi = max(c["tok_s"] for c in cells if c["arm"] in arms)
    ax.set_xlim(lo - 300, hi + 1500)
    ax.set_title("Rollout throughput per configuration (one dot per run, bar = mean)", loc="left", fontsize=10.5,
                 color=INK)
    fig.text(0.01, 0.01, "Qwen3-1.7B, 512 DAPO-Math rollouts (64 prompts x 8), 16K cap, T=1.0, 1x H200. Dashed line: "
             "stock mean.\nRuns span several Engaging nodes, which differ by up to ~10%; same-node comparisons are in the text.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_cost(cost_points, dense_ns, fit, out: Path, *,
             point_label="measured (one run each)", stock_reference=None):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xs = np.array([p[0] for p in cost_points])
    ys = np.array([p[1] for p in cost_points])
    ax.scatter(xs, ys, s=40, color=ACCENT, edgecolor="white", linewidth=1.5, zorder=3, label=point_label)
    if stock_reference is not None:
        ax.scatter(*stock_reference, facecolors="none", edgecolors=INK, label="Stock SparseSpec", zorder=3)
    x = np.linspace(0, NUM_LAYERS, 50)
    ax.plot(x, fit["a"] + fit["b"] * x, color=INK2, linewidth=1.5, zorder=2,
            label=f"fit: {fit['a']:.1f} + {fit['b']:.2f} x layers  ns")
    ax.axhline(dense_ns, color=INK, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(0.4, dense_ns - 2.6, f"dense decode attention: {dense_ns:.1f} ns", fontsize=8.5, color=INK)
    for n, lab in ((28, "stock\n(every layer)"), (15, "sharing /2"), (9, "sharing /4"), (6, "sharing /7")):
        if n in set(xs.tolist()):
            ax.text(n, float(ys[xs == n].max()) + 1.5, lab, ha="center", fontsize=8, color=INK2)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlim(-0.5, 30)
    ax.set_ylim(15, max(ys) + 8)
    ax.set_xlabel("Layers that compute verify-time selection scores (of 28)", color=INK2, fontsize=9)
    ax.set_ylabel("Verify cost per KV token (ns)", color=INK2, fontsize=9)
    ax.set_title("Verify cost per KV token vs. layers computing selection scores", loc="left", fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_quality(qual, out: Path):
    arms = [a for a in ORDER if a in qual]
    fig, ax = plt.subplots(figsize=(6.4, 0.38 * len(arms) + 1.4))
    for i, arm in enumerate(arms):
        p, lo, hi = (100 * v for v in qual[arm]["acc"])
        y = len(arms) - 1 - i
        col = ACCENT if LABELS[arm][2] else NEUTRAL
        ax.plot([lo, hi], [y, y], color=col, linewidth=2, solid_capstyle="round")
        ax.scatter([p], [y], s=36, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(hi + 0.3, y, f"{p:+.1f} [{lo:+.1f}, {hi:+.1f}]", va="center", fontsize=8, color=INK)
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([LABELS[a][0] for a in reversed(arms)], fontsize=9, color=INK)
    style(ax)
    ax.set_xlim(-5, 7)
    ax.set_xlabel("Answer accuracy minus stock (percentage points, 95% CI)", color=INK2, fontsize=9)
    ax.set_title("Answer accuracy relative to stock, paired by problem", loc="left", fontsize=10.5, color=INK)
    fig.text(0.01, 0.01, "Bootstrap over the 64 problems; 1,024-2,560 rollouts per configuration.", fontsize=7.5,
             color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--dense-runs", nargs="*", type=Path, default=[])
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cells = collect(a.runs, set(a.exclude))
    dense_cells = [c for c in collect(a.dense_runs, set()) if c["config"] == "dense"] + \
        [c for c in cells if c["config"] == "dense"]
    cells = [c for c in cells if c["config"] != "dense"]
    num = {"excluded": a.exclude, "arms": {}, "same_block_gain": {}, "cost": {}, "quality": {}}

    # Throughput, wall time, acceptance per arm.
    by_arm = defaultdict(list)
    for c in cells:
        by_arm[c["arm"]].append(c)
    base_mean = mean_sd([c["tok_s"] for c in by_arm["base"]])[0]
    for arm, cs in by_arm.items():
        t = [c["tok_s"] for c in cs]
        num["arms"][arm] = {"runs": len(cs), "tok_s": mean_sd(t), "min": min(t), "max": max(t),
                            "gain_vs_base_mean": mean_sd(t)[0] / base_mean - 1,
                            "wall_s": mean_sd([c["wall_s"] for c in cs]),
                            "acceptance": mean_sd([c["acceptance"] for c in cs if c["acceptance"] is not None]),
                            "headroom_gib": mean_sd([c["headroom_gib"] for c in cs if c["headroom_gib"] is not None]),
                            "pad_pct": mean_sd([c["pad_pct"] for c in cs if c["pad_pct"] is not None]),
                            "nodes": sorted({c["node"] for c in cs if c["node"]})}
    if dense_cells:
        t = [c["tok_s"] for c in dense_cells]
        num["dense"] = {"runs": len(t), "tok_s": mean_sd(t), "wall_s": mean_sd([c["wall_s"] for c in dense_cells])}

    # Same-block (same GPU, same node) gains over base.
    for run in a.runs:
        blocks = defaultdict(dict)
        for c in cells:
            if c["run"] == run:
                blocks[c["block"]][c["arm"]] = c
        for blk, arms in blocks.items():
            if "base" not in arms:
                continue
            b = arms["base"]
            for arm, c in arms.items():
                if arm != "base":
                    num["same_block_gain"].setdefault(arm, []).append(
                        {"run": run.name, "block": blk, "gain": c["tok_s"] / b["tok_s"] - 1,
                         "same_node": c["node"] == b["node"], "node": c["node"], "base_node": b["node"]})

    # Verify cost per KV token vs number of score layers (B = 256 arms without B=384, plus all stock runs).
    points, per_arm = [], defaultdict(list)
    for c in cells:
        stride = LABELS.get(c["arm"], ("", None, False))[1]
        if stride is None or c["arm"] in ("b384", "full_s2", "full_s4"):
            continue
        its = sorted(c["cell"].glob("attempt*/iterations.jsonl"))
        f = analyze_cost.fit_cell(its[-1]) if its else None
        if f is None or f["dense"] or f["r2"] < 0.6:  # windowed fits: clean cells 0.98+, jittery 0.65-0.85
            continue
        per_arm[c["arm"]].append(f)
        if c["arm"] in ("base", "share2", "share4", "gp", "gp_s2", "gp_s4", "gp_s7"):
            points.append((SCORE_LAYERS[stride], f["ns_per_verify_kv"], c["key"]))
    dense_fits = []
    for c in dense_cells:
        its = sorted(c["cell"].glob("attempt*/iterations.jsonl"))
        f = analyze_cost.fit_cell(its[-1]) if its else None
        if f is not None and f["dense"]:
            dense_fits.append(f["ns_per_kv"])
    xs = np.array([p[0] for p in points], float)
    ys = np.array([p[1] for p in points], float)
    b, a0 = np.polyfit(xs, ys, 1)
    dense_ns = float(np.mean(dense_fits)) if dense_fits else float("nan")
    num["cost"] = {"points": [{"score_layers": p[0], "ns_per_verify_kv": p[1], "cell": p[2]} for p in points],
                   "fit": {"a": float(a0), "b": float(b)}, "dense_ns_per_kv": mean_sd(dense_fits) if dense_fits else None,
                   "arms": {arm: {"ns_per_verify_kv": mean_sd([f["ns_per_verify_kv"] for f in fs]),
                                  "verify_kv_share": mean_sd([f["verify_kv_share"] for f in fs]),
                                  "cells": len(fs)} for arm, fs in per_arm.items()}}

    # Output quality.
    gts = json.loads(a.gt.read_text())
    rows_by_arm = defaultdict(list)
    for c in cells:
        by_content = {g["content"]: g for g in gts if g["seed"] == c["prompt_seed"]}
        sc = analyze_quality.score_cell(c["cell"], by_content, int(c["clip"]))
        if sc:
            rows_by_arm[c["arm"]].extend(sc["rows"])
    for arm, rows in rows_by_arm.items():
        s = analyze_quality.summarize(rows)
        if arm != "base" and "base" in rows_by_arm:
            s["acc"] = analyze_quality.paired_bootstrap(rows, rows_by_arm["base"], lambda r: float(r["correct"]))
            s["len_diff"] = analyze_quality.paired_bootstrap(rows, rows_by_arm["base"], lambda r: float(r["len"]))
            s["acc_abs"] = analyze_quality.summarize(rows)["acc"]
        num["quality"][arm] = s

    fig_throughput(cells, a.out / "throughput.png", base_mean)
    fig_cost([(p[0], p[1]) for p in points], dense_ns, num["cost"]["fit"], a.out / "verify_cost.png")
    fig_quality({k: v for k, v in num["quality"].items() if k != "base"}, a.out / "quality.png")
    (a.out / "numbers.json").write_text(json.dumps(num, indent=2, default=str))
    print(json.dumps({"base_mean": base_mean, "arms": {k: (round(v["tok_s"][0]), f"{100 * v['gain_vs_base_mean']:+.1f}%",
                                                            v["runs"]) for k, v in num["arms"].items()},
                      "cost_fit": num["cost"]["fit"], "dense_ns": num["cost"]["dense_ns_per_kv"],
                      "dense_tok_s": num.get("dense")}, indent=1))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
