#!/usr/bin/env python3
"""Dense vs speculation, by state: committed tok/s per (batch size, mean context) bin and config.

    python scripts/state_table.py results/eval_adaptive/20261127-1058 results/paper_rollout/20261127-paper \
        [--md docs/reports/state_table.md] [--json out.json]

Every cell with an iteration log is cut into 8-iteration windows (the controller's decision
window; dense logs are cut the same way). Each window is binned by the state at its start
(floor log2 B, floor log2 mean context) and its committed tokens and wall time are summed into
(workload, config, bin). Workload = plan / cell tag without its ``repN_`` prefix and config
token, so repetitions pool but plans (different sampling settings) never do. Rotation cells contribute one column per budget (steady windows only: the
first window after a switch is dropped); adaptive cells contribute "adaptive".

Fixed-budget and dense columns come from separate runs of the same prompts: the same bin is
visited at roughly, not exactly, the same point of the rollout. Rotation columns are matched.
"share" is the fraction of the dense run's time spent in the bin, i.e. how much the bin
matters for a full rollout.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sparsespec_rl.analysis.iterlog import bin_label, cell_log, load_iterations, state_bin, windows  # noqa: E402

WINDOW = 8
MIN_TIME_S = 1.0  # a (workload, config, bin) cell needs this much wall time to be reported
CONTROLLERS = ("adaptive", "anchored")  # v1 (window.py) and v2 (anchored.py): one column each


def cell_config(cell: Path) -> str:
    """dense | s=<x> | rotate | adaptive, from the cell's result.json (policy wins over config)."""
    res = json.loads((cell / "result.json").read_text()) if (cell / "result.json").exists() else {}
    res = res.get("cell", res)
    policy = res.get("policy") or ""
    policy = json.loads(policy) if isinstance(policy, str) and policy.startswith("{") else (policy or {})
    kind = policy.get("type", "fixed") if isinstance(policy, dict) else "fixed"
    if kind in CONTROLLERS or kind == "rotate":
        return kind
    cfg = str(res.get("config") or cell.name.rsplit("_", 1)[-1])
    return "dense" if cfg == "dense" else f"s={float(cfg):g}"


def workload(tag: str, config: str) -> str:
    tag = re.sub(r"^rep\d+_", "", tag)
    token = config if config in ("dense", "rotate", *CONTROLLERS) else None
    tokens = [token] if token else [config[2:], f"{float(config[2:]):.2f}"]
    for t in tokens:
        tag = re.sub(rf"(^|_){re.escape(t)}(_|$)", lambda m: "_" if m.group(1) and m.group(2) else "", tag)
    return tag.strip("_")


def collect(dirs: list[Path]) -> dict:
    """{workload: {config: {bin: [tokens, time]}}}"""
    acc: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0.0, 0.0])))
    for d in dirs:
        for cell in sorted(p for p in (d / "cells").iterdir() if p.is_dir()):
            log = cell_log(cell)
            if log is None:
                continue
            cfg = cell_config(cell)
            wl = f"{d.parent.name}/{workload(cell.name, cfg)}"  # never pool across plans (settings differ)
            its = load_iterations(log)
            ws = windows(its, size=WINDOW if cfg == "dense" else None)
            prev = None
            for w in ws:
                first, prev = w["budget"] != prev, w["budget"]
                if w["time"] <= 0 or w["B"] == 0:
                    continue
                if cfg == "rotate":
                    if first:
                        continue
                    col = f"s={float(w['budget']):g}"
                else:
                    col = cfg
                a = acc[wl][col][state_bin(w["B"], w["ctx"])]
                a[0] += w["tokens"]
                a[1] += w["time"]
    return acc


def table(acc: dict) -> dict:
    out = {}
    for wl, cols in sorted(acc.items()):
        bins = sorted({b for c in cols.values() for b in c})
        dense_total = sum(t for _, t in cols.get("dense", {}).values())
        rows = {}
        for b in bins:
            thr = {c: v[b][0] / v[b][1] for c, v in cols.items() if b in v and v[b][1] >= MIN_TIME_S}
            if not thr:
                continue
            spec = {c: x for c, x in thr.items() if c.startswith("s=")}
            row = {"tok_s": {c: round(x, 1) for c, x in sorted(thr.items())},
                   "time_s": {c: round(cols[c][b][1], 1) for c in thr}}
            if spec:
                best = max(spec, key=spec.get)
                row["best_spec"] = best
                if "dense" in thr:
                    row["best_spec_vs_dense"] = spec[best] / thr["dense"] - 1
                if "s=0.05" in spec:
                    row["best_spec_vs_0.05"] = spec[best] / spec["s=0.05"] - 1
                for ctl in CONTROLLERS:
                    if ctl in thr:
                        row[f"{ctl}_vs_best_spec"] = thr[ctl] / spec[best] - 1
            if dense_total and "dense" in thr:
                row["share"] = cols["dense"][b][1] / dense_total
            rows[bin_label(b)] = row
        totals = {c: sum(t for t, _ in v.values()) / sum(t for _, t in v.values()) for c, v in cols.items()
                  if sum(t for _, t in v.values()) > 0}
        out[wl] = {"configs": sorted(cols), "overall_tok_s": {c: round(x, 1) for c, x in sorted(totals.items())},
                   "by_state": rows}
    return out


def pct(x: float | None) -> str:
    return "" if x is None else f"{100 * x:+.1f}%"


def markdown(tab: dict) -> str:
    lines = []
    for wl, t in tab.items():
        spec = sorted((c for c in t["configs"] if c.startswith("s=")), key=lambda c: float(c[2:]))
        controllers = [c for c in CONTROLLERS if c in t["configs"]]
        cols = [c for c in ("dense", *spec) if c in t["configs"]] + controllers
        lines += [f"### {wl}", "", "Overall committed tok/s (windows with B > 0): " +
                  ", ".join(f"{c} {t['overall_tok_s'][c]:,.0f}" for c in cols if c in t["overall_tok_s"]), ""]
        head = ["State", *cols, "Best spec", "Best spec vs dense", "Best vs s=0.05",
                *(f"{c.capitalize()} vs best" for c in controllers), "Dense time share"]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for b, r in t["by_state"].items():
            cells = [b, *(f"{r['tok_s'][c]:,.0f}" if c in r["tok_s"] else "" for c in cols), r.get("best_spec", ""),
                     pct(r.get("best_spec_vs_dense")), pct(r.get("best_spec_vs_0.05")),
                     *(pct(r.get(f"{c}_vs_best_spec")) for c in controllers)]
            cells.append("" if "share" not in r else f"{100 * r['share']:.1f}%")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--md", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    tab = table(collect(a.dirs))
    md = markdown(tab)
    print(md)
    if a.md:
        a.md.write_text(md + "\n")
    if a.json:
        a.json.write_text(json.dumps(tab, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
