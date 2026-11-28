#!/usr/bin/env python3
"""Headroom for adapting s, from rotation runs (and dense runs of the same workload).

    python scripts/analyze_rotation.py results/profile_rollout/<id> [--json out.json]

Per rotation run: windows are grouped into rotation cycles (each budget held for `period`
windows, the first window after a switch dropped). In each cycle every budget is measured at
nearly the same state, so cycle c gives a throughput thr[s, c] and, for a fixed amount of work
W_c (the cycle's mean committed tokens per budget), a time W_c / thr[s, c].

  fixed s        : sum_c W_c / thr[s, c]
  oracle (E)     : best s per state bin (log2 batch size x log2 mean context), chosen on the
                   other half of the cycles (2-fold cross-validation, so measurement noise is
                   not counted as headroom), applied per cycle
  in-sample best : min_s per cycle (upper bound, includes noise)

Dense runs (same prompts, separate run) are binned the same way per 8-iteration window, to
show the states where dense beats the best budget (the case for a dense fallback).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> list[dict]:
    return [r for r in map(json.loads, path.read_text().splitlines()) if r.get("kind") == "iteration"]


def bin_of(b: float, ctx: float) -> tuple[int, int]:
    return (int(math.log2(max(b, 1))), int(math.log2(max(ctx, 1))))


def windows(its: list[dict]) -> list[dict]:
    by = defaultdict(list)
    for it in its:
        by[it["window"]].append(it)
    out = []
    for w in sorted(by):
        x = by[w]
        b0, m0 = x[0]["batch_size"], x[0]["kv_tokens"]
        out.append({"window": w, "budget": x[0]["budget"], "tokens": sum(i["committed_tokens"] for i in x),
                    "time": sum(i["wall_s"] for i in x), "B": b0, "ctx": m0 / b0 if b0 else 0, "n": len(x)})
    return out


def rotation_cycles(ws: list[dict], period: int, budgets: list[float]) -> list[dict]:
    cyc = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    state = defaultdict(list)
    prev = None
    for w in ws:
        first = w["budget"] != prev
        prev = w["budget"]
        if first or w["time"] <= 0 or w["B"] == 0:
            continue
        c = w["window"] // (period * len(budgets))
        cyc[c][w["budget"]][0] += w["tokens"]
        cyc[c][w["budget"]][1] += w["time"]
        state[c].append((w["B"], w["ctx"]))
    out = []
    for c in sorted(cyc):
        if set(cyc[c]) != set(budgets) or any(t <= 0 or tok <= 0 for tok, t in cyc[c].values()):
            continue  # incomplete cycle (end of run)
        thr = {s: tok / t for s, (tok, t) in cyc[c].items()}
        work = sum(tok for tok, _ in cyc[c].values()) / len(budgets)
        bs, cs = zip(*state[c])
        out.append({"cycle": c, "thr": thr, "work": work, "bin": bin_of(sum(bs) / len(bs), sum(cs) / len(cs))})
    return out


def headroom(cycles: list[dict], budgets: list[float]) -> dict:
    fixed = {s: sum(c["work"] / c["thr"][s] for c in cycles) for s in budgets}
    insample = sum(min(c["work"] / c["thr"][s] for s in budgets) for c in cycles)
    cv = 0.0
    for fold in (0, 1):
        train = [c for i, c in enumerate(cycles) if i % 2 != fold]
        test = [c for i, c in enumerate(cycles) if i % 2 == fold]
        per_bin = defaultdict(lambda: defaultdict(float))
        for c in train:
            for s in budgets:
                per_bin[c["bin"]][s] += c["work"] / c["thr"][s]
        best_global = min(budgets, key=lambda s: sum(c["work"] / c["thr"][s] for c in train))
        for c in test:
            choice = min(per_bin[c["bin"]], key=per_bin[c["bin"]].get) if c["bin"] in per_bin else best_global
            cv += c["work"] / c["thr"][choice]
    best_fixed = min(fixed, key=fixed.get)
    by_bin = defaultdict(lambda: defaultdict(float))
    for c in cycles:
        for s in budgets:
            by_bin[c["bin"]][s] += c["work"] / c["thr"][s]
    bins = {f"B~2^{b} ctx~2^{x}": {"best": min(v, key=v.get), "cycles": sum(1 for c in cycles if c["bin"] == (b, x)),
                                    "gain_vs_0.05": (v[0.05] / min(v.values()) - 1) if 0.05 in v else None}
            for (b, x), v in sorted(by_bin.items())}
    t05 = fixed.get(0.05)
    return {"cycles": len(cycles), "best_fixed": best_fixed,
            "speedup_vs_0.05": {f"s={s:g}": t05 / t - 1 for s, t in fixed.items()} if t05 else None,
            "oracle_cv_vs_best_fixed": fixed[best_fixed] / cv - 1, "oracle_cv_vs_0.05": (t05 / cv - 1) if t05 else None,
            "insample_vs_best_fixed": fixed[best_fixed] / insample - 1, "by_state": bins}


def dense_vs_spec(dense_its: list[dict], spec_cycles: list[dict]) -> dict:
    d = defaultdict(lambda: [0.0, 0.0])
    for k in range(0, len(dense_its), 8):
        x = dense_its[k:k + 8]
        b0 = x[0]["batch_size"]
        if not b0:
            continue
        d[bin_of(b0, x[0]["kv_tokens"] / b0)][0] += sum(i["committed_tokens"] for i in x)
        d[bin_of(b0, x[0]["kv_tokens"] / b0)][1] += sum(i["wall_s"] for i in x)
    s = defaultdict(lambda: [0.0, 0.0])
    for c in spec_cycles:
        best = max(c["thr"].values())
        s[c["bin"]][0] += c["work"]
        s[c["bin"]][1] += c["work"] / best
    out = {}
    for k in sorted(set(d) & set(s)):
        if d[k][1] > 0 and s[k][1] > 0:
            out[f"B~2^{k[0]} ctx~2^{k[1]}"] = {"spec_best_vs_dense": (s[k][0] / s[k][1]) / (d[k][0] / d[k][1]) - 1,
                                              "dense_time_s": round(d[k][1], 1)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--period", type=int, default=4)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.03, 0.05, 0.10])
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    report = {}
    for rot in sorted(a.out.glob("cells/*_rotate/attempt*/iterations.jsonl")):
        tag = rot.parent.parent.name.removesuffix("_rotate")
        cyc = rotation_cycles(windows(load(rot)), a.period, a.budgets)
        h = headroom(cyc, a.budgets)
        dense = sorted(a.out.glob(f"cells/{tag}_dense/attempt*/iterations.jsonl"))
        if dense:
            h["dense_vs_spec_by_state"] = dense_vs_spec(load(dense[-1]), cyc)
        report[tag] = h
        print(f"== {tag}: {h['cycles']} cycles; best fixed s={h['best_fixed']:g}; "
              f"oracle(E, cross-validated) vs best fixed {100 * h['oracle_cv_vs_best_fixed']:+.1f}%, "
              f"vs s=0.05 {100 * h['oracle_cv_vs_0.05']:+.1f}%; in-sample upper bound {100 * h['insample_vs_best_fixed']:+.1f}%")
        print("   fixed vs s=0.05:", {k: f"{100 * v:+.1f}%" for k, v in h["speedup_vs_0.05"].items()})
        for b, v in h["by_state"].items():
            g = v["gain_vs_0.05"]
            print(f"   {b:18} best s={v['best']:<5g} ({v['cycles']:3d} cycles){'' if g is None else f'  {100 * g:+.1f}% vs 0.05'}")
        for b, v in h.get("dense_vs_spec_by_state", {}).items():
            print(f"   dense check {b:18} best spec vs dense {100 * v['spec_best_vs_dense']:+.1f}%  (dense {v['dense_time_s']}s there)")
    if a.json:
        a.json.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
