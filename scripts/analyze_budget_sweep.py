#!/usr/bin/env python3
"""Speedup and acceptance per sparse budget from a `budget_sweep` run (S3R paper Fig. 12).

    python scripts/analyze_budget_sweep.py results/budget_sweep/<id> [--json out.json]

Like the paper, timing covers complete draft-verify rounds at fixed concurrency: per cell, the
steady-state window is every iteration with the whole batch decoding (no prefill, batch = B),
after a warm-up of WARMUP iterations (the draft cycle's stagger settles), until the batch starts
to shrink. Throughput = committed tokens / wall time in that window. Speedup = budget's
throughput / dense throughput on the same bundle; reported per bundle and as the median.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

WARMUP = 64  # iterations (~8 draft cycles)

# Qwen3-1.7B, frozen DAPO step-60 checkpoint, B = 64, S = 8K, k = 6 (paper Fig. 12a, App. F.2.3).
# Exact values are from the text; the others are read off the figure (approximate).
PAPER = {"0.03": {"speedup": 1.469}, "0.05": {"speedup": 1.533, "acceptance": 0.795},
         "0.10": {"speedup": 1.52, "approx": True}, "0.20": {"speedup": 1.41, "approx": True},
         "0.35": {"speedup": 1.24, "approx": True}, "0.50": {"speedup": 1.094, "acceptance": 0.958}}


def load(path: Path) -> list[dict]:
    return [r for r in map(json.loads, path.read_text().splitlines()) if r.get("kind") == "iteration"]


def steady(its: list[dict], batch: int, dense: bool, warmup: int = WARMUP) -> dict:
    """Committed tok/s and acceptance over the full-batch decode window."""
    def full(it: dict) -> bool:
        if it["batch_size"] != batch:
            return False
        return it["committed_tokens"] == batch if dense else it["n_normal"] == 0

    start = next((i for i, it in enumerate(its) if full(it)), None)
    if start is None:
        return {"ok": False, "why": "batch never fully decoding"}
    end = next((i for i in range(start, len(its)) if its[i]["batch_size"] < batch), len(its))
    win = [it for it in its[start + warmup:end] if it["wall_s"] > 0]
    if len(win) < 50:
        return {"ok": False, "why": f"steady window too short ({len(win)} iterations)"}
    tok = sum(it["committed_tokens"] for it in win)
    t = sum(it["wall_s"] for it in win)
    drafted = sum(it["drafted_tokens"] for it in win)
    return {"ok": True, "iterations": len(win), "tok_s": tok / t, "ms_per_iter": 1e3 * t / len(win),
            "acceptance": sum(it["accepted_tokens"] for it in win) / drafted if drafted else None,
            "mean_ctx": statistics.mean(it["kv_tokens"] / it["batch_size"] for it in win),
            # > 131,072 proves the raised draft-KV buffer was in use (SparseSpec's stock buffer would overflow)
            "max_draft_kv": max((it.get("draft_kv_tokens", 0) for it in its), default=0)}


def latest_log(cell: Path) -> Path | None:
    logs = sorted(cell.glob("attempt*/iterations.jsonl"), key=lambda p: int(p.parent.name[len("attempt"):]))
    return logs[-1] if logs else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    cells: dict[tuple[str, int], dict[str, dict]] = {}
    for cell in sorted((a.run / "cells").iterdir()):
        m = re.fullmatch(r"(.+)_b(\d+)_(dense|[\d.]+)", cell.name)
        log = latest_log(cell)
        if not m or log is None:
            continue
        ck, b, cfg = m.group(1), int(m.group(2)), m.group(3)
        cells.setdefault((ck, b), {})[cfg] = steady(load(log), a.batch, cfg == "dense")
    out: dict[str, dict] = {}
    for (ck, b), by in sorted(cells.items()):
        dense = by.get("dense", {})
        for cfg, r in by.items():
            if cfg == "dense" or not r.get("ok") or not dense.get("ok"):
                continue
            o = out.setdefault(ck, {}).setdefault(cfg, {"speedup": [], "acceptance": [], "ms_per_iter": [], "max_draft_kv": []})
            o["max_draft_kv"].append(r["max_draft_kv"])
            o["speedup"].append(r["tok_s"] / dense["tok_s"])
            o["acceptance"].append(r["acceptance"])
            o["ms_per_iter"].append(r["ms_per_iter"])
        bad = {cfg: r["why"] for cfg, r in by.items() if not r.get("ok")}
        if bad:
            print(f"{ck} bundle {b}: skipped {bad}")
    for ck, by in out.items():
        print(f"\n{ck}: speedup over dense (steady-state committed tok/s), median over bundles")
        print(f"{'s':>6} {'speedup':>8} {'per bundle':>24} {'accept':>7} | {'paper':>7} {'accept':>7} | max draft KV")
        for cfg in sorted(by, key=float):
            o, p = by[cfg], PAPER.get(cfg, {})
            sp = statistics.median(o["speedup"])
            acc = statistics.median(x for x in o["acceptance"] if x is not None)
            per = " ".join(f"{x:.3f}" for x in o["speedup"])
            ps = (f"{p['speedup']:.3f}" + ("~" if p.get("approx") else " ")) if p else "      -"
            pa = f"{p['acceptance']:.1%}" if "acceptance" in p else "     -"
            print(f"{cfg:>6} {sp:>7.3f}x {per:>24} {acc:>7.1%} | {ps:>7} {pa:>7} | {max(o['max_draft_kv']):,}")
            o.update(median_speedup=sp, median_acceptance=acc, paper=p)
    if a.json:
        a.json.write_text(json.dumps({"cells": {f"{k[0]}_b{k[1]}": v for k, v in cells.items()}, "summary": out},
                                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
