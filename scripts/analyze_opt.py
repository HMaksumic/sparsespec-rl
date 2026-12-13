#!/usr/bin/env python3
"""Throughput-optimization results (plans opt_ablation / opt_system / opt_smoke).

    python scripts/analyze_opt.py results/opt_ablation/<id> [--json out.json]

Every block (repetition) ran all of its arms back to back on one GPU, so each arm is compared with
`base` *in the same block*: Engaging nodes differ by ~9% (k_sweep 20261209-0011), which a pooled
comparison would confuse with an effect. Throughput = committed tokens / wall time over the whole
rollout (what an RL step waits for). Diagnostics per arm: acceptance, graph padding, offload events,
KV pool, GPU memory headroom, iteration-time components.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def latest(cell_dir: Path) -> tuple[Path | None, Path | None]:
    atts = sorted(cell_dir.glob("attempt*/iterations.jsonl"), key=lambda p: int(re.sub(r"\D", "", p.parent.name) or 0))
    for it in reversed(atts):
        lines = it.read_text().rstrip().splitlines()
        if lines and json.loads(lines[-1]).get("kind") == "summary":
            return it, it.parent.with_suffix(".log")
    return None, None


def node_of(cell_dir: Path) -> str:
    f = cell_dir / "attempts.jsonl"
    if not f.exists():
        return "?"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    ok = [r for r in rows if r.get("outcome") == "ok"] or rows
    return ok[-1].get("node") or ok[-1].get("host") or "?"


def load(cell_dir: Path) -> dict | None:
    it_path, log = latest(cell_dir)
    if it_path is None:
        return None
    its, summary = [], {}
    for line in it_path.read_text().splitlines():
        r = json.loads(line)
        if r.get("kind") == "iteration":
            its.append(r)
        elif r.get("kind") == "summary":
            summary = r
    text = log.read_text(errors="replace") if log and log.exists() else ""

    def table(name):
        m = re.search(rf"\|\s*{re.escape(name)}\s*\|\s*([-\d.e+]+)", text)
        return float(m.group(1)) if m else None

    pool = re.search(r"tokens per rank: (\d+)K", text)
    wall = sum(i["wall_s"] for i in its)
    drafted = sum(i["drafted_tokens"] for i in its)
    meta = summary.get("meta", {})
    tag = cell_dir.name
    m = re.match(r"(rep\d+|smoke)_(.+)", tag)
    return {"tag": tag, "block": m.group(1) if m else tag, "arm": m.group(2) if m else tag, "node": node_of(cell_dir),
            "tok_s": sum(i["committed_tokens"] for i in its) / wall if wall else None, "wall_s": wall,
            "acceptance": sum(i["accepted_tokens"] for i in its) / drafted if drafted else None,
            "padded_pct": table("Graph Padded Ratio"), "captured_pct": table("Graph Captured Ratio"),
            "offloads": text.count("Offloaded request"), "pool_k": int(pool.group(1)) if pool else None,
            "gpu_memory": meta.get("gpu_memory"), "opts": (meta.get("opts") or {}).get("config"),
            "max_batch": max((i["batch_size"] for i in its), default=0),
            "hook_share": (summary.get("overhead") or {}).get("hook_share"),
            "sync_wait_share": (summary.get("overhead") or {}).get("sync_wait_share"), "iterations": its}


def phase_rates(cell: dict) -> dict:
    """tok/s by phase: full batch (B >= 192), KV-bound middle (64 <= B < 192), tail (B < 64)."""
    acc = defaultdict(lambda: [0.0, 0.0])
    for i in cell["iterations"]:
        b = i["batch_size"]
        ph = "full" if b >= 192 else "middle" if b >= 64 else "tail"
        acc[ph][0] += i["committed_tokens"]
        acc[ph][1] += i["wall_s"]
    tot = sum(v[1] for v in acc.values()) or 1
    return {ph: {"tok_s": t / s if s else None, "share": s / tot} for ph, (t, s) in acc.items()}


T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def paired_ratio(pairs: list[tuple[float, float]]) -> dict | None:
    """Geometric-mean ratio a/b over blocks, with a 95% t interval on the log ratios."""
    logs = [math.log(x / y) for x, y in pairs if x and y]
    n = len(logs)
    if n == 0:
        return None
    m = statistics.fmean(logs)
    half = T975.get(n - 1, 1.96) * statistics.stdev(logs) / math.sqrt(n) if n > 1 else float("inf")
    return {"n": n, "gain": math.exp(m) - 1, "lo": math.exp(m - half) - 1, "hi": math.exp(m + half) - 1,
            "wins": sum(l > 0 for l in logs)}


def paired_summary(blocks: dict) -> dict:
    """Every arm against base, and each sharing arm against the next-finer one, in blocks that ran on one node."""
    intact = {b: arms for b, arms in blocks.items() if len({c["node"] for c in arms.values()}) == 1}
    names = sorted({n for arms in intact.values() for n in arms})
    comps = [(n, "base") for n in names if n != "base"]
    shares = [n for n in ("gp", "gp_s2", "gp_s4", "gp_s7") if n in names]
    comps += list(zip(shares[1:], shares[:-1]))
    out = {}
    for x, y in comps:
        r = paired_ratio([(arms[x]["tok_s"], arms[y]["tok_s"]) for arms in intact.values() if x in arms and y in arms])
        if r:
            out[f"{x} vs {y}"] = r
    return out


def pairwise_summary(blocks: dict) -> dict:
    """As paired_summary, but a block counts for a comparison whenever its two cells ran on the same node."""
    names = sorted({n for arms in blocks.values() for n in arms})
    comps = [(n, "base") for n in names if n != "base"]
    shares = [n for n in ("gp", "gp_s2", "gp_s4", "gp_s7") if n in names]
    comps += list(zip(shares[1:], shares[:-1]))
    out = {}
    for x, y in comps:
        pairs = [(a[x]["tok_s"], a[y]["tok_s"]) for a in blocks.values()
                 if x in a and y in a and a[x]["node"] == a[y]["node"]]
        r = paired_ratio(pairs)
        if r:
            out[f"{x} vs {y}"] = r
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    root = a.run / "cells" if (a.run / "cells").is_dir() else a.run
    cells = [c for c in (load(d) for d in sorted(root.iterdir()) if d.is_dir()) if c]
    if not cells:
        print(f"no finished cells under {root}")
        return 1
    blocks = defaultdict(dict)
    for c in cells:
        blocks[c["block"]][c["arm"]] = c

    print("== per cell")
    print(f"   {'cell':<20} {'node':<9} {'tok/s':>7} {'wall':>6} {'accept':>6} {'pad%':>5} {'offl':>5} {'pool':>6} "
          f"{'maxB':>4} {'headroom':>8}")
    for c in sorted(cells, key=lambda c: (c["block"], c["arm"])):
        mem = c["gpu_memory"] or {}
        head = min(mem.get("headroom_gib", 1e9), mem.get("free_end_gib", 1e9)) if mem and "error" not in mem else None
        print(f"   {c['tag']:<20} {c['node']:<9} {c['tok_s'] or 0:>7.0f} {c['wall_s']:>6.0f} {c['acceptance'] or 0:>6.3f} "
              f"{c['padded_pct'] if c['padded_pct'] is not None else float('nan'):>5.1f} {c['offloads']:>5} "
              f"{(c['pool_k'] or 0):>5}K {c['max_batch']:>4} {'' if head is None else f'{head:.1f} GiB':>8}")

    gains = defaultdict(list)
    report = {"cells": [{k: v for k, v in c.items() if k != "iterations"} for c in cells], "blocks": {}}
    for b, arms in sorted(blocks.items()):
        base = arms.get("base")
        if not base or not base["tok_s"]:
            continue
        nodes = {c["node"] for c in arms.values()}
        report["blocks"][b] = {"nodes": sorted(nodes)}
        for name, c in arms.items():
            if c["tok_s"]:
                g = c["tok_s"] / base["tok_s"] - 1
                gains[name].append(g)
                report["blocks"][b][name] = g
    if gains:
        print("\n== gain over base, same block (same GPU)")
        for name, gs in sorted(gains.items(), key=lambda kv: -statistics.fmean(kv[1])):
            print(f"   {name:<14} mean {statistics.fmean(gs):+6.1%}   per block " + "  ".join(f"{g:+.1%}" for g in gs))
        mixed = [b for b, r in report["blocks"].items() if len(r["nodes"]) > 1]
        if mixed:
            print(f"   WARNING: blocks {mixed} ran on more than one node: their gains include node speed")
    report["paired"] = paired_summary(blocks)
    if report["paired"]:
        print("\n== paired by block, single-node blocks only: geometric mean ratio, 95% t interval on log ratios")
        for key, r in report["paired"].items():
            print(f"   {key:<18} {r['gain']:+6.1%}  [{r['lo']:+.1%}, {r['hi']:+.1%}]  n={r['n']}  "
                  f"faster in {r['wins']}/{r['n']} blocks")
    report["pairwise"] = pairwise_summary(blocks)
    if report["pairwise"]:
        print("\n== paired by block, any block whose two cells shared a node")
        for key, r in report["pairwise"].items():
            print(f"   {key:<18} {r['gain']:+6.1%}  [{r['lo']:+.1%}, {r['hi']:+.1%}]  n={r['n']}  "
                  f"faster in {r['wins']}/{r['n']} blocks")
    print("\n== tok/s by phase (share of wall): full B>=192 | middle 64-191 | tail <64")
    for c in sorted(cells, key=lambda c: (c["block"], c["arm"])):
        ph = phase_rates(c)
        print(f"   {c['tag']:<20} " + " | ".join(
            f"{p:>6} {ph[p]['tok_s'] or 0:6.0f} ({ph[p]['share']:4.0%})" for p in ("full", "middle", "tail") if p in ph))
    report["gains"] = {k: {"mean": statistics.fmean(v), "per_block": v} for k, v in gains.items()}
    if a.json:
        a.json.write_text(json.dumps(report, indent=2, default=str))
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
