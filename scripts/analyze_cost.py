"""Where iteration time goes: per-token cost of verify and draft attention, per arm.

    python scripts/analyze_cost.py results/opt_final/<id> [more runs ...] [--json out.json]

Fits each cell's iterations (iterations.jsonl) with least squares:

    speculative:  wall_s = c0 + c_req * batch_size + c_vreq * n_verify + c_vkv * verify_kv_tokens + c_dkv * draft_kv_tokens
    dense:        wall_s = c0 + c_req * batch_size + c_kv * kv_tokens

verify_kv_tokens is the KV the verifying requests attend over (full context, k + 1 queries each); draft_kv_tokens
is the sparse KV the drafting requests load. c_vkv is the cost the stock engine pays per verified KV token: full
attention plus the score kernel that re-reads Q/K to dump scores for the next draft selection, in every layer, and
the top-k. Score sharing runs that kernel and top-k only in source layers, so it should lower c_vkv and leave
c_dkv alone. Iterations with offload/restore events (the slowest 1%) are dropped. Also reported: the share of
wall time the fit attributes to verify-KV and draft-KV work, and R^2.

Single iterations jitter (host scheduling, async copies), so the fit runs on sums over consecutive windows of
--window iterations (default 32): the model is linear, so window sums obey it with c0 multiplied by the count.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SPEC = ("batch_size", "n_verify", "verify_kv_tokens", "draft_kv_tokens")
DENSE = ("batch_size", "kv_tokens")


def fit_cell(path: Path, window: int = 32) -> dict | None:
    its = [r for r in map(json.loads, path.read_text().splitlines()) if r.get("kind") == "iteration"]
    its = [r for r in its if r["wall_s"] > 0 and r["batch_size"] > 0]
    if len(its) < 1000:
        return None
    dense = sum(r["n_verify"] + r["n_draft"] for r in its) == 0
    names = DENSE if dense else SPEC
    wall = np.array([r["wall_s"] for r in its])
    keep = wall <= np.quantile(wall, 0.99)
    X1 = np.array([[1.0] + [float(r[n]) for n in names] for r in its])[keep]
    y1 = wall[keep]
    m = len(y1) // window * window
    X = X1[:m].reshape(-1, window, X1.shape[1]).sum(1)
    y = y1[:m].reshape(-1, window).sum(1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    c = dict(zip(("c0", *names), coef))
    out = {"dense": dense, "n": int(keep.sum()), "r2": float(r2), "mean_ms": float(1e3 * y1.mean()),
           "coef": {k: float(v) for k, v in c.items()}}
    total = y.sum()
    if dense:
        out["ns_per_kv"] = 1e9 * c["kv_tokens"]
        out["kv_share"] = float(c["kv_tokens"] * X[:, 2].sum() / total)
    else:
        out["ns_per_verify_kv"] = 1e9 * c["verify_kv_tokens"]
        out["ns_per_draft_kv"] = 1e9 * c["draft_kv_tokens"]
        out["verify_kv_share"] = float(c["verify_kv_tokens"] * X[:, 3].sum() / total)
        out["draft_kv_share"] = float(c["draft_kv_tokens"] * X[:, 4].sum() / total)
    return out


def arm_of(tag: str) -> str:
    return tag.split("_", 1)[1] if tag.startswith("rep") else tag


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--window", type=int, default=32)
    a = ap.parse_args()
    cells, by_arm = {}, defaultdict(list)
    print("   cell                              R^2   mean ms   ns/verify-KV  ns/draft-KV   verify%  draft%")
    for run in a.runs:
        for cell in sorted((run / "cells").iterdir()):
            res = cell / "result.json"
            if not res.exists() or json.loads(res.read_text()).get("status") != "ok":
                continue
            its = sorted(cell.glob("attempt*/iterations.jsonl"))
            f = fit_cell(its[-1], a.window) if its else None
            if f is None:
                continue
            cells[f"{run.name}/{cell.name}"] = f
            by_arm[arm_of(cell.name)].append(f)
            if f["dense"]:
                print(f"   {run.name}/{cell.name:24s} {f['r2']:.3f}  {f['mean_ms']:7.2f}   dense: {f['ns_per_kv']:6.1f} ns/KV"
                      f"   kv {100*f['kv_share']:4.1f}%")
            else:
                print(f"   {run.name}/{cell.name:24s} {f['r2']:.3f}  {f['mean_ms']:7.2f}   {f['ns_per_verify_kv']:10.1f}"
                      f"   {f['ns_per_draft_kv']:10.1f}   {100*f['verify_kv_share']:6.1f}  {100*f['draft_kv_share']:6.1f}")
    print("\n== per arm (mean over cells, +- sd)")
    arms = {}
    for arm, fs in sorted(by_arm.items()):
        def ms(key):
            v = np.array([f[key] for f in fs])
            return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
        if fs[0]["dense"]:
            arms[arm] = {"ns_per_kv": ms("ns_per_kv"), "kv_share": ms("kv_share"), "cells": len(fs)}
            m, s = arms[arm]["ns_per_kv"]
            print(f"   {arm:14s} dense KV {m:6.1f} +- {s:4.1f} ns/token   ({len(fs)} cells)")
        else:
            arms[arm] = {k: ms(k) for k in ("ns_per_verify_kv", "ns_per_draft_kv", "verify_kv_share", "draft_kv_share")}
            arms[arm]["cells"] = len(fs)
            v, d = arms[arm]["ns_per_verify_kv"], arms[arm]["ns_per_draft_kv"]
            print(f"   {arm:14s} verify KV {v[0]:6.1f} +- {v[1]:4.1f} ns/token   draft KV {d[0]:6.1f} +- {d[1]:4.1f}   "
                  f"verify share {100*arms[arm]['verify_kv_share'][0]:4.1f}%   ({len(fs)} cells)")
    if a.json:
        a.json.write_text(json.dumps({"cells": cells, "arms": arms}, indent=2))
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
