#!/usr/bin/env python3
"""Draft-length (k) results from a `k_sweep` run: throughput per k, per-position acceptance,
matched-state headroom, a cost fit across k, and what the shadow k controller would have done.

    python scripts/analyze_k_sweep.py results/k_sweep/<id> [--json out.json] [--write-model]

* Throughput: committed tokens / wall time over each whole rollout (what an RL step waits for),
  per k, as the mean over repetitions and the gain over k = 6 within each repetition.
* Acceptance: conditional acceptance of draft position i given position i-1 was accepted. From the
  hook's (drafted, accepted) histogram when it counts single requests (verify_calls_per_request ~ 1),
  otherwise from iterations in which exactly one request verified.
* Matched states: iterations binned by (batch size, mean context); per bin, tok/s of every k. The
  per-state oracle picks the best k in each bin, weighted by the time k = 6 spends there: an upper
  bound on what switching k inside a rollout can add over the best fixed k.
* Cost fit: wall_s ~ a + b*B + e*verified_tokens + c*draft_kv + d*verify_kv pooled over every k, so e
  (the per-token verify cost that k = 6 runs alone cannot separate from b) is identified.
  --write-model saves it with the measured acceptance as results/calibration/k_model.json
  (sparsespec_rl.controller.draft_length.KModel), which SSRL_K_POLICY {"model": ...} loads.
* Shadow: the k controller's decisions in the k = 6 cells (the deployable case: it has seen only
  positions 1..6), valued with the matched-state rates of the k it chose.

Also reads other plans' logs (e.g. controller_v2's fixed cells, all k = 6) for acceptance and fits.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

WARMUP_ITERS = 64  # skip the ramp after prefill (the stagger settles)
B_EDGES = (1, 32, 64, 128, 192, 257)
L_STEP = 2048
MIN_BIN_S = 5.0  # seconds a bin needs in both runs to be compared
MIN_REACHED = 500  # verifications that reached a position before its acceptance is reported as measured
DEFAULT_K = 6


def _arg(argv: list[str], name: str, default=None):
    for i in range(len(argv) - 2, -1, -1):
        if argv[i] == name:
            return argv[i + 1]
    return default


def latest_log(cell_dir: Path) -> Path | None:
    logs = sorted(cell_dir.glob("attempt*/iterations.jsonl"), key=lambda p: int(re.sub(r"\D", "", p.parent.name) or 0))
    for p in reversed(logs):
        text = p.read_text().rstrip().splitlines()
        if text and json.loads(text[-1]).get("kind") == "summary":
            return p
    return None


def load_cell(path: Path) -> dict:
    its, kdec, summary = [], [], {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        kind = r.get("kind")
        if kind == "iteration":
            its.append(r)
        elif kind == "k_decision":
            kdec.append(r)
        elif kind == "summary":
            summary = r
    meta = summary.get("meta", {})
    k = summary.get("k_engine") or int(_arg(meta.get("argv", []), "--spec_stride", DEFAULT_K))
    budget = float(_arg(meta.get("argv", []), "--budget_ratio", "nan"))
    sparse = _arg(meta.get("argv", []), "--kv_cache", "pillar") != "full"
    return {"path": str(path), "tag": path.parent.parent.name, "k": int(k), "budget": budget, "sparse": sparse,
            "iterations": its, "k_decisions": kdec, "summary": summary}


def rep_of(tag: str) -> str:
    m = re.match(r"(rep\d+)", tag)
    return m.group(1) if m else tag


# -- acceptance --------------------------------------------------------------------------------------------
def accept_pairs(cell: dict) -> tuple[Counter, str]:
    s = cell["summary"]
    per_req = s.get("verify_calls_per_request")
    if s.get("accept_hist") and per_req is not None and abs(per_req - 1.0) < 0.02:
        out = Counter()
        for key, n in s["accept_hist"].items():
            d, a = key.split(":")
            out[(int(d), int(a))] += int(n)
        return out, "hook histogram (per request)"
    out = Counter()
    for it in cell["iterations"]:
        if it["n_verify"] == 1 and it["drafted_tokens"] > 0:
            out[(it["drafted_tokens"], it["accepted_tokens"])] += 1
    return out, "single-verify iterations"


def position_acceptance(pairs: Counter, max_pos: int = 15) -> list[dict]:
    reached, accepted = [0] * max_pos, [0] * max_pos
    for (d, a), n in pairs.items():
        if d <= 0 or d > max_pos:
            continue
        a = max(0, min(a, d))
        for i in range(min(a + 1, d)):
            reached[i] += n
        for i in range(a):
            accepted[i] += n
    out = []
    for i in range(max_pos):
        if reached[i] == 0:
            break
        q = accepted[i] / reached[i]
        out.append({"position": i + 1, "reached": reached[i], "q": q, "se": math.sqrt(q * (1 - q) / reached[i])})
    return out


# -- throughput ------------------------------------------------------------------------------------------
def rollout_rate(cell: dict) -> float | None:
    its = cell["iterations"]
    wall = sum(i["wall_s"] for i in its)
    return sum(i["committed_tokens"] for i in its) / wall if wall > 0 else None


def bin_of(it: dict) -> tuple[int, int] | None:
    b = it["batch_size"]
    if b <= 0 or it["n_normal"] > 0:
        return None
    bi = next(j for j in range(len(B_EDGES) - 1) if b < B_EDGES[j + 1])
    return bi, int(it["kv_tokens"] / b // L_STEP)


def bin_rates(cell: dict) -> dict[tuple[int, int], tuple[float, float]]:
    """bin -> (committed tokens, wall seconds), decode iterations after warm-up."""
    acc: dict = defaultdict(lambda: [0.0, 0.0])
    for it in cell["iterations"][WARMUP_ITERS:]:
        key = bin_of(it)
        if key is None:
            continue
        acc[key][0] += it["committed_tokens"]
        acc[key][1] += it["wall_s"]
    return {k: (v[0], v[1]) for k, v in acc.items()}


def bin_label(key: tuple[int, int]) -> str:
    bi, li = key
    return f"B{B_EDGES[bi]}-{B_EDGES[bi + 1] - 1} L{li * L_STEP // 1024}-{(li + 1) * L_STEP // 1024}K"


def matched(cells_by_k: dict[int, list[dict]], ref_k: int) -> dict:
    """Pooled over reps: per bin tok/s per k; gains over ref_k where both have time; per-state oracle."""
    pooled: dict[int, dict] = {}
    for k, cells in cells_by_k.items():
        acc: dict = defaultdict(lambda: [0.0, 0.0])
        for c in cells:
            for key, (tok, s) in bin_rates(c).items():
                acc[key][0] += tok
                acc[key][1] += s
        pooled[k] = acc
    ref = pooled.get(ref_k, {})
    rows, t_ref, t_best, t_by_k = [], 0.0, 0.0, defaultdict(float)
    for key, (tok_r, s_r) in sorted(ref.items()):
        if s_r < MIN_BIN_S or tok_r <= 0:
            continue
        rate_ref = tok_r / s_r
        rates = {k: p[key][0] / p[key][1] for k, p in pooled.items() if key in p and p[key][1] >= MIN_BIN_S}
        best_k = max(rates, key=rates.get)
        t_ref += s_r
        t_best += tok_r / rates[best_k]
        for k, r in rates.items():
            t_by_k[k] += tok_r / r
        rows.append({"bin": bin_label(key), "ref_seconds": round(s_r, 1), "best_k": best_k,
                     **{f"gain_k{k}": round(r / rate_ref - 1, 4) for k, r in sorted(rates.items())}})
    covered = {k: v for k, v in t_by_k.items() if k != ref_k}
    return {"bins": rows, "ref_k": ref_k, "ref_seconds": t_ref,
            "oracle_gain": t_ref / t_best - 1 if t_best > 0 else None,
            # fixed-k gain restricted to bins every k reached (so oracle and fixed are on the same states)
            "fixed_gain_in_bins": {f"k={k}": t_ref / t - 1 for k, t in sorted(covered.items()) if t > 0},
            "pooled": pooled}


# -- cost fit --------------------------------------------------------------------------------------------
def fit_cost(cells: list[dict]) -> dict | None:
    import numpy as np

    X, y = [], []
    for c in cells:
        if not c["sparse"]:
            continue
        for it in c["iterations"][WARMUP_ITERS:]:
            if it["n_normal"] > 0 or it["wall_s"] <= 0 or it["batch_size"] <= 0:
                continue
            X.append([1.0, it["batch_size"], it["n_verify"] * (c["k"] + 1), it["draft_kv_tokens"], it["verify_kv_tokens"]])
            y.append(it["wall_s"])
    if len(y) < 100:
        return None
    X, y = np.asarray(X), np.asarray(y)
    # drop the slowest 1% (host hiccups, offload stalls), then least squares
    keep = y <= np.quantile(y, 0.99)
    X, y = X[keep], y[keep]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    identified = len({c["k"] for c in cells if c["sparse"]}) > 1
    a, b, e, cc, d = (float(x) for x in coef)
    if not identified:  # every iteration has verified tokens = n_verify * 7: e is collinear with b and n_verify
        Xr = X[:, [0, 1, 3, 4]]
        coef_r, *_ = np.linalg.lstsq(Xr, y, rcond=None)
        a, b, cc, d = (float(x) for x in coef_r)
        e = 0.0
        resid = y - Xr @ coef_r
    r2 = 1 - float(np.sum(resid ** 2)) / float(np.sum((y - y.mean()) ** 2))
    return {"a": a, "b": b, "e": e, "c": cc, "d": d, "r2": r2, "n": int(len(y)), "e_identified": identified}


# -- shadow decisions ------------------------------------------------------------------------------------
def shadow_eval(cell: dict, pooled: dict[int, dict]) -> dict | None:
    dec = cell["k_decisions"]
    if not dec:
        return None
    by_window = {d["window"]: d for d in dec}
    window = cell["summary"].get("window") or (cell["k"] + 2)
    ref_k = cell["k"]
    t_ref = t_shadow = 0.0
    missing = 0
    for it in cell["iterations"][WARMUP_ITERS:]:
        key = bin_of(it)
        d = by_window.get(it["iteration"] // window)
        if key is None or d is None or it["committed_tokens"] <= 0:
            continue
        p_ref, p_k = pooled.get(ref_k, {}).get(key), pooled.get(d["k"], {}).get(key)
        if not p_ref or not p_k or p_ref[1] < MIN_BIN_S or p_k[1] < MIN_BIN_S:
            missing += 1
            continue
        t_ref += it["committed_tokens"] / (p_ref[0] / p_ref[1])
        t_shadow += it["committed_tokens"] / (p_k[0] / p_k[1])
    chosen = Counter(d["k"] for d in dec)
    reasons = Counter(d["reason"] for d in dec)
    return {"cell": cell["tag"], "k_engine": ref_k, "windows": len(dec), "windows_by_k": dict(sorted(chosen.items())),
            "reasons": dict(reasons), "estimated_gain": t_ref / t_shadow - 1 if t_shadow > 0 else None,
            "iterations_without_matched_rate": missing,
            "stats": cell["summary"].get("k_controller_stats")}


def predicted_vs_measured(cells_by_k: dict[int, list[dict]], gains: dict[int, float]) -> dict:
    """Mean over the default-k cells' decisions of the controller's predicted rate ratio k / 6."""
    out = {}
    ref = cells_by_k.get(DEFAULT_K, [])
    for k in sorted(cells_by_k):
        ratios = []
        for c in ref:
            for d in c["k_decisions"]:
                p = d.get("predicted", {})
                if f"k={k}" in p and p.get(f"k={DEFAULT_K}"):
                    ratios.append(p[f"k={k}"] / p[f"k={DEFAULT_K}"])
        if ratios:
            out[f"k={k}"] = {"predicted_gain": statistics.fmean(ratios) - 1, "measured_gain": gains.get(k)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="results/<plan>/<id> (with cells/) or a directory of cells")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--write-model", nargs="?", const=Path("results/calibration/k_model.json"), type=Path)
    a = ap.parse_args()

    root = a.run / "cells" if (a.run / "cells").is_dir() else a.run
    cells = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        log = latest_log(d)
        if log:
            cells.append(load_cell(log))
    # fixed-budget cells only: controller arms (other plans) change s, which would confound k
    sparse = [c for c in cells if c["sparse"] and c["summary"].get("meta", {}).get("policy", {}).get("type", "fixed") == "fixed"]
    if not sparse:
        print(f"no finished sparse cells under {root}")
        return 1
    by_k: dict[int, list[dict]] = defaultdict(list)
    for c in sparse:
        by_k[c["k"]].append(c)
    ref_k = DEFAULT_K if DEFAULT_K in by_k else min(by_k)
    report: dict = {"run": str(a.run), "cells": len(cells)}

    # throughput
    print(f"== rollout throughput (committed tok/s over the whole rollout), {len(sparse)} sparse cells")
    rate = {c["tag"]: rollout_rate(c) for c in sparse}
    ref_by_rep = {rep_of(c["tag"]): rate[c["tag"]] for c in by_k[ref_k]}
    thr, gains = {}, {}
    print(f"   {'k':>3} {'cells':>5} {'tok/s mean':>11} {'spread':>8} {'gain vs k=' + str(ref_k):>13} (per rep)")
    for k in sorted(by_k):
        rs = [rate[c["tag"]] for c in by_k[k] if rate[c["tag"]]]
        g = [rate[c["tag"]] / ref_by_rep[rep_of(c["tag"])] - 1 for c in by_k[k]
             if rate[c["tag"]] and ref_by_rep.get(rep_of(c["tag"]))]
        gains[k] = statistics.fmean(g) if g else None
        thr[f"k={k}"] = {"tok_s": rs, "mean": statistics.fmean(rs) if rs else None,
                         "gain_per_rep": g, "gain": gains[k]}
        spread = (max(rs) - min(rs)) / statistics.fmean(rs) if len(rs) > 1 else 0.0
        gtxt = "  ".join(f"{x:+.1%}" for x in g)
        print(f"   {k:>3} {len(rs):>5} {statistics.fmean(rs) if rs else float('nan'):>11.0f} {spread:>8.1%} "
              f"{(gains[k] or 0):>+13.1%} ({gtxt})")
    report["throughput"] = thr

    # acceptance
    print("\n== conditional acceptance by draft position (pooled over cells, per k)")
    acc_rep, pooled_pairs = {}, Counter()
    for k in sorted(by_k):
        pairs, src = Counter(), set()
        for c in by_k[k]:
            p, s = accept_pairs(c)
            pairs.update(p)
            src.add(s)
        pooled_pairs.update(pairs)
        pa = position_acceptance(pairs)
        acc_rep[f"k={k}"] = {"source": sorted(src), "positions": pa}
        print(f"   k={k:<3} " + " ".join(f"{r['q']:.3f}" for r in pa) + f"   [{', '.join(sorted(src))}]")
    pooled_pa = position_acceptance(pooled_pairs)
    report["acceptance"] = acc_rep
    report["acceptance_pooled"] = pooled_pa
    print("   all   " + " ".join(f"{r['q']:.3f}" for r in pooled_pa))

    # matched states
    m = matched(by_k, ref_k)
    print(f"\n== matched states vs k={ref_k} ({len(m['bins'])} bins with >= {MIN_BIN_S:g} s in k={ref_k})")
    for row in m["bins"]:
        gs = " ".join(f"{key[5:]}:{v:+.1%}" for key, v in row.items() if key.startswith("gain_k"))
        print(f"   {row['bin']:<18} {row['ref_seconds']:>7.1f}s best k={row['best_k']:<3} {gs}")
    fixed_txt = ", ".join(f"{k} {v:+.1%}" for k, v in m["fixed_gain_in_bins"].items())
    print(f"   fixed k on these states: {fixed_txt}")
    if m["oracle_gain"] is not None:
        print(f"   per-state oracle (best k per bin): {m['oracle_gain']:+.1%}")
    report["matched"] = {k: v for k, v in m.items() if k != "pooled"}

    # cost fit
    fit = fit_cost(sparse)
    report["cost_fit"] = fit
    if fit:
        print(f"\n== iteration cost fit (n = {fit['n']}, R^2 = {fit['r2']:.3f})")
        print(f"   a = {fit['a'] * 1e3:.3f} ms   b = {fit['b'] * 1e6:.2f} us/request   "
              f"e = {fit['e'] * 1e6:.2f} us/verified token{'' if fit['e_identified'] else ' (not identified: one k)'}   "
              f"c = {fit['c'] * 1e9:.1f} ns/draft KV token   d = {fit['d'] * 1e9:.1f} ns/verify KV token")

    # shadow controller
    shadows = [s for s in (shadow_eval(c, m["pooled"]) for c in sparse) if s]
    report["shadow"] = shadows
    if shadows:
        print("\n== shadow k controller (decisions logged, not applied)")
        for s in shadows:
            eg = s["estimated_gain"]
            print(f"   {s['cell']:<12} engine k={s['k_engine']:<3} windows by k {s['windows_by_k']}  "
                  f"estimated gain if applied: {'n/a' if eg is None else f'{eg:+.1%}'}")
        pvm = predicted_vs_measured(by_k, gains)
        report["predicted_vs_measured"] = pvm
        if pvm:
            print("   model's predicted gain vs measured (k=6 cells):  " + "  ".join(
                f"{k}: {v['predicted_gain']:+.1%}/{'n/a' if v['measured_gain'] is None else format(v['measured_gain'], '+.1%')}"
                for k, v in pvm.items()))

    if a.write_model:
        from sparsespec_rl.controller.draft_length import KCostModel, KModel

        measured = [r for r in pooled_pa if r["reached"] >= MIN_REACHED]
        if not measured or not fit:
            print("\ncannot write a model: no measured acceptance or no cost fit")
            return 1
        floors = {int(_arg(c["summary"].get("meta", {}).get("argv", []), "--num_min_budget", 192)) for c in sparse}
        model = KModel(cost=KCostModel(a=fit["a"], b=fit["b"], e=fit["e"], c=fit["c"], d=fit["d"]),
                       prior_q=tuple(r["q"] for r in measured), measured_positions=len(measured),
                       num_min_budget=max(floors),
                       source=f"scripts/analyze_k_sweep.py {a.run} (k in {sorted(by_k)}; e identified: {fit['e_identified']})")
        model.save(a.write_model)
        print(f"\nwrote {a.write_model} (measured positions 1..{len(measured)})")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(report, indent=2, default=str))
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
