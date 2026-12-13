#!/usr/bin/env python3
"""Kernel-level costs from the kernel probe (plan mech_probe / opt_8b cells kern_*): the cost model's terms,
measured from GPU kernel durations instead of fitted from iteration wall time.

    python scripts/analyze_kernels.py results/mech_probe/<id>/cells/kern_base [.../kern_s4 ...] [--json out.json]

Per cell: every kernel in the traces is assigned to the scheduler iteration whose launch (CPU runtime call with
the same correlation id: also for kernels replayed from a CUDA graph) falls in that iteration's ProfilerStep, and
classified by name: score kernel (SparseSpec's BatchAttentionScore variant, rematerialize_scores), attention
(BatchTopKAttention; flashinfer attention for dense), top-k (BatchTopkKernel), GEMM, other. Iterations are
matched to the per-iteration log (iterations.jsonl) by the offset that best aligns score-kernel time with the
verify-KV tokens read; then least squares per iteration:

  score   t = beta * verify_kv + c     -> beta / scoring layers = score-kernel ns per KV token per layer
  top-k   t = gamma * verify_kv(prev) + c   (the top-k of iteration t ranks iteration t-1's verify scores)
  attn    t = alpha_v * verify_kv + alpha_d * draft_kv + c  (sparse);  t = alpha * kv_tokens + c (dense)

Compare: the iteration-level model c(L) = a + b L has a = 27.5 ns (attention etc., all layers) and b = 0.81 ns per
scoring layer (score kernel + top-k); kernel-level (beta + gamma) / L should be close to b.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Order matters: SparseSpec's exact names first ("BatchTopKAttention" is attention, "BatchTopkKernel" the top-k).
CLASSES = [("score", re.compile(r"BatchAttentionScore")),
           ("attn", re.compile(r"BatchTopKAttention")),
           ("topk", re.compile(r"BatchTopkKernel|topk::|batch_topk")),
           ("attn", re.compile(r"Attention|Prefill|Decode|flash", re.I)),
           ("gemm", re.compile(r"gemm|nvjet|cutlass|xmma|cublas|matmul", re.I))]
STEP = re.compile(r"ProfilerStep#(\d+)")


def classify(name: str) -> str:
    for cls, pat in CLASSES:
        if pat.search(name):
            return cls
    return "other"


def read_trace(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        data = json.load(f)
    return data["traceEvents"] if isinstance(data, dict) else data


def per_step_times(events: list[dict]) -> tuple[dict[int, dict[str, float]], dict[int, Counter], Counter]:
    """-> ({profiler step: {class: total µs}}, {step: Counter(class -> launches)}, Counter(name -> total µs))."""
    steps = sorted((e["ts"], e["ts"] + e.get("dur", 0), int(STEP.search(e["name"]).group(1)))
                   for e in events if e.get("ph") == "X" and STEP.search(e.get("name", "")))
    launch = {}
    for e in events:
        if e.get("ph") == "X" and e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {}):
            launch[e["args"]["correlation"]] = e["ts"]
    starts = np.array([s[0] for s in steps])
    times: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: dict[int, Counter] = defaultdict(Counter)
    names: Counter = Counter()
    for e in events:
        if e.get("ph") != "X" or e.get("cat") != "kernel":
            continue
        ts = launch.get(e.get("args", {}).get("correlation"), e["ts"])
        i = int(np.searchsorted(starts, ts, side="right")) - 1
        if i < 0 or ts > steps[i][1]:
            continue
        cls = classify(e["name"])
        times[steps[i][2]][cls] += e.get("dur", 0.0)
        counts[steps[i][2]][cls] += 1
        names[e["name"][:120]] += e.get("dur", 0.0)
    return times, counts, names


def local_result_dir(cell: Path, recorded: str) -> Path:
    """result.json records the cluster path; pulled copies keep the attempt folder next to it."""
    p = Path(recorded)
    return p if p.exists() else Path(cell) / p.name


def iteration_log(cell: Path) -> tuple[dict[int, dict], dict]:
    res = json.loads((cell / "result.json").read_text())
    rd = local_result_dir(cell, res["result_dir"])
    res["result_dir"] = str(rd)
    rows = {}
    with open(rd / "iterations.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r.get("kind") == "iteration":
                rows[int(r["iteration"])] = r
    return rows, res


def fit(y: np.ndarray, *xs: np.ndarray) -> tuple[np.ndarray, float]:
    """Least squares y = sum(coef_i x_i) + c -> (coefs incl. intercept last, r2)."""
    a = np.column_stack([*xs, np.ones_like(y)])
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    pred = a @ coef
    ss = float(((y - y.mean()) ** 2).sum())
    return coef, (1 - float(((y - pred) ** 2).sum()) / ss) if ss > 0 else float("nan")


def scoring_layers(res: dict, counts: dict[int, Counter]) -> tuple[int | None, int | None]:
    """(from the cell's sharing plan, from the trace: modal score-kernel launches per iteration)."""
    from sparsespec_rl.optim import score_share_plan

    opts = json.loads((res.get("cell") or {}).get("opts") or "{}")
    seen = Counter(c["score"] for c in counts.values() if c.get("score"))
    from_trace = seen.most_common(1)[0][0] if seen else None
    layers = None
    hook = res.get("hook_summary") or {}
    share = ((hook.get("opts") or {}).get("score_share") or {})
    if share.get("layers"):
        layers = len(share["rows"])
    elif opts.get("share_src"):
        layers = len(set(opts["share_src"]))
    elif opts.get("score_share", 1) > 1 and from_trace:
        layers = None  # needs the model's layer count: use the trace
    return layers, from_trace


def analyze_cell(cell: Path, max_offset: int = 4) -> dict:
    rows, res = iteration_log(cell)
    traces = sorted(Path(res["result_dir"], "kernel_traces").glob("trace_*.json*"))
    if not traces:
        raise SystemExit(f"{cell}: no kernel traces")
    win = json.loads(Path(res["result_dir"], "kernel_traces", "windows.json").read_text()) \
        if Path(res["result_dir"], "kernel_traces", "windows.json").exists() else {}
    times: dict[int, dict[str, float]] = {}
    counts: dict[int, Counter] = {}
    names: Counter = Counter()
    for t in traces:
        tt, cc, nn = per_step_times(read_trace(t))
        times.update(tt)
        counts.update(cc)
        names.update(nn)
    dense = (res.get("kv_cache") == "full")
    # profiler step -> our step: windows.json records [our step, profiler step_num] for recorded steps
    d = Counter(o - p for o, p in win.get("recorded", [])).most_common(1)[0][0] if win.get("recorded") else 0
    key = "attn" if dense else "score"
    xname = "kv_tokens" if dense else "verify_kv_tokens"
    best = None
    for e in range(-max_offset, max_offset + 1):
        pairs = [(times[s].get(key, 0.0), rows[s + d + e][xname]) for s in times if (s + d + e) in rows]
        if len(pairs) < 10:
            continue
        y, x = np.array(pairs, dtype=float).T
        if x.std() == 0 or y.std() == 0:
            continue
        r = float(np.corrcoef(x, y)[0, 1])
        if best is None or r > best[0]:
            best = (r, e)
    if best is None:
        raise SystemExit(f"{cell}: could not align trace steps with the iteration log")
    off = d + best[1]
    steps = sorted(s for s in times if (s + off) in rows and (s + off - 1) in rows)
    it = [rows[s + off] for s in steps]
    prev = [rows[s + off - 1] for s in steps]
    us = lambda cls: np.array([times[s].get(cls, 0.0) for s in steps]) * 1e3  # µs -> ns
    out: dict = {"cell": cell.name, "dense": dense, "iterations": len(steps), "align_offset": off,
                 "align_corr": best[0], "traces": len(traces),
                 "top_kernels_ms": {n: round(v / 1e3, 2) for n, v in names.most_common(12)}}
    if dense:
        kv = np.array([r["kv_tokens"] for r in it], dtype=float)
        coef, r2 = fit(us("attn"), kv)
        out["attn_ns_per_kv"] = {"coef": float(coef[0]), "r2": r2}
        return out
    vkv = np.array([r["verify_kv_tokens"] for r in it], dtype=float)
    dkv = np.array([r["draft_kv_tokens"] for r in it], dtype=float)
    vkv_prev = np.array([r["verify_kv_tokens"] for r in prev], dtype=float)
    plan_layers, trace_layers = scoring_layers(res, counts)
    layers = plan_layers or trace_layers
    cs, r2s = fit(us("score"), vkv)
    ct, r2t = fit(us("topk"), vkv_prev)
    ca, r2a = fit(us("attn"), vkv, dkv)
    out.update({
        "scoring_layers": layers, "scoring_layers_plan": plan_layers, "scoring_layers_trace": trace_layers,
        # intercept_us: the per-step time that does not grow with KV tokens (launches, tails, small batches)
        "score_ns_per_verify_kv": {"coef": float(cs[0]), "intercept_us": float(cs[-1]) / 1e3, "r2": r2s},
        "topk_ns_per_verify_kv": {"coef": float(ct[0]), "intercept_us": float(ct[-1]) / 1e3, "r2": r2t},
        "attn_ns_per_verify_kv": {"coef": float(ca[0]), "draft_coef": float(ca[1]), "intercept_us": float(ca[-1]) / 1e3,
                                  "r2": r2a},
    })
    if layers:
        out["score_ns_per_kv_per_layer"] = float(cs[0]) / layers
        out["topk_ns_per_kv_per_layer"] = float(ct[0]) / layers
        out["b_kernel"] = (float(cs[0]) + float(ct[0])) / layers
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", type=Path, nargs="+")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    out = [analyze_cell(c) for c in a.cells]
    print(f"{'cell':14} {'L':>3} {'iters':>5} {'score/L':>8} {'topk/L':>8} {'b_kernel':>8} {'attn(v)':>8} {'r2 score':>8}")
    for r in out:
        if r["dense"]:
            print(f"{r['cell']:14} {'-':>3} {r['iterations']:>5} {'':>8} {'':>8} {'':>8} "
                  f"{r['attn_ns_per_kv']['coef']:8.2f} (dense attention per KV token, r2 {r['attn_ns_per_kv']['r2']:.2f})")
            continue
        f = lambda k: f"{r[k]:8.3f}" if r.get(k) is not None else f"{'?':>8}"
        print(f"{r['cell']:14} {r['scoring_layers'] or '?':>3} {r['iterations']:>5} {f('score_ns_per_kv_per_layer')} "
              f"{f('topk_ns_per_kv_per_layer')} {f('b_kernel')} {r['attn_ns_per_verify_kv']['coef']:8.2f} "
              f"{r['score_ns_per_verify_kv']['r2']:8.2f}")
    print("iteration-level model (opt_ablation/opt_system): a = 27.5 ns, b = 0.81 ns per scoring layer")
    for r in out:
        if r.get("scoring_layers_plan") and r.get("scoring_layers_trace") and r["scoring_layers_plan"] != r["scoring_layers_trace"]:
            print(f"WARNING {r['cell']}: plan has {r['scoring_layers_plan']} scoring layers, trace shows "
                  f"{r['scoring_layers_trace']} score kernels per iteration")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
