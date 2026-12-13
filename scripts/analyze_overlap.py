#!/usr/bin/env python3
"""Layer selection overlap from the overlap probe (plan mech_probe / opt_8b cells overlap_*), and source layers
chosen from it.

    python scripts/analyze_overlap.py results/mech_probe/<id>/cells/overlap_seed0 \\
        --heldout results/mech_probe/<id>/cells/overlap_seed1 \\
        --write-plan results/calibration/share_plan_qwen3-1.7b.json --fig docs/reports/figures/overlap

overlap(l, m) = |A_l ∩ A_m| / k: the share of layer l's own top-k KV tokens that layer m also selects, averaged
over verifying requests and KV heads (sparsespec_rl.probe). For a sharing plan (every layer l drafts from its
source src[l]'s selection) the relevant number is the *kept overlap*: overlap(l, src[l]) averaged over all
layers (1 for a layer that is its own source).

Reported: adjacent-layer overlap, the kept overlap of the stride plans (score_share 2 / 4 / 7, middle source),
and, for the same numbers of scoring layers, the plan of contiguous groups whose sources maximize the kept
overlap on the calibration cell (dynamic programming over group boundaries and sources). With --heldout, every
plan is also scored on a second cell (other prompts): a plan chosen on one set of prompts must hold on another.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparsespec_rl.optim import plan_from_src, score_share_plan  # noqa: E402


def load(path: Path) -> dict:
    """A probe_overlap.json, or a cell directory (its result.json names the result dir)."""
    path = Path(path)
    if path.is_file():
        return json.loads(path.read_text())
    res = path / "result.json"
    if res.exists():
        rd = Path(json.loads(res.read_text())["result_dir"])
        rd = rd if rd.exists() else path / rd.name  # pulled copy
        if (rd / "probe_overlap.json").exists():
            return json.loads((rd / "probe_overlap.json").read_text())
    found = sorted(path.glob("attempt*/probe_overlap.json"))
    if not found:
        raise SystemExit(f"no probe_overlap.json under {path}")
    return json.loads(found[-1].read_text())


def kept_overlap(o: list[list[float]], src: list[int]) -> float:
    return sum(o[l][s] for l, s in enumerate(src)) / len(src)


def best_contiguous(o: list[list[float]], n_sources: int, own_first: int = 2) -> list[int]:
    """Layers < own_first select for themselves; the rest form n_sources - own_first contiguous groups, each
    with one source. Maximizes the sum over layers of overlap(l, src[l])."""
    layers = len(o)
    groups = n_sources - own_first
    if not 1 <= groups <= layers - own_first:
        raise ValueError(f"{n_sources} sources for {layers} layers (own_first {own_first})")

    def group_value(i: int, j: int) -> tuple[float, int]:  # layers i..j-1, best source
        return max((sum(o[l][s] for l in range(i, j)), s) for s in range(i, j))

    @lru_cache(maxsize=None)
    def dp(i: int, g: int) -> tuple[float, tuple]:
        """Best value for layers i..end in g groups -> (value, ((start, end, source), ...))."""
        if g == 0:
            return (0.0, ()) if i == layers else (float("-inf"), ())
        best = (float("-inf"), ())
        for j in range(i + 1, layers - (g - 1) + 1):
            v, s = group_value(i, j)
            rest, plan = dp(j, g - 1)
            if v + rest > best[0]:
                best = (v + rest, ((i, j, s), *plan))
        return best

    _, plan = dp(own_first, groups)
    src = list(range(own_first))
    for i, j, s in plan:
        src += [s] * (j - i)
    plan_from_src(src)  # validates: every source is its own source
    return src


def groups_of(src: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    for l, s in enumerate(src):
        if out and out[-1][2] == s and out[-1][1] == l:
            out[-1][1] = l + 1
        else:
            out.append([l, l + 1, s])
    return out


def analyze(calib: dict, heldout: dict | None, strides=(2, 4, 7), own_first: int = 2) -> dict:
    o = calib["overlap"]
    layers = len(o)
    adj = [o[l][l + 1] for l in range(layers - 1)]
    rep: dict = {"layers": layers, "rows": calib.get("rows"), "mean_k": calib.get("mean_k"),
                 "adjacent": [round(x, 4) for x in adj], "adjacent_mean": sum(adj) / len(adj)}
    if heldout:
        h = heldout["overlap"]
        if len(h) != layers:
            raise SystemExit("held-out cell has another layer count")
        flat = [(o[i][j], h[i][j]) for i in range(layers) for j in range(layers) if i != j]
        mx, my = (sum(v[0] for v in flat) / len(flat), sum(v[1] for v in flat) / len(flat))
        cov = sum((a - mx) * (b - my) for a, b in flat)
        rep["heldout_corr"] = cov / (sum((a - mx) ** 2 for a, _ in flat) * sum((b - my) ** 2 for _, b in flat)) ** 0.5
        rep["heldout_adjacent_mean"] = sum(h[l][l + 1] for l in range(layers - 1)) / (layers - 1)
    bins = calib.get("overlap_by_len") or []
    rep["adjacent_by_len"] = {
        label: (sum(b[l][l + 1] for l in range(layers - 1)) / (layers - 1) if n else None)
        for label, b, n in zip(_bin_labels(calib.get("len_edges", [])), bins, calib.get("bin_rows", []))}
    plans = {}
    for stride in strides:
        src, rows, _ = score_share_plan(layers, stride, own_first)
        n = len(rows)
        best = best_contiguous(o, n, own_first)
        entry = {"stride": stride, "sources": n,
                 "middle": {"src": src, "kept_calib": kept_overlap(o, src)},
                 "best": {"src": best, "groups": groups_of(best), "kept_calib": kept_overlap(o, best)}}
        if heldout:
            entry["middle"]["kept_heldout"] = kept_overlap(heldout["overlap"], src)
            entry["best"]["kept_heldout"] = kept_overlap(heldout["overlap"], best)
        plans[f"L{n}"] = entry
    rep["plans"] = plans
    return rep


def _bin_labels(edges: list[int]) -> list[str]:
    pts = [0, *edges]
    return [f"{a // 1024}-{b // 1024}K" for a, b in zip(pts, pts[1:])] + [f">={pts[-1] // 1024}K"]


def figure(calib: dict, rep: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    o = calib["overlap"]
    layers = len(o)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1, 1.3]})
    im = a1.imshow(o, cmap="Blues", vmin=0, vmax=1, origin="upper")
    a1.set_xlabel("Layer")
    a1.set_ylabel("Layer")
    fig.colorbar(im, ax=a1, fraction=0.046, pad=0.04, label="Selection overlap")
    a2.plot(range(1, layers), rep["adjacent"], color="#257de0", linewidth=1.6, marker="o", markersize=3)
    a2.set_ylim(0, 1)
    a2.set_xlabel("Layer l (overlap of l-1 and l)")
    a2.set_ylabel("Adjacent-layer overlap")
    a2.spines[["top", "right"]].set_visible(False)
    a2.grid(axis="y", color="#e3e3e3")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "overlap.png", dpi=200)
    fig.savefig(out / "overlap.pdf")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("calib", type=Path, help="overlap cell (or probe_overlap.json) the plans are chosen on")
    ap.add_argument("--heldout", type=Path, help="second overlap cell to score the plans on")
    ap.add_argument("--own-first", type=int, default=2)
    ap.add_argument("--write-plan", type=Path, help="share plan JSON for runner.plan_opt_overlap")
    ap.add_argument("--fig", type=Path, help="directory for overlap.png/.pdf")
    ap.add_argument("--json", type=Path, help="write the full report here")
    a = ap.parse_args()
    calib = load(a.calib)
    heldout = load(a.heldout) if a.heldout else None
    rep = analyze(calib, heldout, own_first=a.own_first)
    print(f"{rep['layers']} layers, {rep['rows']} request samples, mean k {rep['mean_k']:.0f}")
    print(f"adjacent-layer overlap: mean {rep['adjacent_mean']:.3f}, min {min(rep['adjacent']):.3f} "
          f"(layer {rep['adjacent'].index(min(rep['adjacent'])) + 1})")
    if heldout:
        print(f"held-out prompts: matrix correlation {rep['heldout_corr']:.3f}, adjacent mean "
              f"{rep['heldout_adjacent_mean']:.3f}")
    print("adjacent overlap by context length:", {k: (round(v, 3) if v is not None else None)
                                                  for k, v in rep["adjacent_by_len"].items()})
    print(f"{'plan':6} {'sources':>7} {'middle (calib/held)':>22} {'best (calib/held)':>22}")
    for name, e in rep["plans"].items():
        m, b = e["middle"], e["best"]
        fmt = lambda d: f"{d['kept_calib']:.3f}" + (f" / {d['kept_heldout']:.3f}" if "kept_heldout" in d else "")
        print(f"{name:6} {e['sources']:>7} {fmt(m):>22} {fmt(b):>22}   best groups {b['groups']}")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(rep, indent=1))
    if a.write_plan:
        plan = {name: {"src": e["best"]["src"], "groups": e["best"]["groups"], "kept_calib": e["best"]["kept_calib"],
                       "kept_heldout": e["best"].get("kept_heldout"), "middle_kept_calib": e["middle"]["kept_calib"],
                       "middle_kept_heldout": e["middle"].get("kept_heldout")}
                for name, e in rep["plans"].items()}
        plan["_source"] = {"calib": str(a.calib), "heldout": str(a.heldout) if a.heldout else None}
        a.write_plan.parent.mkdir(parents=True, exist_ok=True)
        a.write_plan.write_text(json.dumps(plan, indent=1))
        print(f"wrote {a.write_plan} ({', '.join(k for k in plan if not k.startswith('_'))})")
    if a.fig:
        figure(calib, rep, a.fig)
        print(f"figure: {a.fig / 'overlap.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
