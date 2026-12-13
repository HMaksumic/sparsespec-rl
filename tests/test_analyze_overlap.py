"""scripts/analyze_overlap.py: the source search against brute force, and the report on a synthetic probe."""

from __future__ import annotations

import importlib.util
import itertools
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("analyze_overlap", ROOT / "scripts" / "analyze_overlap.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _matrix(layers: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    o = [[0.0] * layers for _ in range(layers)]
    for i in range(layers):
        for j in range(i, layers):
            v = 1.0 if i == j else max(0.0, 0.9 - 0.12 * (j - i) + rng.uniform(-0.1, 0.1))
            o[i][j] = o[j][i] = v
    return o


def _brute(o, n_sources, own_first):
    layers, best = len(o), (float("-inf"), None)
    inner = list(range(own_first + 1, layers))
    for cuts in itertools.combinations(inner, n_sources - own_first - 1):
        bounds = [own_first, *cuts, layers]
        src = list(range(own_first))
        for i, j in zip(bounds, bounds[1:]):
            s = max(range(i, j), key=lambda s: sum(o[l][s] for l in range(i, j)))
            src += [s] * (j - i)
        v = sum(o[l][s] for l, s in enumerate(src))
        if v > best[0] + 1e-12:
            best = (v, src)
    return best


def test_best_contiguous_matches_brute_force():
    ao = _mod()
    for seed in range(4):
        o = _matrix(9, seed)
        for n in (3, 4, 6):
            src = ao.best_contiguous(o, n, own_first=2)
            v, _ = _brute(o, n, 2)
            assert abs(sum(o[l][s] for l, s in enumerate(src)) - v) < 1e-9
            assert len(set(src)) == n and src[:2] == [0, 1]


def test_report_names_plans_by_source_count(tmp_path):
    ao = _mod()
    o = _matrix(28, 1)
    probe = {"overlap": o, "rows": 100, "mean_k": 400.0, "len_edges": [2048, 4096, 8192], "bin_rows": [10, 20, 30, 40],
             "overlap_by_len": [o, o, o, o]}
    rep = ao.analyze(probe, {"overlap": _matrix(28, 2)})
    assert set(rep["plans"]) == {"L15", "L9", "L6"}  # strides 2, 4, 7 on 28 layers (runner.plan_opt_overlap: L9, L15)
    for e in rep["plans"].values():
        assert e["best"]["kept_calib"] >= e["middle"]["kept_calib"] - 1e-12
        assert "kept_heldout" in e["best"]
    assert -1 <= rep["heldout_corr"] <= 1
    p = tmp_path / "probe_overlap.json"
    p.write_text(json.dumps(probe))
    assert ao.load(p)["rows"] == 100
