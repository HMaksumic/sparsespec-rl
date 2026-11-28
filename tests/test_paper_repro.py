"""scripts/analyze_budget_sweep.py and scripts/make_bundles.py (S3R reproduction helpers)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    sp = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    return mod


def _it(i, b, n_normal, committed, wall, drafted=0, accepted=0, kv=None):
    return {"kind": "iteration", "iteration": i, "batch_size": b, "n_normal": n_normal, "committed_tokens": committed,
            "wall_s": wall, "drafted_tokens": drafted, "accepted_tokens": accepted, "kv_tokens": kv or b * 8000}


def test_steady_window_excludes_prefill_warmup_and_drain():
    abs_ = _load("analyze_budget_sweep")
    prefill = [_it(i, 64, 10, 0, 1.0) for i in range(20)]  # slow prefill iterations: must not count
    decode = [_it(20 + i, 64, 0, 40, 0.01, drafted=48, accepted=36) for i in range(300)]
    drain = [_it(320 + i, 30, 0, 5, 1.0) for i in range(20)]  # batch shrinking: must not count
    r = abs_.steady(prefill + decode + drain, 64, dense=False, warmup=64)
    assert r["ok"] and r["iterations"] == 300 - 64
    assert r["tok_s"] == pytest.approx(4000) and r["acceptance"] == pytest.approx(0.75)
    d = abs_.steady([_it(i, 64, 64, 64 if i >= 10 else 3, 0.02) for i in range(200)], 64, dense=True, warmup=64)
    assert d["ok"] and d["tok_s"] == pytest.approx(3200)
    assert not abs_.steady(prefill, 64, dense=False)["ok"]


def test_bundles_take_only_capped_requests_disjointly():
    mb = _load("make_bundles")
    # run.py's cap is on prompt + output: a capped request has len_input + len_output == 8192
    rows = [{"id": i, "len_input": 100, "len_output": 8092 if i % 2 else 500, "tokens": str(i)} for i in range(400)]
    bundles = mb.select(rows, 8192, 64, 3)
    ids = [r["id"] for b in bundles for r in b]
    assert len(bundles) == 3 and all(len(b) == 64 for b in bundles)
    assert len(set(ids)) == 192 and all(i % 2 for i in ids)
    with pytest.raises(SystemExit):
        mb.select(rows, 8192, 64, 4)
