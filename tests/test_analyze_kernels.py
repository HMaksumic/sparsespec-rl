"""scripts/analyze_kernels.py on a synthetic trace with known per-token kernel costs."""

from __future__ import annotations

import gzip
import importlib.util
import json
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("analyze_kernels", ROOT / "scripts" / "analyze_kernels.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _write_cell(tmp: Path, layers=9, score_ns=0.5, topk_ns=0.3, attn_ns=27.0, offset=7):
    rng = random.Random(0)
    rd = tmp / "cell" / "attempt1"
    (rd / "kernel_traces").mkdir(parents=True)
    rows, events, corr = [], [], 0
    vkv = {i: rng.randint(50_000, 400_000) for i in range(0, 200)}
    for i in range(200):
        rows.append({"kind": "iteration", "iteration": i, "verify_kv_tokens": vkv[i], "draft_kv_tokens": rng.randint(0, 9000),
                     "kv_tokens": vkv[i]})
    recorded = []
    t = 0.0
    for s in range(100, 160):  # profiler step s <-> iteration s + offset
        it = s + offset
        recorded.append([s + 3, s])  # our step = profiler step + 3 (alignment search covers the rest)
        events.append({"ph": "X", "cat": "user_annotation", "name": f"ProfilerStep#{s}", "ts": t, "dur": 1000.0})
        corr += 1
        events.append({"ph": "X", "cat": "cuda_runtime", "name": "cudaGraphLaunch", "ts": t + 10, "dur": 5,
                       "args": {"correlation": corr}})
        gpu = t + 400  # kernels run after the step's CPU range has moved on: assignment must use the launch
        for _ in range(layers):
            events.append({"ph": "X", "cat": "kernel", "name": "void flashinfer::BatchAttentionScore<...>(...)",
                           "ts": gpu, "dur": score_ns * vkv[it] / layers / 1e3, "args": {"correlation": corr}})
        events.append({"ph": "X", "cat": "kernel", "name": "BatchTopKAttention_kernel", "ts": gpu,
                       "dur": attn_ns * vkv[it] / 1e3 + 5.0, "args": {"correlation": corr}})
        events.append({"ph": "X", "cat": "kernel", "name": "sspec::topk::BatchTopkKernel<half>", "ts": gpu,
                       "dur": topk_ns * vkv[it - 1] / 1e3, "args": {"correlation": corr}})
        events.append({"ph": "X", "cat": "kernel", "name": "nvjet_tst_128x64", "ts": gpu, "dur": 30.0,
                       "args": {"correlation": corr}})
        t += 1000.0
    with gzip.open(rd / "kernel_traces" / "trace_160.json.gz", "wt") as f:
        json.dump({"traceEvents": events}, f)
    (rd / "kernel_traces" / "windows.json").write_text(json.dumps({"recorded": recorded}))
    (rd / "iterations.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    cell = tmp / "cell"
    (cell / "result.json").write_text(json.dumps({
        "result_dir": str(rd), "kv_cache": "pillar", "cell": {"opts": json.dumps({"score_share": 4})},
        "hook_summary": {"opts": {"score_share": {"layers": 28, "rows": list(range(layers))}}}}))
    return cell


def test_recovers_per_layer_costs(tmp_path):
    ak = _mod()
    r = ak.analyze_cell(_write_cell(tmp_path), max_offset=6)
    assert r["align_offset"] == 7 and r["align_corr"] > 0.99
    assert r["scoring_layers"] == 9 == r["scoring_layers_trace"]
    assert r["score_ns_per_kv_per_layer"] == pytest.approx(0.5 / 9, rel=1e-3)
    assert r["topk_ns_per_kv_per_layer"] == pytest.approx(0.3 / 9, rel=1e-3)
    assert r["attn_ns_per_verify_kv"]["coef"] == pytest.approx(27.0, rel=1e-3)
    assert ak.classify("nvjet_tst_128x64") == "gemm" and ak.classify("void at::native::elementwise") == "other"
    assert ak.classify("BatchTopKAttention_kernel") == "attn" and ak.classify("sspec::topk::BatchTopkKernel<h>") == "topk"
    assert ak.classify("flashinfer::BatchAttentionScore<...>") == "score"
    assert ak.classify("flashinfer::BatchPrefillWithPagedKVCacheKernel") == "attn"
