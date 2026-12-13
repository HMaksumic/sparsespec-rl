"""sparsespec_rl.probe on CPU: the overlap math against brute force, and the patches against fakes."""

from __future__ import annotations

import pytest
import torch

from sparsespec_rl import probe
from sparsespec_rl.probe import OverlapAccumulator, ProbeConfig, selection_overlap


def _random_selection(r=5, layers=4, heads=3, kmax=12, slots=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    ks = torch.randint(3, kmax + 1, (r,), generator=g, dtype=torch.int32)
    out = torch.full((r, layers, heads, kmax + 3), 10**6, dtype=torch.int32)  # garbage past k, as in SparseSpec
    for i in range(r):
        for l in range(layers):
            for h in range(heads):
                out[i, l, h, : ks[i]] = torch.randperm(slots, generator=g)[: ks[i]].to(torch.int32)
    return out, ks


def _brute(out, ks):
    r, layers, heads, _ = out.shape
    res = torch.zeros(r, layers, layers)
    for i in range(r):
        k = int(ks[i])
        for l in range(layers):
            for m in range(layers):
                res[i, l, m] = sum(len(set(out[i, l, h, :k].tolist()) & set(out[i, m, h, :k].tolist())) / k
                                   for h in range(heads)) / heads
    return res


def test_selection_overlap_matches_brute_force():
    out, ks = _random_selection()
    frac, keep = selection_overlap(out, ks, max_requests=10)
    assert keep.all() and frac.shape == (5, 4, 4)
    assert torch.allclose(frac, _brute(out, ks), atol=1e-6)
    assert torch.allclose(frac.diagonal(dim1=1, dim2=2), torch.ones(5, 4))
    assert torch.allclose(frac, frac.transpose(1, 2))


def test_selection_overlap_identical_and_disjoint_layers():
    out = torch.zeros(1, 3, 1, 4, dtype=torch.int32)
    out[0, 0, 0] = torch.tensor([1, 2, 3, 4])
    out[0, 1, 0] = torch.tensor([4, 3, 2, 1])  # same set, other order
    out[0, 2, 0] = torch.tensor([5, 6, 7, 8])
    frac, _ = selection_overlap(out, torch.tensor([4]), 8)
    assert frac[0].tolist() == [[1, 1, 0], [1, 1, 0], [0, 0, 1]]


def test_selection_overlap_skips_requests_without_selection_and_caps_requests():
    out, ks = _random_selection(r=6)
    ks[1] = 0
    frac, keep = selection_overlap(out, ks, max_requests=4)
    assert keep.tolist() == [True, False, True, True] and frac.shape[0] == 3
    frac0, keep0 = selection_overlap(out, torch.zeros(6, dtype=torch.int32), 4)
    assert frac0.shape[0] == 0 and not keep0.any()


def test_accumulator_bins_by_context_length():
    cfg = ProbeConfig(overlap_every=1, overlap_requests=8)
    acc = OverlapAccumulator(cfg, edges=(100, 1000))
    out, ks = _random_selection(r=4)
    lens = torch.tensor([50, 500, 5000, 700])
    acc.observe(out, ks, lens)
    acc.observe(out, ks, lens)
    res = acc.result()
    assert res["samples"] == 2 and res["rows"] == 8 and res["bin_rows"] == [2, 4, 2]
    brute = _brute(out, ks)
    assert torch.allclose(torch.tensor(res["overlap"]), brute.mean(0), atol=1e-4)
    assert torch.allclose(torch.tensor(res["overlap_by_len"][1]), brute[[1, 3]].mean(0), atol=1e-4)
    assert res["mean_k"] == pytest.approx(float(ks.float().mean()))
    assert OverlapAccumulator(cfg).result()["samples"] == 0


def test_probe_wraps_topk_and_samples_every_nth_call():
    out, ks = _random_selection(r=3)
    calls = []

    class TopK:
        MAX_DRAFT_KV_LEN = 99

        def run(self, **kw):
            calls.append(kw)
            return None, out

    class Pillar:
        @classmethod
        def dispatch_update_selected_indices(cls, wrappers, metas, spec_cache_args, input_metadata, device):
            return wrappers[1].run(in_val=None, in_lens=torch.tensor([10, 20, 30]), ks=ks, num_requests=3)

    acc = probe.install_overlap_probe(Pillar, ProbeConfig(overlap_every=2))
    for _ in range(5):
        _, got = Pillar.dispatch_update_selected_indices([None, TopK()], [], {}, {}, "cpu")
        assert got is out  # the engine's own output passes through untouched
    assert acc.calls == 5 and acc.samples == 2 and len(calls) == 5


def test_probe_config():
    assert not ProbeConfig().active and ProbeConfig(overlap_every=8).active
    with pytest.raises(ValueError, match="unknown"):
        ProbeConfig.from_dict({"overlap": 1})
    with pytest.raises(ValueError):
        ProbeConfig(kernel_windows=2, kernel_every=10, kernel_warmup=5, kernel_active=20)
    cfg = ProbeConfig(kernel_windows=3, kernel_first=100, kernel_every=1000, kernel_active=20)
    assert probe.kernel_window_starts(cfg) == [1080, 2080, 3080]


def test_kernel_profiler_leaves_other_profilers_alone(tmp_path):
    class Profiler:
        def __init__(self, tag, enable, **kw):
            self.tag, self.enable, self.kw = tag, enable, kw

        def step(self):
            pass

    probe.install_kernel_profiler(Profiler, ProbeConfig(kernel_windows=1), str(tmp_path))
    p = Profiler("other", False, wait=1)
    assert p.tag == "other" and p.kw == {"wait": 1}
