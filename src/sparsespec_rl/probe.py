"""Mechanism probes for SparseSpec 5c9616c: they measure, and slow a run slightly, so throughput isn't read from
probe cells. Switched on by ``SSRL_PROBE`` (scripts/engaging/ssrl_run.py), JSON of ``ProbeConfig`` fields.

overlap  How much do the layers' draft selections agree? In stock SparseSpec every layer picks its own top-k
         KV tokens from the verification scores (BatchTopKWrapper.run, output [requests, layers, kv_heads, k]).
         Every ``overlap_every``-th call, for up to ``overlap_requests`` verifying requests, the probe computes
         overlap(l, m) = |A_l ∩ A_m| / k for every layer pair (l, m) and KV head, averages over heads, and
         accumulates the matrix per context-length bin. Selected entries are physical KV slots, which are the same
         for every layer of a request, so selections of different layers compare directly. The scores themselves
         are raw attention logits (averaged over the packed query tokens) and can be negative, so the overlap is
         a plain set overlap, not score-weighted. Output: <result_dir>/probe_overlap.json.

kernels  How much does each kernel cost? SparseSpec's scheduler owns a torch-profiler wrapper (serve/profiler.py)
         that records one 40-iteration window at step ~4,500. The probe reschedules it: ``kernel_windows``
         windows of ``kernel_active`` iterations, the first after ``kernel_first`` iterations and then every
         ``kernel_every``, with no stack/shape recording and no memory snapshot, one Chrome trace per window:
         <result_dir>/kernel_traces/trace_<step>.json.gz. scripts/analyze_kernels.py reads them with the
         per-iteration log.
"""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LEN_EDGES = (2048, 4096, 8192)  # context-length bins: <2K, 2-4K, 4-8K, >=8K


@dataclass(frozen=True)
class ProbeConfig:
    overlap_every: int = 0  # 0 = off; else every n-th top-k call is sampled
    overlap_requests: int = 32  # verifying requests per sample (the first ones of the batch)
    kernel_windows: int = 0  # 0 = off
    kernel_first: int = 3000  # iterations before the first window
    kernel_every: int = 12000  # iterations between window starts
    kernel_warmup: int = 5
    kernel_active: int = 20

    def __post_init__(self):
        if min(self.overlap_every, self.overlap_requests, self.kernel_windows, self.kernel_first) < 0:
            raise ValueError("probe settings must be >= 0")
        if self.kernel_windows and self.kernel_every < self.kernel_warmup + self.kernel_active + 1:
            raise ValueError("kernel_every must leave room for warmup + active iterations")

    @classmethod
    def from_dict(cls, d: dict | None) -> "ProbeConfig":
        d = dict(d or {})
        unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown SSRL_PROBE keys {sorted(unknown)}")
        return cls(**d)

    @property
    def active(self) -> bool:
        return bool(self.overlap_every or self.kernel_windows)


# ---------------------------------------------------------------------------------------------
# selection overlap
def selection_overlap(out_idx, ks, max_requests: int):
    """out_idx [R, L, H, Kmax] (the first ks[r] entries of each row valid), ks [R] -> overlap [R', L, L]
    (mean over heads of |A_l ∩ A_m| / k) for the first R' = min(R, max_requests) requests with k > 0."""
    import torch

    r = min(out_idx.shape[0], max_requests)
    k = ks[:r].to(device=out_idx.device, dtype=torch.long)
    keep = k > 0
    if not bool(keep.any()):
        return out_idx.new_zeros((0, out_idx.shape[1], out_idx.shape[1]), dtype=torch.float32), keep
    kmax = int(k.max())
    idx = out_idx[:r, :, :, :kmax].to(torch.long).contiguous()
    n, layers, heads, _ = idx.shape
    valid = torch.arange(kmax, device=idx.device).view(1, 1, 1, kmax) < k.view(n, 1, 1, 1)
    idx = torch.where(valid, idx, torch.full_like(idx, -1))  # KV slots are >= 0: padding never matches
    srt = idx.sort(dim=-1).values
    hits = torch.empty((n, layers, layers, heads), device=idx.device, dtype=torch.float32)
    for m in range(layers):
        b = srt[:, m : m + 1].expand(n, layers, heads, kmax).contiguous()
        pos = torch.searchsorted(b, idx).clamp_(max=kmax - 1)
        hit = (b.gather(-1, pos) == idx) & valid
        hits[:, :, m] = hit.sum(-1).to(torch.float32)
    frac = hits / k.clamp(min=1).view(n, 1, 1, 1).to(torch.float32)
    return frac.mean(-1)[keep], keep


class OverlapAccumulator:
    def __init__(self, cfg: ProbeConfig, edges=LEN_EDGES):
        self.cfg, self.edges = cfg, list(edges)
        self.calls = self.samples = 0
        self.sum = self.sq = self.count = None
        self.k_sum = 0.0

    def observe(self, out_idx, ks, lens) -> None:
        import torch

        frac, keep = selection_overlap(out_idx, ks, self.cfg.overlap_requests)
        if frac.shape[0] == 0:
            return
        r = keep.shape[0]
        lens = lens[:r].to(device=frac.device)[keep]
        bins = torch.bucketize(lens.to(torch.long), torch.tensor(self.edges, device=frac.device), right=True)
        layers, nb = frac.shape[1], len(self.edges) + 1
        if self.sum is None:
            self.sum = torch.zeros((nb, layers, layers), dtype=torch.float64, device=frac.device)
            self.sq = torch.zeros_like(self.sum)
            self.count = torch.zeros(nb, dtype=torch.float64, device=frac.device)
        f64 = frac.to(torch.float64)
        self.sum.index_add_(0, bins, f64)
        self.sq.index_add_(0, bins, f64 * f64)
        self.count.index_add_(0, bins, torch.ones_like(bins, dtype=torch.float64))
        self.k_sum += float(ks[:r].to(device=frac.device, dtype=torch.float64)[keep].sum())
        self.samples += 1

    def result(self) -> dict:
        if self.sum is None:
            return {"samples": 0, "calls": self.calls}
        count = self.count.cpu().tolist()
        total = sum(count)
        tot_sum, tot_sq = self.sum.sum(0), self.sq.sum(0)
        mean = (tot_sum / max(total, 1)).cpu()
        var = (tot_sq / max(total, 1)).cpu() - mean * mean
        return {
            "layers": int(mean.shape[0]), "calls": self.calls, "samples": self.samples, "rows": int(total),
            "mean_k": self.k_sum / max(total, 1),
            "overlap": [[round(float(x), 5) for x in row] for row in mean],
            "overlap_sd": [[round(float(max(v, 0.0)) ** 0.5, 5) for v in row] for row in var],
            "len_edges": self.edges, "bin_rows": count,
            "overlap_by_len": [[[round(float(x), 5) for x in row] for row in (self.sum[b] / max(c, 1)).cpu()]
                               for b, c in enumerate(count)],
        }


class ProbeTopK:
    """Wraps BatchTopKWrapper: runs it, then samples its output into the accumulator."""

    def __init__(self, inner, acc: OverlapAccumulator):
        self.inner, self.acc = inner, acc

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def run(self, *args, **kwargs):
        out_val, out_idx = self.inner.run(*args, **kwargs)
        self.acc.calls += 1
        if self.acc.calls % self.acc.cfg.overlap_every == 0:
            ks = kwargs["ks"] if "ks" in kwargs else args[5]
            lens = kwargs["in_lens"] if "in_lens" in kwargs else args[4]
            self.acc.observe(out_idx, ks, lens)
        return out_val, out_idx


def install_overlap_probe(pillar_cls, cfg: ProbeConfig) -> OverlapAccumulator:
    """Patch PillarCachePtr.dispatch_update_selected_indices (after any score-sharing patch, which it wraps:
    under sharing the non-source layers' selections are copies, and their overlap is 1 by construction)."""
    acc = OverlapAccumulator(cfg)
    orig = pillar_cls.dispatch_update_selected_indices.__func__

    def dispatch_update_selected_indices(cls, wrappers, *a, **kw):
        return orig(cls, [wrappers[0], ProbeTopK(wrappers[1], acc), *wrappers[2:]], *a, **kw)

    pillar_cls.dispatch_update_selected_indices = classmethod(dispatch_update_selected_indices)
    return acc


# ---------------------------------------------------------------------------------------------
# kernel traces
def kernel_window_starts(cfg: ProbeConfig) -> list[int]:
    """Approximate profiler steps at which each window starts recording (torch.profiler.schedule: skip_first,
    then per window wait = every - warmup - active, warmup, active). The steps actually recorded are logged."""
    return [cfg.kernel_first + (i + 1) * cfg.kernel_every - cfg.kernel_active for i in range(cfg.kernel_windows)]


def install_kernel_profiler(profiler_cls, cfg: ProbeConfig, result_dir: str, torch_mod=None) -> dict:
    """Reschedule SparseSpec's serve.profiler.Profiler (tag "schedule"): see the module docstring."""
    state: dict[str, Any] = {"traces": [], "starts": kernel_window_starts(cfg), "recorded": [],
                             "dir": str(Path(result_dir) / "kernel_traces")}
    orig_init = profiler_cls.__init__

    def __init__(self, tag, enable, *a, **kw):
        if tag != "schedule":
            return orig_init(self, tag, enable, *a, **kw)
        import torch

        from torch.profiler.profiler import ProfilerAction

        self.tag, self.enable, self._step = tag, True, 0
        self.result_dir = state["dir"]
        os.makedirs(self.result_dir, exist_ok=True)
        wait = cfg.kernel_every - cfg.kernel_warmup - cfg.kernel_active
        self._ssrl_end = cfg.kernel_first + cfg.kernel_every * cfg.kernel_windows
        self._ssrl_record = (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE)

        def on_ready(prof):
            path = f"{self.result_dir}/trace_{self._step}.json.gz"
            prof.export_chrome_trace(path)
            state["traces"].append({"step": self._step, "path": path})

        self.prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(skip_first=cfg.kernel_first, wait=wait, warmup=cfg.kernel_warmup,
                                             active=cfg.kernel_active, repeat=cfg.kernel_windows),
            on_trace_ready=on_ready, record_shapes=False, with_stack=False, with_modules=False, profile_memory=False)
        self.prof.start()

    def step(self):
        self._step += 1
        if getattr(self, "prof", None) is None:
            return
        rec = self.prof.schedule(self._step) in self._ssrl_record
        if rec:
            state["recorded"].append([self._step, self.prof.step_num])  # our step, the trace's ProfilerStep#
            torch_sync()
        self.prof.step()
        if rec:
            torch_sync()
        if self._step >= self._ssrl_end:
            self.prof.__exit__(None, None, None)
            self.prof = None

    def torch_sync():
        import torch

        torch.cuda.synchronize()

    profiler_cls.__init__ = __init__
    profiler_cls.step = step
    return state


# ---------------------------------------------------------------------------------------------
def write_json(path: str | Path, obj: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))


__all__ = ["LEN_EDGES", "OverlapAccumulator", "ProbeConfig", "ProbeTopK", "install_kernel_profiler",
           "install_overlap_probe", "kernel_window_starts", "selection_overlap", "write_json"]
