"""Throughput optimizations for SparseSpec 5c9616c, applied in memory (the checkout is not modified).

Each is independent and switched on by ``SSRL_OPTS`` (scripts/engaging/ssrl_run.py), so they can be
ablated one at a time and combined. None touches the target model's attention over the full
context or the rejection sampler, so speculative sampling stays exact; ``score_share`` changes
only which positions the *draft* reads.

graph_buckets  CUDA graphs are captured at token counts 1, 2, 4, ..., 256, 384, 512, 640 and an
               iteration is padded up to the next one (up to 2x). Measured: 32.4% of the tokens run
               through the model are padding (k_sweep rep1_k6). Finer buckets cut that to ~10%.
               Graphs use private memory pools (~0.46 MB per captured token), so the list is kept short.
mirror_gib     KVPool pins a host mirror of 1.5x the GPU pool for offloading with
               ``torch.empty(pin_memory=True)``, which PyTorch's caching host allocator rounds up to a
               power of two: that rounding, not GPU memory, caps the pool at 785K tokens (128 GiB mirror).
               Stock runs use at most ~10% of the mirror (~0.15x the pool), so capping the mirror at
               ``mirror_gib`` (127: still one 128 GiB pinned block) lets the GPU pool grow ~24%.
               (A pageable mirror registered with cudaHostRegister restored offloaded requests at ~6 MB/s on
               Engaging, opt_smoke 20261210-1627: the stock pinned allocator is kept.)
verify_kv      SparseSpec's per-iteration buffer for verification scores (MAX_TOTAL_VERIFY_KV_LEN,
               256K tokens). A larger pool needs a larger one (the score kernel is JIT-compiled for it).
score_share    Every layer's verification runs a second kernel (rematerialize_scores) that reloads Q and
               K to dump attention scores for the next draft's top-k, then a top-k runs over all 28
               layers. With stride S, layers share the selection of one source layer per group of S
               (the first ``own_first`` layers keep their own, as in TidalDecode): the score kernel
               and the top-k run on ~1/S of the layers. ``share_src`` instead gives every layer's source
               explicitly (e.g. groups chosen from measured selection overlap: scripts/analyze_overlap.py).
guards         The draft/verify index buffers are protected only by asserts, which PYTHONOPTIMIZE removes:
               an overflow would silently corrupt memory. The guard raises instead. Always installed.
"""

from __future__ import annotations

import array
import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Callable

STOCK_GRAPH_BUCKETS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640]
# ratio between neighbours <= 1.5 below 128 tokens and <= 1.25 above (expected padding ~10%)
FINE_GRAPH_BUCKETS = [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640]
LARGE_GRAPH_BUCKETS = [768, 896, 1024]  # B > 256 (k = 6: ~1.6 tokens per request per iteration)
STOCK_VERIFY_KV = 256 * 1024


@dataclass(frozen=True)
class OptConfig:
    graph_buckets: str = ""  # "" (stock) | "fine"
    large_graphs: bool = False  # add 768..1024-token graphs (needed for B > 256)
    mirror_gib: float = 0.0  # 0 = stock 1.5x pool
    verify_kv: int = 0  # 0 = stock 256K
    score_share: int = 1  # layers per shared selection (1 = off)
    own_first: int = 2  # leading layers that always select for themselves
    share_src: tuple[int, ...] = ()  # explicit source layer of every layer (overrides score_share/own_first)

    def __post_init__(self):
        if self.graph_buckets not in ("", "fine"):
            raise ValueError(f"graph_buckets must be '' or 'fine', got {self.graph_buckets!r}")
        if self.score_share < 1 or self.own_first < 0:
            raise ValueError("score_share must be >= 1 and own_first >= 0")
        if self.verify_kv and self.verify_kv < STOCK_VERIFY_KV:
            raise ValueError(f"verify_kv {self.verify_kv} is below SparseSpec's stock {STOCK_VERIFY_KV}")
        if self.share_src:
            object.__setattr__(self, "share_src", tuple(int(x) for x in self.share_src))
            if self.score_share != 1:
                raise ValueError("give either score_share or share_src, not both")
            check_share_src(self.share_src)

    @property
    def shares(self) -> bool:
        return self.score_share > 1 or bool(self.share_src)

    @classmethod
    def from_dict(cls, d: dict | None) -> "OptConfig":
        d = dict(d or {})
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown SSRL_OPTS keys {sorted(unknown)}; known: {sorted(names)}")
        return cls(**d)

    @property
    def active(self) -> bool:
        return self != OptConfig()

    def buckets(self) -> list[int] | None:
        if not self.graph_buckets and not self.large_graphs:
            return None
        base = list(FINE_GRAPH_BUCKETS if self.graph_buckets == "fine" else STOCK_GRAPH_BUCKETS)
        return base + (LARGE_GRAPH_BUCKETS if self.large_graphs else [])


# ---------------------------------------------------------------------------------------------
# score sharing
def check_share_src(src) -> None:
    """Every source must select for itself, so its own scores exist."""
    for layer, s in enumerate(src):
        if not 0 <= s < len(src):
            raise ValueError(f"share_src[{layer}] = {s} is not a layer of a {len(src)}-layer model")
        if src[s] != s:
            raise ValueError(f"share_src[{layer}] = {s}, but layer {s} takes layer {src[s]}'s selection")


def plan_from_src(src) -> tuple[list[int], list[int], list[int]]:
    """-> (source of every layer, source layers in row order, row of every layer's source)."""
    src = [int(x) for x in src]
    check_share_src(src)
    rows = sorted(set(src))
    row_of = {s: i for i, s in enumerate(rows)}
    return src, rows, [row_of[s] for s in src]


def score_share_plan(num_layers: int, stride: int, own_first: int = 2) -> tuple[list[int], list[int], list[int]]:
    """-> (source layer of every layer, source layers in row order, row of every layer's source).

    Layers below ``own_first`` select for themselves; the rest form groups of ``stride`` whose
    middle layer is the source. Rows are the sources in increasing order, so the source of
    row r is a layer >= r: scores can be written in place at the front of the per-layer buffer."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    src = []
    for layer in range(num_layers):
        if stride == 1 or layer < own_first:
            src.append(layer)
            continue
        start = own_first + (layer - own_first) // stride * stride
        end = min(start + stride, num_layers)
        src.append(start + (end - start) // 2)
    return plan_from_src(src)


class SharedTopK:
    """Stands in for BatchTopKWrapper in dispatch_update_selected_indices: runs the top-k on the
    source rows only and returns indices expanded to every layer, in the [num_requests, L, H, K]
    layout update_selected_indices_kernel expects."""

    def __init__(self, inner, num_rows: int, layer_rows: list[int]):
        self.inner, self.num_rows, self.layer_rows = inner, num_rows, layer_rows
        self._index = None

    def __getattr__(self, name):  # anything else the scheduler may read (MAX_* constants)
        return getattr(self.inner, name)

    def run(self, in_val, *args, **kwargs):
        _, out_idx = self.inner.run(in_val[: self.num_rows], *args, **kwargs)
        if self._index is None or self._index.device != out_idx.device:
            import torch

            self._index = torch.tensor(self.layer_rows, dtype=torch.long, device=out_idx.device)
        return None, out_idx.index_select(1, self._index)


def install_score_share(pillar_cls, stride: int, own_first: int = 2, share_src: tuple[int, ...] = ()) -> dict:
    """Patch PillarCachePtr (before the model and its CUDA graphs are built). ``share_src``, if given, is
    every layer's source layer and replaces the stride plan."""
    num_layers_attr = "NUM_LAYERS"
    state: dict[str, Any] = {"stride": stride, "own_first": own_first, "share_src": list(share_src)}
    orig_update = pillar_cls.dispatch_update_selected_indices.__func__

    def plan(cls):
        if state.get("layers") != getattr(cls, num_layers_attr):
            n = getattr(cls, num_layers_attr)
            if share_src and len(share_src) != n:
                raise ValueError(f"share_src has {len(share_src)} layers, the model {n}")
            src, rows, layer_rows = (plan_from_src(share_src) if share_src
                                     else score_share_plan(n, stride, own_first))
            state.update(layers=getattr(cls, num_layers_attr), src=src, rows=rows, layer_rows=layer_rows,
                         row_of_source={s: i for i, s in enumerate(rows)})
        return state

    def dispatch_attn_fwd(cls, wrappers, attn_fwd_metadata: dict, kv_pool, **kwargs):
        if kv_pool.vanilla_backend:
            raise RuntimeError("vanilla backend not supported")
        md, core = attn_fwd_metadata, wrappers[0]
        q, layer = kwargs["q"], kwargs["layer_idx"]
        kv = kv_pool._physical_mem_gpu[layer]
        out, lse = core.run_attention(q, kv, md["kv_indices"], md["flatten_indices"][layer], md["request_type"])
        row = plan(cls)["row_of_source"].get(layer)
        if row is not None:  # static per layer: CUDA graph capture records it once
            core.rematerialize_scores(q, out, lse, kv, md["kv_indices"], md["request_type"], md["verify_kv_indptr"],
                                      md["dump_logits"][row])
        return out

    def dispatch_output_snapshot(cls, wrappers, attn_fwd_metadata, input_metadata) -> dict:
        n, rows = input_metadata["dump_logits_len"], len(plan(cls)["rows"])
        if n > 0:
            if n >= cls.dump_logits_snapshot_tensor_buf.shape[-1]:
                raise RuntimeError(f"verification scores {n} >= buffer {cls.dump_logits_snapshot_tensor_buf.shape[-1]}")
            cls.dump_logits_snapshot_tensor_buf[:rows, :, :n] = attn_fwd_metadata["dump_logits"][:rows, :, :n]
        return {"dump_logits": cls.dump_logits_snapshot_tensor_buf}

    def dispatch_update_selected_indices(cls, wrappers, selected_indices_metadatas, spec_cache_args, input_metadata,
                                         device):
        p = plan(cls)
        shared = [wrappers[0], SharedTopK(wrappers[1], len(p["rows"]), p["layer_rows"]), *wrappers[2:]]
        return orig_update(cls, shared, selected_indices_metadatas, spec_cache_args, input_metadata, device)

    pillar_cls.dispatch_attn_fwd = classmethod(dispatch_attn_fwd)
    pillar_cls.dispatch_output_snapshot = classmethod(dispatch_output_snapshot)
    pillar_cls.dispatch_update_selected_indices = classmethod(dispatch_update_selected_indices)
    pillar_cls._ssrl_score_share = state
    return state


# ---------------------------------------------------------------------------------------------
# buffer guards
class BufferOverflow(RuntimeError):
    pass


def install_buffer_guards(pillar_cls) -> None:
    """Raise before a kernel would write past the draft- or verify-index buffers (asserts are off)."""
    orig = pillar_cls.dispatch_prepare_fwd_metadata.__func__

    def dispatch_prepare_fwd_metadata(cls, **kwargs):
        input_metadata = kwargs["input_metadata"]
        draft = sum(r.len_loading_kv_cache for r in kwargs["active_requests"]
                    if getattr(r.status, "name", "") == "DRAFT")
        if draft >= cls.MAX_TOTAL_DRAFT_KV_LEN:
            raise BufferOverflow(f"draft KV {draft} >= MAX_TOTAL_DRAFT_KV_LEN {cls.MAX_TOTAL_DRAFT_KV_LEN}")
        out = orig(cls, **kwargs)
        n = input_metadata.get("dump_logits_len", 0)
        if n >= cls.MAX_TOTAL_VERIFY_KV_LEN:
            raise BufferOverflow(f"verify KV {n} >= MAX_TOTAL_VERIFY_KV_LEN {cls.MAX_TOTAL_VERIFY_KV_LEN}")
        return out

    pillar_cls.dispatch_prepare_fwd_metadata = classmethod(dispatch_prepare_fwd_metadata)
    pillar_cls._ssrl_guards = True


# ---------------------------------------------------------------------------------------------
# CUDA graph buckets
def install_graph_buckets(wrapper_cls, buckets: list[int]) -> None:
    """Replace the token counts CUDAGraphModelWrapper captures (it hard-codes STOCK_GRAPH_BUCKETS)."""
    orig = wrapper_cls.capture

    def capture(self, captured_args):
        if list(captured_args) == STOCK_GRAPH_BUCKETS:
            captured_args = list(buckets)
        self._ssrl_buckets = list(captured_args)
        return orig(self, captured_args)

    wrapper_cls.capture = capture


# ---------------------------------------------------------------------------------------------
# capped pinned host mirror
def install_mirror_cap(kvpool_cls, torch_mod, max_bytes: int, min_bytes: int = 256 * 2**20) -> dict:
    """During KVPool.__init__, the offload mirror (``torch.empty(..., device="cpu", pin_memory=True)`` of at
    least ``min_bytes``) is allocated with at most ``max_bytes`` (whole rows), still through PyTorch's pinned
    allocator; the pool's CPU capacity and free list are then shrunk to match. Returns stats."""
    stats: dict[str, Any] = {"rows": None, "stock_rows": None, "bytes": 0}
    orig_init = kvpool_cls.__init__

    def _shape(size) -> tuple[int, ...]:
        if len(size) == 1 and isinstance(size[0], (tuple, list, torch_mod.Size)):
            size = tuple(size[0])
        return tuple(int(x) for x in size)

    def __init__(self, *a, **kw):
        real_empty = torch_mod.empty

        def empty(*size, **kwargs):
            if not (kwargs.get("pin_memory") and str(kwargs.get("device")) == "cpu"):
                return real_empty(*size, **kwargs)
            shape = _shape(size)
            dtype = kwargs.get("dtype") or torch_mod.get_default_dtype()
            row = math.prod(shape[1:]) * torch_mod.empty((), dtype=dtype).element_size()
            if row * shape[0] < min_bytes:
                return real_empty(*size, **kwargs)
            rows = min(shape[0], max_bytes // row)
            if rows < 1:
                raise ValueError(f"mirror cap {max_bytes} B is below one row ({row} B)")
            stats.update(rows=rows, stock_rows=shape[0], bytes=rows * row)
            return real_empty((rows, *shape[1:]), **kwargs)

        torch_mod.empty = empty
        try:
            orig_init(self, *a, **kw)
        finally:
            torch_mod.empty = real_empty
        if stats["rows"] is None:
            raise RuntimeError("mirror_gib: KVPool allocated no pinned mirror (SparseSpec changed?)")
        if self._physical_mem_cpu.shape[0] != stats["rows"]:
            raise RuntimeError("mirror_gib: the capped allocation is not KVPool's mirror")
        self._MAX_CPU_CAPACITY = stats["rows"]
        self._free_cpu = array.array("i", range(stats["rows"]))

    kvpool_cls.__init__ = __init__
    return stats


def mirror_bytes(pool_tokens: int, kv_bytes_per_token: int, factor: float = 1.5) -> int:
    return math.ceil(pool_tokens * factor) * kv_bytes_per_token


__all__ = ["BufferOverflow", "FINE_GRAPH_BUCKETS", "LARGE_GRAPH_BUCKETS", "OptConfig", "STOCK_GRAPH_BUCKETS",
           "STOCK_VERIFY_KV", "SharedTopK", "check_share_src", "install_buffer_guards", "install_mirror_cap",
           "install_graph_buckets", "install_score_share", "mirror_bytes", "plan_from_src", "score_share_plan"]
