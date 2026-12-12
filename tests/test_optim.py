"""sparsespec_rl.optim patches against fakes of the SparseSpec classes they touch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
torch = pytest.importorskip('torch')

from sparsespec_rl import optim
from sparsespec_rl.optim import OptConfig, score_share_plan


# ---- config ----------------------------------------------------------------------------------
def test_opt_config_validates_and_lists_buckets():
    assert not OptConfig().active and OptConfig().buckets() is None
    with pytest.raises(ValueError, match="unknown"):
        OptConfig.from_dict({"graph_bucket": "fine"})
    with pytest.raises(ValueError):
        OptConfig(verify_kv=1000)
    fine = OptConfig.from_dict({"graph_buckets": "fine"}).buckets()
    assert fine == optim.FINE_GRAPH_BUCKETS and fine[-1] == 640
    assert all(b / a <= 1.5 for a, b in zip(fine[5:], fine[6:]))  # padding bounded above 32 tokens
    large = OptConfig(large_graphs=True).buckets()
    assert large[: len(optim.STOCK_GRAPH_BUCKETS)] == optim.STOCK_GRAPH_BUCKETS and large[-1] == 1024


# ---- score sharing -----------------------------------------------------------------------------
@pytest.mark.parametrize("stride,rows", [(1, 28), (2, 15), (4, 9), (7, 6)])
def test_score_share_plan(stride, rows):
    src, sources, layer_rows = score_share_plan(28, stride, own_first=2)
    assert len(sources) == rows and src[0] == 0 and src[1] == 1
    for layer, s in enumerate(src):
        assert sources[layer_rows[layer]] == s
        if layer >= 2:
            assert abs(s - layer) < stride  # same group
    assert all(r <= s for r, s in enumerate(sources))  # rows can be written in place, front of the buffer


class FakeCore:
    def __init__(self):
        self.scored = []

    def run_attention(self, q, kv, kv_indices, flatten, request_type):
        return q * 2, torch.zeros(1)

    def rematerialize_scores(self, q, out, lse, kv, kv_indices, request_type, verify_kv_indptr, dump_row):
        self.scored.append(dump_row)
        dump_row.fill_(float(len(self.scored)))


class FakeTopK:
    MAX_TOTAL_VERIFY_KV_LEN = 8

    def __init__(self):
        self.calls = []

    def run(self, in_val, in_idx=None, **kw):
        self.calls.append(in_val.shape)
        r, h = in_val.shape[:2]
        # index = row id, so expansion can be checked
        out = torch.arange(r, dtype=torch.int32).view(1, r, 1, 1).expand(kw["num_requests"], r, h, 4).contiguous()
        return None, out


def _pillar(layers=8, heads=2, maxv=8):
    captured = {}

    class Pillar:
        NUM_LAYERS, NUM_KV_HEADS = layers, heads
        MAX_TOTAL_VERIFY_KV_LEN, MAX_TOTAL_DRAFT_KV_LEN = maxv, 64
        dump_logits_snapshot_tensor_buf = torch.zeros(layers, heads, maxv)

        @classmethod
        def dispatch_attn_fwd(cls, wrappers, attn_fwd_metadata, kv_pool, **kw):
            raise AssertionError("replaced")

        @classmethod
        def dispatch_output_snapshot(cls, wrappers, attn_fwd_metadata, input_metadata):
            raise AssertionError("replaced")

        @classmethod
        def dispatch_update_selected_indices(cls, wrappers, selected_indices_metadatas, spec_cache_args,
                                             input_metadata, device):
            _, out_idx = wrappers[1].run(in_val=input_metadata["dump_logits"], num_requests=3)
            captured["out_idx"] = out_idx
            return "orig"

        @classmethod
        def dispatch_prepare_fwd_metadata(cls, **kwargs):
            kwargs["input_metadata"]["dump_logits_len"] = kwargs["input_metadata"].pop("_n", 0)

    return Pillar, captured


def test_score_share_scores_source_layers_only_and_expands_the_selection():
    Pillar, captured = _pillar(layers=8)
    state = optim.install_score_share(Pillar, stride=2, own_first=2)
    core, topk = FakeCore(), FakeTopK()
    md = {"kv_indices": None, "flatten_indices": torch.zeros(8, 1), "request_type": None, "verify_kv_indptr": None,
          "dump_logits": torch.zeros(8, 2, 8)}
    pool = SimpleNamespace(vanilla_backend=False, _physical_mem_gpu=torch.zeros(8, 1))
    for layer in range(8):
        out = Pillar.dispatch_attn_fwd([core, topk], md, pool, q=torch.ones(1), layer_idx=layer)
        assert torch.equal(out, torch.full((1,), 2.0))
    src, rows, layer_rows = state["src"], state["rows"], state["layer_rows"]
    assert rows == [0, 1, 3, 5, 7] and len(core.scored) == 5
    assert all(md["dump_logits"][r].max() > 0 for r in range(5)) and md["dump_logits"][5:].abs().sum() == 0
    snap = Pillar.dispatch_output_snapshot([core, topk], md, {"dump_logits_len": 6})
    assert torch.equal(snap["dump_logits"][:5, :, :6], md["dump_logits"][:5, :, :6])
    assert Pillar.dispatch_update_selected_indices([core, topk], [], {}, {"dump_logits": snap["dump_logits"]}, "cpu") == "orig"
    assert topk.calls == [(5, 2, 8)]  # the top-k ran on the 5 source rows, not 8 layers
    out_idx = captured["out_idx"]
    assert out_idx.shape == (3, 8, 2, 4) and out_idx.is_contiguous()
    assert [int(out_idx[0, layer, 0, 0]) for layer in range(8)] == layer_rows == [0, 1, 2, 2, 3, 3, 4, 4]
    with pytest.raises(RuntimeError):
        Pillar.dispatch_output_snapshot([core, topk], md, {"dump_logits_len": 8})


def test_seven_layer_sharing_scope_preserves_attention_and_restores_native_methods():
    from sparsespec_rl.inference.score_sharing import score_share_scope

    Pillar, captured = _pillar(layers=28)
    original = dict(Pillar.__dict__)
    core, topk = FakeCore(), FakeTopK()
    md = dict(kv_indices=None, flatten_indices=torch.zeros(28, 1), request_type=None,
              verify_kv_indptr=None, dump_logits=torch.zeros(28, 2, 8))
    pool = SimpleNamespace(vanilla_backend=False, _physical_mem_gpu=torch.zeros(28, 1))
    with pytest.raises(RuntimeError, match='fixture failure'):
        with score_share_scope(7, 2, Pillar) as state:
            for layer in range(28):
                output = Pillar.dispatch_attn_fwd([core, topk], md, pool, q=torch.ones(1), layer_idx=layer)
                assert torch.equal(output, torch.full((1,), 2.0))
            assert state['rows'] == [0, 1, 5, 12, 19, 25]
            assert len(core.scored) == 6
            snap = Pillar.dispatch_output_snapshot([core, topk], md, {'dump_logits_len': 6})
            Pillar.dispatch_update_selected_indices([core, topk], [], {}, {'dump_logits': snap['dump_logits']}, 'cpu')
            assert captured['out_idx'].shape == (3, 28, 2, 4)
            assert topk.calls == [(6, 2, 8)]
            raise RuntimeError('fixture failure')
    assert dict(Pillar.__dict__) == original


def test_share_src_validation():
    cfg = OptConfig.from_dict({"share_src": [0, 1, 3, 3, 3, 5, 5, 5]})
    assert cfg.shares and cfg.share_src == (0, 1, 3, 3, 3, 5, 5, 5) and cfg.active
    assert not OptConfig().shares and OptConfig(score_share=2).shares
    with pytest.raises(ValueError, match="takes layer"):  # source 3 doesn't select for itself
        OptConfig(share_src=(0, 1, 3, 2))
    with pytest.raises(ValueError, match="not a layer"):
        OptConfig(share_src=(0, 1, 9))
    with pytest.raises(ValueError, match="either"):
        OptConfig(score_share=2, share_src=(0, 1))
    # the stride plan is one particular share_src
    src, rows, layer_rows = score_share_plan(28, 4, own_first=2)
    assert optim.plan_from_src(src) == (src, rows, layer_rows)


def test_score_share_with_explicit_sources():
    Pillar, captured = _pillar(layers=8)
    src = (0, 1, 4, 4, 4, 4, 7, 7)  # uneven groups, a source at the end of its group
    state = optim.install_score_share(Pillar, stride=1, share_src=src)
    core, topk = FakeCore(), FakeTopK()
    md = {"kv_indices": None, "flatten_indices": torch.zeros(8, 1), "request_type": None, "verify_kv_indptr": None,
          "dump_logits": torch.zeros(8, 2, 8)}
    pool = SimpleNamespace(vanilla_backend=False, _physical_mem_gpu=torch.zeros(8, 1))
    for layer in range(8):
        Pillar.dispatch_attn_fwd([core, topk], md, pool, q=torch.ones(1), layer_idx=layer)
    assert state["rows"] == [0, 1, 4, 7] and len(core.scored) == 4
    snap = Pillar.dispatch_output_snapshot([core, topk], md, {"dump_logits_len": 6})
    Pillar.dispatch_update_selected_indices([core, topk], [], {}, {"dump_logits": snap["dump_logits"]}, "cpu")
    out_idx = captured["out_idx"]
    assert [int(out_idx[0, layer, 0, 0]) for layer in range(8)] == [0, 1, 2, 2, 2, 2, 3, 3]
    Bad, _ = _pillar(layers=8)
    optim.install_score_share(Bad, stride=1, share_src=(0, 1, 2))
    with pytest.raises(ValueError, match="3 layers"):
        Bad.dispatch_attn_fwd([core, topk], md, pool, q=torch.ones(1), layer_idx=0)


def test_buffer_guards_raise_before_an_overflow():
    Pillar, _ = _pillar()
    optim.install_buffer_guards(Pillar)
    draft = SimpleNamespace(status=SimpleNamespace(name="DRAFT"), len_loading_kv_cache=40)
    verify = SimpleNamespace(status=SimpleNamespace(name="VERIFY"), len_loading_kv_cache=5000)
    Pillar.dispatch_prepare_fwd_metadata(input_metadata={"_n": 7}, active_requests=[draft, verify])
    with pytest.raises(optim.BufferOverflow, match="verify"):
        Pillar.dispatch_prepare_fwd_metadata(input_metadata={"_n": 8}, active_requests=[draft])
    with pytest.raises(optim.BufferOverflow, match="draft"):
        Pillar.dispatch_prepare_fwd_metadata(input_metadata={"_n": 1}, active_requests=[draft, draft])


# ---- CUDA graph buckets --------------------------------------------------------------------------
def test_graph_buckets_replace_only_the_stock_list():
    class Wrapper:
        def capture(self, captured_args):
            self.got = list(captured_args)

    optim.install_graph_buckets(Wrapper, optim.FINE_GRAPH_BUCKETS)
    w = Wrapper()
    w.capture([1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640])
    assert w.got == optim.FINE_GRAPH_BUCKETS
    w.capture([1, 2, 3])
    assert w.got == [1, 2, 3]


# ---- capped pinned mirror -------------------------------------------------------------------------
class FakeTorch:
    """torch, except that pinned allocations (no CUDA here) are recorded instead of pinned."""
    Size, float16, uint8, int32 = torch.Size, torch.float16, torch.uint8, torch.int32
    get_default_dtype = staticmethod(torch.get_default_dtype)

    def __init__(self):
        self.pinned = []

    def empty(self, *size, **kw):
        if kw.pop("pin_memory", False):
            self.pinned.append(size)
        return torch.empty(*size, **kw)


def _pool_cls(T):
    class KVPool:
        def __init__(self, capacity):
            self.gpu = T.empty((4, capacity), dtype=T.float16)
            self._MAX_CPU_CAPACITY = capacity * 3 // 2
            self._free_cpu = list(range(self._MAX_CPU_CAPACITY))
            self._physical_mem_cpu = T.empty((self._MAX_CPU_CAPACITY, 4, 2, 8), dtype=T.float16, device="cpu",
                                             pin_memory=True)
            self.small = T.empty(8, dtype=T.int32, device="cpu", pin_memory=True)

    return KVPool


def test_mirror_cap_shrinks_the_pinned_mirror_and_free_list():
    T = FakeTorch()
    KVPool = _pool_cls(T)
    row = 4 * 2 * 8 * 2
    stats = optim.install_mirror_cap(KVPool, T, max_bytes=100 * row + 5, min_bytes=1000)
    real = T.empty
    pool = KVPool(capacity=200)  # stock mirror: 300 rows
    assert pool._physical_mem_cpu.shape == (100, 4, 2, 8) and pool._MAX_CPU_CAPACITY == 100
    assert sorted(pool._free_cpu) == list(range(100)) and stats["stock_rows"] == 300 and stats["rows"] == 100
    assert T.pinned == [((100, 4, 2, 8),), (8,)]  # still pinned through the stock allocator; small buffer untouched
    assert T.empty == real  # restored


def test_mirror_cap_never_grows_the_mirror_and_fails_loudly_without_one():
    T = FakeTorch()
    KVPool = _pool_cls(T)
    optim.install_mirror_cap(KVPool, T, max_bytes=10**9, min_bytes=1000)
    assert KVPool(capacity=200)._physical_mem_cpu.shape[0] == 300

    class NoMirror:
        def __init__(self):
            pass

    optim.install_mirror_cap(NoMirror, T, max_bytes=10**9)
    with pytest.raises(RuntimeError, match="no pinned mirror"):
        NoMirror()
