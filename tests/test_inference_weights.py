from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from sparsespec_rl.inference.weights import read_weights, sparsespec_weights, validate_weights


def test_hf_projections_merge_in_native_order_without_changing_source():
    weights = {f"model.layers.0.self_attn.{name}.weight": torch.full((rows, 2), value)
               for name, rows, value in [("q_proj", 4, 1.), ("k_proj", 2, 2.), ("v_proj", 2, 3.)]}
    weights.update({f"model.layers.0.mlp.{name}.weight": torch.full((3, 2), value)
                    for name, value in [("gate_proj", 4.), ("up_proj", 5.)]})
    weights["model.layers.0.self_attn.q_norm.weight"] = torch.ones(2)
    packed = sparsespec_weights(weights)
    assert packed["layers.0.self_attn.wqkv.weight"][:, 0].tolist() == [1.] * 4 + [2.] * 2 + [3.] * 2
    assert packed["layers.0.mlp.w12.weight"][:, 0].tolist() == [4.] * 3 + [5.] * 3
    assert "layers.0.self_attn.q_norm.weight" in packed
    assert "model.layers.0.self_attn.q_proj.weight" in weights


def test_sparse_loading_reuses_allocations_and_matches_fresh_load(monkeypatch):
    from sparsespec_rl.inference.sparsespec import SparseSpec
    model = torch.nn.Linear(2, 3, bias=False)
    engine = SparseSpec.__new__(SparseSpec)
    engine.torch = torch
    engine.runtime = {"model": SimpleNamespace(model=model)}
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    pointer = model.weight.data_ptr()
    weights = {"weight": torch.full((3, 2), 0.25)}
    engine.load_weights(weights)
    expected = torch.nn.Linear(2, 3, bias=False)
    expected.load_state_dict(weights)
    assert model.weight.data_ptr() == pointer
    assert torch.equal(model(torch.ones(1, 2)), expected(torch.ones(1, 2)))


def test_validate_full_snapshot_and_tied_weights_before_mutation():
    schema = {"model.embed_tokens.weight": (3, 2), "lm_head.weight": (3, 2)}
    weights = {"model.embed_tokens.weight": torch.ones(3, 2)}
    validate_weights(weights, schema, tied=True)
    assert weights["lm_head.weight"] is weights["model.embed_tokens.weight"]
    with pytest.raises(ValueError, match="keys"):
        validate_weights({}, schema, tied=False)
    with pytest.raises(ValueError, match="invalid weight"):
        validate_weights({k: torch.ones(2) for k in schema}, schema, tied=False)
    weights["lm_head.weight"] = torch.zeros(3, 2)
    with pytest.raises(ValueError, match="tied"):
        validate_weights(weights, schema, tied=True)


def test_read_local_snapshot(tmp_path):
    path = tmp_path / "weights.pt"
    torch.save({"weight": torch.ones(2)}, path)
    assert torch.equal(read_weights(path)["weight"], torch.ones(2))


def test_vllm_native_load_and_sync(monkeypatch):
    from sparsespec_rl.inference.vllm import _load_model_weights
    seen = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: seen.append("sync"))
    _load_model_weights(SimpleNamespace(load_weights=lambda items: seen.append(dict(items))), {"w": torch.ones(2)})
    assert "w" in seen[0] and seen[1] == "sync"
