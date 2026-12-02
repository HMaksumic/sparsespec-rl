"""Full, unsharded HF weights; no TorchRL or weight transport."""

import json
from collections.abc import Mapping
from pathlib import Path


def read_weights(source):
    """Read a full state dict or local checkpoint, independent of trainer transport."""
    import torch
    if isinstance(source, Mapping):
        return dict(source)
    path = Path(source)
    if path.is_dir():
        index = path / "model.safetensors.index.json"
        # Several parameter names can point to one shard; load each shard once.
        names = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
        files = [path / name for name in names]
    else:
        files = [path]
    weights = {}
    for file in files:
        if file.suffix == ".safetensors":
            from safetensors.torch import load_file
            part = load_file(str(file), device="cpu")
        else:
            part = torch.load(file, map_location="cpu", weights_only=True)
        if weights.keys() & part.keys():
            raise ValueError("duplicate keys in checkpoint shards")
        weights.update(part)
    return weights


def weight_schema(model_path):
    """Get canonical HF names/shapes on meta tensors without loading another model."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_path))
    return {k: tuple(v.shape) for k, v in model.state_dict().items()}, model.config.tie_word_embeddings


def validate_weights(weights, schema, tied):
    """Check a complete compatible snapshot before the resident engine is modified."""
    import torch
    if tied and "lm_head.weight" not in weights and "model.embed_tokens.weight" in weights:
        # HF checkpoints may store tied embeddings only once; expose the alias
        # expected by state_dict validation without inventing a second parameter.
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    if weights.keys() != schema.keys():
        raise ValueError(f"weight keys differ: missing={schema.keys() - weights.keys()}, extra={weights.keys() - schema.keys()}")
    for name, shape in schema.items():
        value = weights[name]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or not value.is_floating_point():
            raise ValueError(f"invalid weight tensor: {name}; expected floating tensor {shape}")
    if tied and not torch.equal(weights["lm_head.weight"], weights["model.embed_tokens.weight"]):
        raise ValueError("tied embedding and lm_head weights differ")


def sparsespec_weights(weights):
    """HF names -> SparseSpec's merged projection layout, with original ordering."""
    import torch
    result = {k.removeprefix("model."): v for k, v in weights.items()}
    # Upstream uses fused projections; concatenate HF components in its exact
    # Q/K/V and gate/up order so a trainer's ordinary HF snapshot can be installed.
    for name in list(result):
        if ".q_proj." in name:
            result[name.replace("q_proj", "wqkv")] = torch.cat([
                result.pop(name.replace("q_proj", part)) for part in ("q_proj", "k_proj", "v_proj")
            ])
        elif ".gate_proj." in name:
            result[name.replace("gate_proj", "w12")] = torch.cat([
                result.pop(name), result.pop(name.replace("gate_proj", "up_proj"))
            ])
    return result
