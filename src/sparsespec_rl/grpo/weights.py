"""Validated single-rank mapping from HF Qwen weights to SparseSpec weights."""


def policy_mapping(target, source, *, q_rows, kv_rows):
    mapping, consumed = [], set()
    fused = {
        "self_attn.wqkv": (("q_proj", "k_proj", "v_proj"), (q_rows, kv_rows, kv_rows)),
        "mlp.w12": (("gate_proj", "up_proj"), None),
    }
    for name, destination in target.items():
        keys = ["lm_head.weight" if name == "lm_head.weight" else f"model.{name}"]
        sizes = (destination.shape[0],)
        if name == "lm_head.weight" and name not in source:
            keys = ["model.embed_tokens.weight"]
        for projection, (parts, rows) in fused.items():
            marker = f".{projection}."
            if marker in name:
                stem, parameter = name.split(marker)
                family = projection.split(".")[0]
                keys = [f"model.{stem}.{family}.{part}.{parameter}" for part in parts]
                sizes = rows or (destination.shape[0] // 2,) * 2
        if sum(sizes) != destination.shape[0]:
            raise ValueError(f"fused projection size mismatch for {name}")
        offset = 0
        for key, size in zip(keys, sizes, strict=True):
            tensor = source.get(key)
            expected_shape = (size, *destination.shape[1:])
            if tensor is None or tensor.shape != expected_shape or not tensor.is_floating_point():
                raise ValueError(f"missing or incompatible policy tensor {key}; expected {expected_shape}")
            mapping.append((destination, offset, size, tensor))
            offset += size
            consumed.add(key)
    unexpected = source.keys() - consumed
    if unexpected:
        raise ValueError(f"unexpected HF policy tensors: {sorted(unexpected)}")
    return mapping


def copy_policy(mapping):
    import torch

    with torch.inference_mode():
        for destination, offset, size, tensor in mapping:
            destination.narrow(0, offset, size).copy_(tensor)
