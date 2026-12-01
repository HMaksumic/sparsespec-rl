from types import SimpleNamespace

import pytest

from sparsespec_rl.inference import Completion, InferenceBackend, create_inference_backend


class Engine:
    vocab_size = 100

    def __init__(self):
        self.calls = []

    def generate(self, requests, max_tokens, temperature, seed):
        self.calls.append((requests, max_tokens, temperature, seed))
        return [Completion([r[0]], "length") for r in requests], {"native_count": len(requests)}

    def close(self):
        self.closed = True

    def validate_weights(self, weights):
        if not weights:
            raise ValueError("empty weights")

    def load_weights(self, weights):
        if weights.get("fail"):
            raise RuntimeError("partial update")


def test_maps_groups_greedy_duplicates_and_repeated_calls():
    engine = Engine()
    inference_backend = InferenceBackend(engine)
    for _ in range(2):
        batch = inference_backend.generate({"a": [3, 4], 9: [7]}, 2, max_new_tokens=4, temperature=0, seed=2)
        assert list(batch.outputs) == ["a", 9]
        assert [c.completion_token_ids for c in batch.outputs["a"]] == [[3], [3]]
        assert [c.completion_token_ids for c in batch.outputs[9]] == [[7], [7]]
        assert batch.metrics["output_tokens"] == 4
        assert batch.metrics["input_tokens"] == 6
        assert batch.metrics["native_count"] == 4
    assert len(engine.calls) == 2
    assert inference_backend.generate({}).outputs == {}
    assert len(engine.calls) == 2


@pytest.mark.parametrize("kwargs", [{"num_samples": 0}, {"num_samples": True},
    {"max_new_tokens": 0}, {"temperature": float("nan")}, {"temperature": -1}, {"seed": -1}])
def test_invalid_sampling(kwargs):
    with pytest.raises(ValueError):
        InferenceBackend(Engine()).generate({"a": [1]}, **kwargs)


@pytest.mark.parametrize("tokens", [[], [-1], [True], [100]])
def test_invalid_prompt(tokens):
    with pytest.raises(ValueError):
        InferenceBackend(Engine()).generate({"a": tokens})


def test_concurrency_close_and_incomplete_batches():
    engine = Engine()
    inference_backend = InferenceBackend(engine)
    with inference_backend._lock, pytest.raises(RuntimeError, match="already running"):
        inference_backend.generate({"a": [1]})
    engine.generate = lambda *a: ([], {})
    with pytest.raises(RuntimeError, match="incomplete"):
        inference_backend.generate({"a": [1]})
    inference_backend.close()
    inference_backend.close()
    assert engine.closed
    with pytest.raises(RuntimeError, match="closed"):
        inference_backend.generate({})


def test_failed_weight_update_blocks_generation_until_reloaded(monkeypatch):
    from sparsespec_rl.inference import weights
    monkeypatch.setattr(weights, "read_weights", dict)
    inference_backend = InferenceBackend(Engine())
    with pytest.raises(ValueError):
        inference_backend.load_weights({})
    assert inference_backend.generate({"a": [1]}).outputs
    with pytest.raises(RuntimeError, match="partial"):
        inference_backend.load_weights({"fail": True})
    with pytest.raises(RuntimeError, match="reload"):
        inference_backend.generate({"a": [1]})
    assert inference_backend.load_weights({"valid": True})["load_weights_s"] >= 0
    assert inference_backend.generate({"a": [1]}).outputs


def test_factory_rejects_unimplemented_adaptive():
    with pytest.raises(ValueError):
        create_inference_backend("sparsespec_adaptive", "unused")


def test_vllm_adapter_flattens_samples_and_uses_native_weight_loader(monkeypatch):
    pytest.importorskip("torch")
    import sys
    from sparsespec_rl.inference import vllm
    calls = []

    class LLM:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.llm_engine = SimpleNamespace(engine_core=SimpleNamespace(
                shutdown=lambda: calls.append("shutdown")))

        def collective_rpc(self, fn):
            return [0]

        def get_tokenizer(self):
            return SimpleNamespace(eos_token_id=99, convert_tokens_to_ids=lambda t: None)

        def generate(self, prompts, params, **kwargs):
            assert all(p.n == 1 and p.top_k == -1 and p.top_p == 1.0 for p in params)
            assert [p.seed for p in params] == [2, 3, 4]
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[p["prompt_token_ids"][0]],
                finish_reason="length")]) for p in prompts]

        def apply_model(self, fn):
            calls.append(fn)

        def reset_prefix_cache(self):
            calls.append("reset")

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=LLM, SamplingParams=lambda **kw: SimpleNamespace(**kw)))
    monkeypatch.setattr(vllm, "weight_schema", lambda p: ({"model.embed_tokens.weight": (100, 2)}, False))
    engine = vllm.VLLM("unused")
    inference_backend = InferenceBackend(engine)
    assert len(inference_backend.generate({"a": [5]}, 3, temperature=0, seed=2).outputs["a"]) == 3
    engine.load_weights({})
    assert calls[-1] == "reset"
    assert len([c for c in calls if isinstance(c, dict)]) == 1  # initialized once
    inference_backend.close()
    assert calls[-1] == "shutdown"
