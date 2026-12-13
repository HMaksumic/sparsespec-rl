import json

import pytest

from sparsespec_rl.inference.backend import InferenceBackend, Response
from sparsespec_rl.results import json_compatible
from sparsespec_rl.sparsespec_hook import write_log

np = pytest.importorskip('numpy')


def native_metrics():
    return dict(graph_captured_tokens=np.int64(128), graph_padded_tokens=np.int64(7),
                ratio=np.float32(0.5), flag=np.bool_(True), counts=np.array([1, 2], dtype=np.int64),
                nested=[{'budget': np.float64(0.05), 'switches': np.int64(2)}])


def test_native_metrics_keep_numeric_types_after_strict_json_roundtrip():
    with pytest.raises(TypeError):
        json.dumps(native_metrics(), allow_nan=False)
    converted = json.loads(json.dumps(json_compatible(native_metrics()), allow_nan=False))
    assert converted['graph_captured_tokens'] == 128
    assert type(converted['graph_captured_tokens']) is int
    assert converted['counts'] == [1, 2]
    assert converted['flag'] is True
    assert converted['nested'] == [{'budget': 0.05, 'switches': 2}]
    with pytest.raises(ValueError):
        json.dumps(json_compatible({'latency': np.float64('nan')}), allow_nan=False)
    with pytest.raises(TypeError):
        json_compatible({'unknown': object()})


def test_shared_api_returns_json_ready_native_metrics():
    class Engine:
        def generate(self, prompts, *args):
            return [Response([2], 'eos') for _ in prompts], native_metrics()
    result = InferenceBackend(Engine()).generate({'a': [1]}, num_samples=2)
    payload = json.loads(json.dumps(result.metrics, allow_nan=False))
    assert payload['responses'] == 2
    assert payload['graph_padded_tokens'] == 7
    assert type(result.metrics['graph_padded_tokens']) is int


def test_controller_trace_decisions_and_summary_accept_native_metrics(tmp_path):
    path = tmp_path / 'trace.jsonl'
    write_log(path, [], [{'window': np.int64(1), 'predicted': {'s=0.05': np.float64(0.1)}}], native_metrics())
    decision, summary = [json.loads(line) for line in path.read_text().splitlines()]
    assert decision['window'] == 1
    assert summary['graph_captured_tokens'] == 128
