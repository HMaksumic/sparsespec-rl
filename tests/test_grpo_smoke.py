import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location('grpo_smoke', Path(__file__).resolve().parents[1] / 'scripts/grpo_smoke.py')
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def test_smoke_requires_actual_updates_and_acknowledged_sync(tmp_path):
    (tmp_path / 'checkpoint.json').write_text(json.dumps(dict(step=2)))
    rows = [dict(updated=True, next_policy='B'),
            dict(updated=True, rollout_policy='B', checkpoint=str(tmp_path))]
    smoke.validate_rows(rows)
    rows[1]['rollout_policy'] = 'A'
    with pytest.raises(RuntimeError, match='synchronized'):
        smoke.validate_rows(rows)
    rows[1]['updated'] = False
    with pytest.raises(RuntimeError, match='optimizer'):
        smoke.validate_rows(rows)


def test_small_smoke_memory_and_context_configuration(tmp_path):
    args = SimpleNamespace(model=tmp_path, backend='fixed', max_new_tokens=64,
                           max_model_len=4096, inference_memory_gb=8, rollout_batch_size=1)
    flags = smoke.training_arguments(args, tmp_path / 'data', tmp_path / 'log')
    assert flags[flags.index('--inference-memory-gb') + 1] == '8'
    assert flags[flags.index('--max-model-len') + 1] == '4096'
    assert flags[flags.index('--steps') + 1] == '2'
    assert flags[flags.index('--group-size') + 1] == '4'
    assert flags[flags.index('--rollout-batch-size') + 1] == '1'
    data = tmp_path / 'data'
    smoke.write_data(data)
    assert len(json.loads(data.read_text())['prompt'][0]['content']) > 192


def test_shared_smoke_requires_observed_sharing_in_both_steps(tmp_path):
    (tmp_path / 'checkpoint.json').write_text(json.dumps(dict(step=2)))
    shared = dict(stride=7, layers=28, rows=[0, 1, 5, 12, 19, 25])
    rows = [dict(updated=True, next_policy='B', inference_metrics=dict(score_sharing=shared)),
            dict(updated=True, rollout_policy='B', checkpoint=str(tmp_path),
                 inference_metrics=dict(score_sharing=shared))]
    smoke.validate_rows(rows, score_share=7)
    rows[1]['inference_metrics'] = {}
    with pytest.raises(RuntimeError, match='not observed'):
        smoke.validate_rows(rows, score_share=7)
