import importlib.util
import json
from pathlib import Path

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
