from copy import deepcopy
import json

import pytest

from sparsespec_rl.analysis.training import build_comparison, load_runs, write_report
from sparsespec_rl.grpo.metrics import inference_summary
from sparsespec_rl.grpo.provenance import model_identity


def run_item(label='dense', seconds=10):
    run = dict(run_id=label, label=label, data_sha256='data', base_model={'sha256': 'weights'},
               parameters=dict(backend=label, seed=1, beta=0),
               segments=[dict(source_sha256='source', packages={'torch': '2.8.0'}, device='cpu',
                              meta={'gpu_type': None})])
    rows = [dict(step=step, run_id=label, run=run, generation={'seed': step}, prompt_ids=['a'],
                 wall_seconds=seconds * step, step_seconds=seconds - 1,
                 rollout_seconds=seconds / 2, reward_seconds=0.1, scoring_seconds=0.5,
                 optimization_seconds=seconds / 2 - 2, sync_seconds=0.1,
                 checkpoint_seconds=0.2, committed_tokens=100, updated=True,
                 reward_mean=0.5, loss=0.1, kl=None, truncated=0, next_policy=f'policy-{step}')
            for step in (1, 2)]
    return dict(label=label, run_id=label, run=run, rows=rows, paths=[label + '.jsonl'])


def test_speedups_use_cumulative_time_and_reject_mismatches():
    dense, adaptive = run_item(), run_item('adaptive', seconds=5)
    report = build_comparison([dense, adaptive])
    assert report['baseline'] == 'dense'
    assert report['runs'][1]['wall_speedup'] == 2
    assert report['runs'][1]['output_tok_s'] == 20
    adaptive['run']['parameters']['seed'] = 2
    report = build_comparison([dense, adaptive])
    assert report['runs'][1]['wall_speedup'] is None
    assert 'seed differs' in report['runs'][1]['comparison_issues']
    adaptive = run_item('adaptive', seconds=5)
    adaptive['rows'][0]['generation']['seed'] = 999
    assert build_comparison([dense, adaptive])['runs'][1]['wall_speedup'] is None


def test_resumed_logs_include_prior_history_once(tmp_path):
    item = run_item()
    original, resumed = tmp_path / 'first.jsonl', tmp_path / 'resumed.jsonl'
    original.write_text(json.dumps(item['rows'][0]) + '\n')
    resumed.write_text(json.dumps(item['rows'][1]) + '\n')
    resumed.with_suffix('.run.json').write_text(json.dumps(dict(prior_history=item['rows'][:1])))
    runs = load_runs([resumed])
    assert len(runs[0]['rows']) == 2
    combined = load_runs([original, resumed])
    assert len(combined) == 1
    assert build_comparison(combined)['runs'][0]['wall_seconds'] == 20
    broken = deepcopy(item['rows'][1])
    broken['loss'] = 9
    original.write_text(json.dumps(broken) + '\n')
    with pytest.raises(ValueError, match='conflicting step'):
        load_runs([original, resumed])


def test_inference_summary_counts_sampler_work_without_double_counting_overhead():
    summary = inference_summary(dict(controller_summary=dict(
        by_budget={'s=0.05': dict(drafted=6, accepted=3, committed=4, iterations=8)},
        overhead={'hook_s': 0.01}, decide_s=0.001)))
    assert summary['acceptance_rate'] == 0.5
    assert summary['sampler_tau'] == 4
    assert summary['budget_iterations'] == {'s=0.05': 8}
    assert summary['controller_hook_seconds'] == 0.01


def test_model_fingerprint_uses_contents_not_directory_name(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    for folder in (a, b):
        (folder / 'model.safetensors').write_bytes(b'weights')
        (folder / 'config.json').write_text('{}')
    assert model_identity(a)['sha256'] == model_identity(b)['sha256']
    (b / 'model.safetensors').write_bytes(b'changed')
    assert model_identity(a)['sha256'] != model_identity(b)['sha256']


def test_report_writes_html_curves_and_machine_readable_outputs(tmp_path):
    pytest.importorskip('matplotlib')
    output = tmp_path / 'report'
    report = write_report([run_item(), run_item('adaptive', 5)], output)
    assert report['runs'][1]['wall_speedup'] == 2
    for name in ('report.html', 'training-curves.png', 'summary.json', 'steps.csv', 'comparison.csv'):
        assert (output / name).stat().st_size > 0
    assert '<svg' in (output / 'report.html').read_text()
    assert 'KL not recorded' in (output / 'report.html').read_text()
    assert len((output / 'steps.csv').read_text().splitlines()) == 5
