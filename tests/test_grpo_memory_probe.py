"""The probe must reject partial fixtures instead of offering false reassurance."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('grpo_memory_probe', Path(__file__).resolve().parents[1] / 'scripts/grpo_memory_probe.py')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_full_fixture_requires_concurrency_length_and_margin():
    args = dict(phases=[dict(estimated_peak_free_bytes=2 * 2**30)], observed=8, requested=8,
                responses=8, response_tokens=8 * 4096, token_limit=4096, minimum_free=1)
    assert probe.verdict(**args) == []
    assert 'only 3/8' in probe.verdict(**dict(args, observed=3))[0]
    assert 'full token limit' in probe.verdict(**dict(args, response_tokens=512))[0]
    assert 'headroom' in probe.verdict(**dict(args, phases=[dict(estimated_peak_free_bytes=0)]))[0]


@pytest.mark.parametrize('backends', [probe.ARMS, ('dense', 'adaptive')])
def test_worker_failure_does_not_hide_other_backend_results(tmp_path, monkeypatch, backends):
    import subprocess
    import json
    from types import SimpleNamespace

    calls = []
    def run(command, **kwargs):
        arm = command[-1]
        calls.append(arm)
        probe.write_report(tmp_path / 'probe' / arm / 'summary.json', dict(passed=arm != 'fixed'))
        return SimpleNamespace(returncode=int(arm == 'fixed'))
    monkeypatch.setattr(subprocess, 'run', run)
    args = ['--model', 'base', '--data', 'data.jsonl', '--out', str(tmp_path / 'probe'),
            '--controller-model', 'calibration.json', '--backends', *backends]
    for arm in backends:
        args.extend([f'--resume-{arm}', f'{arm}-checkpoint'])
    failed = 'fixed' in backends
    assert probe.main(args) == int(failed)
    assert calls == list(backends)
    summary = json.loads((tmp_path / 'probe/summary.json').read_text())
    assert summary['status'] == 'complete'
    assert summary['passed'] == (not failed)
    assert summary['backends']['adaptive']['passed']


def test_trusted_resume_flag_requires_checkpoint(tmp_path):
    pytest.importorskip('torch')
    from sparsespec_rl.grpo.train import main
    with pytest.raises(SystemExit):
        main(['--trust-resume', '--data', 'missing.jsonl', '--out', str(tmp_path / 'out.jsonl')])
