import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('gpu', ['', 'h200', 'l40s', 'L40S'])
def test_s3r_launcher_defaults_and_user_overrides(gpu):
    environment = dict(os.environ, SSRL_GPU_TYPE=gpu)
    result = subprocess.run(['bash', '-c',
        'source "$1"; printf "%s\\n" "${GRPO_DEFAULT_ARGS[@]}" --steps 2',
        'defaults-test', str(ROOT / 'scripts/grpo_defaults.sh')],
        env=environment, check=True, capture_output=True, text=True)
    args = result.stdout.splitlines()
    def value(flag):
        return args[len(args) - 1 - args[::-1].index(flag) + 1]
    assert value('--steps') == '2'
    assert args[args.index('--steps') + 1] == '50'
    assert value('--prompts-per-step') == '8'
    assert value('--group-size') == '8'
    l40s = gpu.lower() == 'l40s'
    assert value('--max-new-tokens') == ('4096' if l40s else '16384')
    assert value('--max-model-len') == ('8192' if l40s else '32768')
    assert value('--learning-rate') == '1e-5'
    assert value('--temperature') == '1.0'
    assert value('--epochs') == '1'
    assert value('--inference-memory-gb') == ('5' if l40s else '32')
    if l40s:
        assert value('--rollout-batch-size') == '1'
        assert '--verify-training-memory' in args
    assert '--gradient-checkpointing' in args


@pytest.mark.parametrize('mode,time', [('grpo', '06:00:00'), ('grpo_smoke', '00:20:00'),
                                      ('grpo_probe', '00:30:00'), ('rollouts','06:00:00'), ('validate', None)])
def test_launcher_resource_requests_without_submitting(tmp_path, mode, time):
    scripts, binaries = tmp_path / 'scripts', tmp_path / 'bin'
    scripts.mkdir()
    binaries.mkdir()
    shutil.copy(ROOT / 'scripts/run_inference.sh', scripts / 'run_inference.sh')
    shutil.copy(ROOT / 'scripts/grpo_defaults.sh', scripts / 'grpo_defaults.sh')
    (scripts / 'prepare_inference.sh').write_text('#!/bin/bash\nexit 0\n')
    sbatch = binaries / 'sbatch'
    sbatch.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    sbatch.chmod(0o755)
    python = tmp_path / '.conda-sparsespec/bin/python'
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$@" >&2\nexit "${TEST_PREFLIGHT_EXIT:-0}"\n')
    python.chmod(0o755)
    environment = dict(os.environ, PATH=str(binaries) + os.pathsep + os.environ['PATH'])
    environment['SSRL_BASE'] = str(tmp_path)
    environment.pop('SSRL_EXCLUDE_NODES', None)
    environment.pop('SSRL_GRPO_TIME', None)
    environment.pop('SSRL_GRPO_HOST_MEM', None)
    environment.pop('SSRL_GPU_TYPE', None)
    environment.pop('SSRL_SMOKE_TIME', None)
    environment.pop('SSRL_SMOKE_HOST_MEM', None)
    environment.pop('SSRL_ROLLOUT_TIME', None)
    environment.pop('SSRL_ROLLOUT_HOST_MEM', None)
    environment.pop('SSRL_PROBE_TIME', None)
    environment.pop('SSRL_PROBE_HOST_MEM', None)
    result = subprocess.run(['bash', str(scripts / 'run_inference.sh'), mode, '--steps', '2'],
                            env=environment, capture_output=True, text=True, check=True)
    args = result.stdout.splitlines()
    assert not any(arg.startswith('--exclude=') for arg in args)
    assert args[-3:] == [mode, '--steps', '2']
    if time:
        assert '--time=' + time in args
        assert ('--mem=128G' if mode in ('grpo','rollouts','grpo_probe') else '--mem=32G') in args
        environment[{'grpo':'SSRL_GRPO_TIME','grpo_smoke':'SSRL_SMOKE_TIME',
                     'grpo_probe':'SSRL_PROBE_TIME','rollouts':'SSRL_ROLLOUT_TIME'}[mode]] = '02:00:00'
        environment['SSRL_GPU_TYPE'] = 'l40s'
        result = subprocess.run(['bash', str(scripts / 'run_inference.sh'), mode],
                                env=environment, capture_output=True, text=True, check=True)
        assert '--time=02:00:00' in result.stdout.splitlines()
        assert '--gpus=l40s:1' in result.stdout.splitlines()
        if mode == 'grpo':
            preflight = result.stderr.splitlines()
            for flag, value in [('--max-new-tokens', '4096'), ('--max-model-len', '8192'),
                                ('--inference-memory-gb', '5'), ('--rollout-batch-size', '1')]:
                index = len(preflight) - 1 - preflight[::-1].index(flag)
                assert preflight[index + 1] == value
        environment['TEST_PREFLIGHT_EXIT'] = '2'
        result = subprocess.run(['bash', str(scripts / 'run_inference.sh'), mode],
                                env=environment, capture_output=True, text=True)
        if mode == 'grpo_probe':
            assert result.returncode == 0  # Probe has no heavy login-node preflight.
        else:
            assert result.returncode == 2
            assert result.stdout == ''  # No sbatch call after failed login-node checks.
    else:
        assert not any(arg.startswith('--time=') for arg in args)
        environment['SSRL_EXCLUDE_NODES'] = 'node9999'
        result = subprocess.run(['bash', str(scripts / 'run_inference.sh'), mode],
                                env=environment, capture_output=True, text=True, check=True)
        assert '--exclude=node9999' in result.stdout.splitlines()
