import importlib.util
from pathlib import Path
import subprocess
from types import SimpleNamespace

SPEC = importlib.util.spec_from_file_location('gpu_readiness', Path(__file__).resolve().parents[1] / 'scripts/gpu_readiness.py')
readiness = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(readiness)


def test_retry_802_in_fresh_process_then_publish_arch(tmp_path):
    calls, sleeps = [], []
    def runner(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            return SimpleNamespace(returncode=1, stdout='', stderr='Error 802: system not yet initialized')
        return SimpleNamespace(returncode=0, stdout='GPU_READY_JSON={"arch":"9.0"}\n', stderr='')
    arch = tmp_path / 'arch.txt'
    assert readiness.run_probe(3, 10, arch, runner, sleeps.append) == 0
    assert len(calls) == 2
    assert all(command[-1] == '--probe' for command in calls)
    assert sleeps == [10]
    assert arch.read_text() == '9.0\n'


def test_persistent_802_is_bounded_and_collects_fabric_diagnostics(tmp_path):
    calls = []
    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=1, stdout='', stderr='Error 802: system not yet initialized')
    arch = tmp_path / 'arch.txt'
    arch.write_text('stale')
    assert readiness.run_probe(3, 0, arch, runner, lambda _: None) == 1
    assert len([c for c in calls if c[-1] == '--probe']) == 3
    assert ['nvidia-smi', '-q'] in calls
    assert ['systemctl', 'is-active', 'nvidia-fabricmanager'] in calls
    assert not arch.exists()


def test_non_802_failure_is_not_retried():
    calls = []
    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=1, stdout='', stderr='No module named torch')
    assert readiness.run_probe(3, 10, runner=runner, sleep=lambda _: None) == 1
    assert len([c for c in calls if c[-1] == '--probe']) == 1


def test_hung_probe_still_collects_diagnostics():
    calls = []
    def runner(command, **kwargs):
        calls.append(command)
        if command[-1] == '--probe':
            raise subprocess.TimeoutExpired(command, 90)
        return SimpleNamespace(returncode=0, stdout='diagnostic', stderr='')
    assert readiness.run_probe(runner=runner) == 1
    assert ['nvidia-smi', '-q'] in calls
