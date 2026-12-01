import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.download_model import ensure_model, model_ready


def write_model(path, sharded=False):
    path.mkdir(exist_ok=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (path / name).write_text("{}")
    if sharded:
        (path / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"a": "part-1.safetensors", "b": "part-2.safetensors"}}))
        names = ["part-1.safetensors", "part-2.safetensors"]
    else:
        names = ["model.safetensors"]
    for name in names:
        (path / name).write_bytes(b"checkpoint")


def test_complete_local_model_never_downloads(tmp_path, monkeypatch):
    write_model(tmp_path)
    def unexpected_download(**kwargs):
        raise AssertionError("local model must not use the network")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=unexpected_download))
    ensure_model(tmp_path)
    ensure_model(tmp_path, check_only=True)


def test_missing_shard_downloads_once_then_reuses(tmp_path, monkeypatch):
    write_model(tmp_path, sharded=True)
    (tmp_path / "part-2.safetensors").unlink()
    calls = []
    def download(**kwargs):
        calls.append(kwargs)
        write_model(tmp_path, sharded=True)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    assert not model_ready(tmp_path)
    ensure_model(tmp_path)
    ensure_model(tmp_path)
    assert len(calls) == 1
    assert calls[0]["repo_id"] == "Qwen/Qwen3-1.7B"


def test_gpu_check_never_downloads_an_incomplete_model(tmp_path):
    with pytest.raises(SystemExit, match="login node"):
        ensure_model(tmp_path, check_only=True)


def test_empty_weights_and_broken_index_are_not_complete(tmp_path):
    write_model(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"")
    assert not model_ready(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text("broken")
    assert not model_ready(tmp_path)


def test_failed_setup_does_not_submit_a_gpu_job(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(Path(__file__).parents[1] / "scripts/run_inference.sh", scripts)
    (scripts / "prepare_inference.sh").write_text("echo setup-failed; exit 1\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sbatch = bin_dir / "sbatch"
    sbatch.write_text(f"#!/bin/sh\ntouch '{tmp_path / 'submitted'}'\n")
    sbatch.chmod(0o755)
    result = subprocess.run(["bash", str(scripts / "run_inference.sh"), "vllm"],
                            env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert not (tmp_path / "submitted").exists()
    assert "setup-failed" in (tmp_path / "logs/inference-setup.log").read_text()


@pytest.mark.parametrize("activation_status", [0, 7])
def test_gpu_launcher_handles_conda_hooks_and_activation_failure(tmp_path, activation_status):
    conda_root = tmp_path / "conda"
    profile = conda_root / "etc/profile.d"
    profile.mkdir(parents=True)
    (profile / "conda.sh").write_text('''
conda() {
    export CONDA_PREFIX="$2"
    export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS} -mock-hook"
    return "$MOCK_ACTIVATION_STATUS"
}
python() { echo 9.0; }
git() { echo mock-revision; }
nvidia-smi() { :; }
srun() {
    case "$-" in *u*) ;; *) return 9 ;; esac
    echo diagnostic-reached
}
''')
    env_python = tmp_path / ".conda-sparsespec/bin/python"
    env_python.parent.mkdir(parents=True)
    env_python.write_text("#!/bin/sh\nexit 0\n")
    env_python.chmod(0o755)
    bootstrap = tmp_path / "bootstrap.sh"
    bootstrap.write_text('''
module() { export MOCK_MODULE_OPTION="${MOCK_MODULE_OPTION}"; }
conda() { echo "$MOCK_CONDA_ROOT"; }
''')
    env = {**os.environ, "BASH_ENV": str(bootstrap), "SSRL_BASE": str(tmp_path),
           "SLURM_SUBMIT_DIR": str(tmp_path), "SLURM_JOB_ID": "test",
           "SLURM_CPUS_PER_TASK": "4", "MOCK_CONDA_ROOT": str(conda_root),
           "MOCK_ACTIVATION_STATUS": str(activation_status)}
    env.pop("NVCC_PREPEND_FLAGS", None)
    result = subprocess.run(
        ["bash", str(Path(__file__).parents[1] / "slurm/inference.sbatch"), "diagnose_vllm"],
        env=env, capture_output=True, text=True)
    assert result.returncode == activation_status, result.stderr
    assert ("diagnostic-reached" in result.stdout) == (activation_status == 0)


@pytest.mark.parametrize("native_status", [0, -6])
def test_diagnostic_collects_all_stages_and_only_smokes_after_clean_startup(tmp_path, monkeypatch, native_status):
    from scripts import diagnose_vllm
    report = tmp_path / "diagnostic.json"
    monkeypatch.setattr(sys, "argv", ["diagnose_vllm", "--model", "unused", "--out", str(report)])
    monkeypatch.setattr(diagnose_vllm.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(diagnose_vllm.shutil, "which", lambda name: None)
    commands = []
    def run(command, **kwargs):
        commands.append(command)
        return native_status if len(commands) == 3 else 0
    monkeypatch.setattr(diagnose_vllm, "run", run)
    assert diagnose_vllm.main() == (0 if native_status == 0 else 1)
    result = json.loads(report.read_text())
    assert result["passed"] == (native_status == 0)
    assert len(result["stages"]) == (6 if native_status == 0 else 5)
    assert result["stages"][4]["stage"] == "HF weight schema"
    if native_status == 0:
        assert "smoke_inference.py" in commands[-1][4]


def test_diagnostic_survives_native_abort_and_kills_timed_out_children():
    from scripts.diagnose_vllm import run
    import signal
    command = [sys.executable, "-c", "import os, resource; resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); os.abort()"]
    assert run(command) == -signal.SIGABRT
    assert run([sys.executable, "-c", "import time; time.sleep(10)"], timeout=0.05) == 124
    assert run([sys.executable, "-c", "pass"]) == 0


def test_setup_pins_native_wheel_once_and_reuses_it(tmp_path):
    base = tmp_path / "assets"
    env_path = base / ".conda-sparsespec"
    (env_path / "bin").mkdir(parents=True)
    for name in ("python", "nvcc"):
        path = env_path / "bin" / name
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
    (env_path / "lib").mkdir()
    (env_path / "lib/librmm.so").touch()
    source = base / "third_party/SparseSpec"
    (source / ".git").mkdir(parents=True)
    (source / "3rdparty/raft").mkdir(parents=True)
    (source / "3rdparty/raft/build.sh").touch()
    profile = tmp_path / "conda/etc/profile.d"
    profile.mkdir(parents=True)
    (profile / "conda.sh").write_text('''
conda() { export CONDA_PREFIX="$2"; export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS}"; }
python() {
    if [[ "$1" == -m && "$2" == pip ]]; then
        echo "$* wheel=${VLLM_PRECOMPILED_WHEEL_LOCATION:-unset}" >> "$MOCK_CALLS"
    elif [[ "$1" == - ]]; then
        cat >/dev/null
    fi
}
''')
    bootstrap = tmp_path / "bootstrap.sh"
    bootstrap.write_text('''
module() { :; }
flock() { :; }
conda() { echo "$MOCK_CONDA_ROOT"; }
git() {
    if [[ "$3" == rev-parse ]]; then echo 5c9616c9af109ecec0fdf193221d3f5be6f05922; fi
}
''')
    calls = tmp_path / "calls"
    env = {**os.environ, "BASH_ENV": str(bootstrap), "SSRL_BASE": str(base),
           "MOCK_CONDA_ROOT": str(tmp_path / "conda"), "MOCK_CALLS": str(calls)}
    env.pop("NVCC_PREPEND_FLAGS", None)
    script = Path(__file__).parents[1] / "scripts/prepare_inference.sh"
    for _ in range(2):
        result = subprocess.run(["bash", "-u", str(script)], env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    operations = calls.read_text().splitlines()
    downloads = [line for line in operations if "pip download" in line]
    installs = [line for line in operations if "pip install" in line]
    assert len(downloads) == len(installs) == 1
    assert "vllm-0.11.0" in downloads[0] and "#sha256=" in downloads[0]
    assert f"wheel={base}/.cache/vllm/vllm-0.11.0" in installs[0]
