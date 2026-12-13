"""Run metadata and result writing. Every benchmark output should go through
:func:`write_json` so it carries its config, git commit, seed, hardware and checkpoint."""

from __future__ import annotations

import datetime as _dt
import json
from numbers import Integral, Real
import os
import platform
import socket
import subprocess
from pathlib import Path
from typing import Any, Mapping


def json_compatible(value: Any) -> Any:
    """Normalize native numeric metrics without turning numbers into strings.

    NumPy is optional: its scalars/arrays are converted through their public
    item/tolist methods. Unknown objects still fail, and nonfinite floats remain
    subject to the writer's allow_nan=False check.
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    if isinstance(value, Mapping):
        return {json_compatible(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if type(value).__module__.split('.')[0] == 'numpy':
        return json_compatible(value.tolist())
    raise TypeError(f'Unsupported JSON metric type: {type(value).__name__}')


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_info(repo: str | Path | None = None) -> dict[str, Any]:
    base = ["git", "-C", str(repo or Path(__file__).resolve().parent)]
    commit = _run(base + ["rev-parse", "HEAD"])
    status = _run(base + ["status", "--porcelain", "--untracked-files=no"])
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def gpu_info() -> list[dict[str, str]]:
    out = _run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm", "--format=csv,noheader"]
    )
    if not out:
        return []
    keys = ["name", "driver", "memory_total", "max_sm_clock"]
    return [dict(zip(keys, (v.strip() for v in line.split(",")))) for line in out.splitlines()]


def run_metadata(*, seed: int | None, checkpoint_id: str | None, config: Mapping[str, Any]) -> dict[str, Any]:
    gpus = gpu_info()
    return {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "git": git_info(),
        "seed": seed,
        "checkpoint_id": checkpoint_id,
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        # SSRL_* are exported by env.sh (written by scripts/{engaging,prime}/setup.sh).
        # Never mix providers or GPU types in one plot.
        "provider": os.environ.get("SSRL_PROVIDER"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "slurm_node": os.environ.get("SLURMD_NODENAME"),
        "instance_type": os.environ.get("SSRL_INSTANCE_TYPE"),
        "sparsespec_commit": os.environ.get("SSRL_SPARSESPEC_COMMIT"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpus": gpus,
        "gpu_type": gpus[0]["name"] if gpus else None,
        "config": dict(config),
    }


def write_json(path: str | Path, payload: Mapping[str, Any], meta: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": dict(meta), **payload}, indent=2, default=str) + "\n")
    return path
