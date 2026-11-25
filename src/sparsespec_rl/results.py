"""Run metadata and result writing. Every benchmark output should go through
:func:`write_json` so it carries its config, git commit, seed, hardware and checkpoint."""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import socket
import subprocess
from pathlib import Path
from typing import Any, Mapping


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
    return {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "git": git_info(),
        "seed": seed,
        "checkpoint_id": checkpoint_id,
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        # Set by scripts/prime/setup.sh via env.sh. On Engaging they stay None, which is
        # how rented-box and Slurm results are told apart. Never mix the two in one plot.
        "provider": os.environ.get("SSRL_PROVIDER"),
        "instance_type": os.environ.get("SSRL_INSTANCE_TYPE"),
        "sparsespec_commit": os.environ.get("SSRL_SPARSESPEC_COMMIT"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpus": gpu_info(),
        "config": dict(config),
    }


def write_json(path: str | Path, payload: Mapping[str, Any], meta: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": dict(meta), **payload}, indent=2, default=str) + "\n")
    return path
