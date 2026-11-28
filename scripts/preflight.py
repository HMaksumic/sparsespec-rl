#!/usr/bin/env python3
"""Check that a GPU box is fit for benchmarking, and record its environment.

Run it at the start of every session on a new instance (setup.sh runs it once):

    python scripts/preflight.py --require-sxm

Hard checks (non-zero exit on failure):
  * an NVIDIA GPU is visible (and, with --require-sxm, it is an H200 or H100 SXM part);
  * torch sees it with compute capability 9.0;
  * measured device-memory bandwidth is plausible for that GPU. Decoding is
    memory-bound, so a PCIe part, a throttled card or a noisy neighbour shows up here
    before it silently skews a comparison.
Soft checks (warnings): other processes on the GPU, unstable timings, missing nvcc.

Writes results/env/preflight-<host>-<time>.json: GPU, driver, clocks, bandwidth, matmul
throughput, package versions, SparseSpec and repo commits, and pip freeze.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparsespec_rl.results import run_metadata, write_json  # noqa: E402

# Not NVL: "NVIDIA H200 NVL" (PCIe, 600 W) measured ~562 bf16 TFLOP/s vs ~730 on the SXM
# "NVIDIA H200" (node4010/node5105 vs node4601/node4900, 2026-11-26): mixing them skews throughput.
SXM_PATTERN = r"^(?!.*\bNVL\b).*(H200|H100 80GB HBM3|H100 SXM)"
# Minimum plausible D2D copy bandwidth (TB/s, read+write). Peaks: H200 4.8, H100 SXM 3.35,
# H100 PCIe 2.0. A large copy typically reaches ~80-90% of peak.
MIN_BANDWIDTH_TB_S = {"H200": 3.4, "H100": 2.4}


def sh(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def nvidia_smi() -> tuple[list[dict], list[str]]:
    fields = [
        "index", "name", "driver_version", "memory.total", "clocks.sm", "clocks.max.sm",
        "clocks.mem", "power.limit", "temperature.gpu", "persistence_mode", "pcie.link.gen.current",
    ]
    out = sh(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"])
    gpus = [dict(zip(fields, (v.strip() for v in line.split(",")))) for line in (out or "").splitlines()]
    apps = sh(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
    return gpus, [a for a in (apps or "").splitlines() if a.strip()]


def measure(torch, trials: int, gib: float) -> dict:
    """Device-to-device copy bandwidth (read + write bytes) and bf16 matmul throughput."""
    dev = torch.device("cuda:0")
    n = int(gib * 2**30) // 2
    x = torch.empty(n, dtype=torch.bfloat16, device=dev)
    y = torch.empty_like(x)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def timed(fn, reps: int) -> float:
        fn()
        torch.cuda.synchronize()
        start.record()
        for _ in range(reps):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / 1e3 / reps

    bw = [2 * x.numel() * x.element_size() / timed(lambda: y.copy_(x), 20) / 1e12 for _ in range(trials)]
    del x, y
    m = 8192
    a = torch.randn(m, m, dtype=torch.bfloat16, device=dev)
    b = torch.randn(m, m, dtype=torch.bfloat16, device=dev)
    tf = [2 * m**3 / timed(lambda: a @ b, 10) / 1e12 for _ in range(trials)]
    return {
        "copy_bandwidth_tb_s": {"median": statistics.median(bw), "min": min(bw), "max": max(bw), "trials": bw},
        "bf16_matmul_tflops": {"median": statistics.median(tf), "min": min(tf), "max": max(tf), "trials": tf},
    }


def versions() -> dict:
    out: dict = {"python": sys.version.split()[0]}
    for mod in ("torch", "flashinfer", "vllm", "transformers", "triton"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception as e:  # import errors are themselves useful to record
            out[mod] = f"unavailable ({type(e).__name__})"
    try:
        import torch

        out["torch_cuda"] = torch.version.cuda
    except Exception:
        pass
    nvcc = sh(["nvcc", "--version"])
    out["nvcc"] = nvcc.splitlines()[-1] if nvcc else None
    ss_dir = os.environ.get("SSRL_SPARSESPEC_DIR")
    if ss_dir:
        out["sparsespec_commit"] = sh(["git", "-C", ss_dir, "rev-parse", "HEAD"])
        out["sparsespec_dirty"] = bool(sh(["git", "-C", ss_dir, "status", "--porcelain", "--untracked-files=no"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--require-sxm", action="store_true", help=f"fail unless the GPU name matches /{SXM_PATTERN}/ (H200 or H100 SXM)")
    ap.add_argument("--gpu-pattern", default=SXM_PATTERN)
    ap.add_argument("--min-bandwidth-tb-s", type=float, default=None, help="default: per GPU, see MIN_BANDWIDTH_TB_S")
    ap.add_argument("--max-spread", type=float, default=0.05, help="warn if (max-min)/median across trials exceeds this")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--copy-gib", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "env")
    ap.add_argument("--no-freeze", action="store_true")
    args = ap.parse_args()

    fails: list[str] = []
    warns: list[str] = []
    report: dict = {}

    gpus, apps = nvidia_smi()
    report["gpus"], report["other_gpu_processes"] = gpus, apps
    if not gpus:
        fails.append("no NVIDIA GPU visible (nvidia-smi missing or failed)")
    else:
        name = gpus[0]["name"]
        if len({g["name"] for g in gpus}) > 1:
            warns.append("mixed GPU models on this box")
        if args.require_sxm and not re.search(args.gpu_pattern, name):
            fails.append(f"GPU '{name}' does not match /{args.gpu_pattern}/ (need H200 or H100 SXM for matched results)")
    if apps:
        warns.append(f"{len(apps)} other process(es) on the GPU: timings will be skewed")
    if not shutil.which("nvcc"):
        warns.append("nvcc not on PATH (FlashInfer JIT needs it)")

    try:
        import torch
    except ImportError:
        torch = None
        fails.append("torch not importable")
    if torch is not None:
        if not torch.cuda.is_available():
            fails.append("torch.cuda.is_available() is False")
        else:
            cap = torch.cuda.get_device_capability(0)
            report["compute_capability"] = list(cap)
            if cap != (9, 0):
                fails.append(f"compute capability {cap}, expected (9, 0) for H100 (TORCH_CUDA_ARCH_LIST=9.0a)")
            m = measure(torch, args.trials, args.copy_gib)
            report["measured"] = m
            bw = m["copy_bandwidth_tb_s"]
            gpu_name = gpus[0]["name"] if gpus else ""
            floor = args.min_bandwidth_tb_s
            if floor is None:
                floor = next((v for key, v in MIN_BANDWIDTH_TB_S.items() if key in gpu_name), 2.4)
            report["min_bandwidth_tb_s"] = floor
            if bw["median"] < floor:
                fails.append(
                    f"copy bandwidth {bw['median']:.2f} TB/s < {floor} TB/s for {gpu_name}: "
                    "wrong part, throttled, or shared"
                )
            for key in ("copy_bandwidth_tb_s", "bf16_matmul_tflops"):
                s = m[key]
                spread = (s["max"] - s["min"]) / s["median"]
                if spread > args.max_spread:
                    warns.append(f"{key} varies {spread:.0%} across trials: noisy machine")

    report["versions"] = versions()
    if not args.no_freeze:
        freeze = sh([sys.executable, "-m", "pip", "freeze"])
        report["pip_freeze"] = freeze.splitlines() if freeze else None
    report["checks"] = {"failures": fails, "warnings": warns, "passed": not fails}

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = write_json(
        args.out / f"preflight-{socket.gethostname()}-{stamp}.json",
        report,
        run_metadata(seed=None, checkpoint_id=None, config={k: str(v) for k, v in vars(args).items()}),
    )

    if gpus:
        print(f"GPU: {gpus[0]['name']}  driver {gpus[0]['driver_version']}  x{len(gpus)}")
    if "measured" in report:
        m = report["measured"]
        print(f"copy bandwidth: {m['copy_bandwidth_tb_s']['median']:.2f} TB/s   "
              f"bf16 matmul: {m['bf16_matmul_tflops']['median']:.0f} TFLOP/s")
    for w in warns:
        print(f"WARNING: {w}")
    for f in fails:
        print(f"FAIL: {f}")
    print(f"{'PASSED' if not fails else 'FAILED'}  ->  {path}")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
