#!/usr/bin/env python3
"""Isolate native startup failures, then run the full vLLM smoke in one allocation."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
from pathlib import Path


def run(command, *, timeout=120):
    # A native abort must not kill this diagnostic or suppress the other probes.
    process = subprocess.Popen(command, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        print("Timed out:", command, flush=True)
        return 124


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print("Python:", sys.executable, sys.version, flush=True)
    print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH"), flush=True)
    print("address-space limit:", resource.getrlimit(resource.RLIMIT_AS), flush=True)
    print("VLLM_USE_V1:", os.environ.get("VLLM_USE_V1", "default"), flush=True)
    for package in ("torch", "vllm", "transformers", "flashinfer-python"):
        try:
            dist = importlib.metadata.distribution(package)
            print(package, dist.version, dist.read_text("direct_url.json"), flush=True)
        except importlib.metadata.PackageNotFoundError:
            print(package, "not installed", flush=True)
    spec = importlib.util.find_spec("vllm")
    if spec and spec.origin:
        root = Path(spec.origin).parent
        print("vLLM path:", root, flush=True)
        stamp = root.parent / ".ssrl-vllm-wheel"
        print("Pinned wheel:", stamp.read_text().strip() if stamp.exists() else "unknown", flush=True)
        for library in sorted(root.glob("_C*.so")):
            with library.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            print("Native library:", library, "SHA256:", digest, flush=True)
            if shutil.which("ldd"):
                run(["ldd", str(library)])

    python = [sys.executable, "-u", "-X", "faulthandler", "-c"]
    native = "import torch; import vllm._C; print('native extension imported')"
    probes = [
        ("package consistency", [sys.executable, "-m", "pip", "check"]),
        ("Torch/CUDA", python + ["import torch; print(torch.__file__, torch.__version__, torch.version.cuda, 'ABI', torch._C._GLIBCXX_USE_CXX11_ABI); print(torch.cuda.get_device_name()); print(torch.ones(1, device='cuda')); torch.cuda.synchronize()"]),
        ("native extension", python + [native]),
        ("LLM import", python + ["from vllm import LLM; print(LLM.__module__)"]),
        ("HF weight schema", python + ["import sys; from sparsespec_rl.inference.weights import weight_schema; schema, tied = weight_schema(sys.argv[1]); print(len(schema), tied)", args.model]),
    ]
    results = []
    for stage, command in probes:
        print("Stage:", stage, flush=True)
        code = run(command)
        results.append({"stage": stage, "exit_code": code})
        print("Stage result:", results[-1], flush=True)
        if stage == "native extension" and code and shutil.which("gdb"):
            print("Stage: native backtrace (gdb)", flush=True)
            run(["gdb", "--batch", "-ex", "run", "-ex", "thread apply all bt 20", "--args", *python, native])

    smoke = args.out.with_suffix(".smoke.json")
    if all(result["exit_code"] == 0 for result in results):
        print("Stage: full generation and weight-loading smoke", flush=True)
        code = run([sys.executable, "-u", "-X", "faulthandler",
                    str(Path(__file__).with_name("smoke_inference.py")), "--mode", "vllm",
                    "--model", args.model, "--out", str(smoke)], timeout=900)
        results.append({"stage": "full smoke", "exit_code": code})
    passed = len(results) == len(probes) + 1 and all(r["exit_code"] == 0 for r in results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"passed": passed, "stages": results, "smoke_report": str(smoke)}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
