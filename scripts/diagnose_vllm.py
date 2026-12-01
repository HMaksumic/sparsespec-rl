#!/usr/bin/env python3
"""Startup-probe helper used by the single inference validation suite.

The direct CLI delegates correctness checks to inference_tools.py validate for
compatibility with already submitted diagnostic jobs.
"""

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
    """Run one crash-prone probe; return its status while keeping the coordinator alive."""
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


def startup_diagnostics(model):
    """Collect environment and independent startup probes, without loading a rollout engine.

    The validator uses this as an internal stage. Success here proves only startup
    prerequisites; the separate model-generation/weight checks must still pass.
    """
    print("Python:", sys.executable, sys.version, flush=True)
    print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH"), flush=True)
    print("address-space limit:", resource.getrlimit(resource.RLIMIT_AS), flush=True)
    print("VLLM_USE_V1:", os.environ.get("VLLM_USE_V1", "default"), flush=True)
    print("VLLM_ALLOW_INSECURE_SERIALIZATION:",
          os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION", "adapter enables for local callbacks"), flush=True)
    for package in ("torch", "vllm", "transformers", "flashinfer-python"):
        try:
            dist = importlib.metadata.distribution(package)
            print(package, dist.version, dist.read_text("direct_url.json"), flush=True)
        except importlib.metadata.PackageNotFoundError:
            print(package, "not installed", flush=True)
    # Locate and inspect libraries before importing them: an ABI mismatch can abort
    # the interpreter before Python can produce an ordinary exception traceback.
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
    # Separate processes distinguish driver, extension import, Python entry-point,
    # and metadata failures. Continue collecting evidence after a failed probe.
    probes = [
        ("package consistency", [sys.executable, "-m", "pip", "check"]),
        ("Torch/CUDA", python + ["import torch; print(torch.__file__, torch.__version__, torch.version.cuda, 'ABI', torch._C._GLIBCXX_USE_CXX11_ABI); print(torch.cuda.get_device_name()); print(torch.ones(1, device='cuda')); torch.cuda.synchronize()"]),
        ("native extension", python + [native]),
        ("LLM import", python + ["from vllm import LLM; print(LLM.__module__)"]),
        ("HF weight schema", python + ["import sys; from sparsespec_rl.inference.weights import weight_schema; schema, tied = weight_schema(sys.argv[1]); print(len(schema), tied)", model]),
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

    return {"passed": all(result["exit_code"] == 0 for result in results),
            "scope": "startup_only", "stages": results}


def main():
    """Support internal probe-only use and older queued diagnostic command lines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--startup-only", action="store_true")
    args = parser.parse_args()
    report = startup_diagnostics(args.model)
    if report["passed"] and not args.startup_only:
        # One shared correctness implementation, including legacy diagnostic jobs.
        directory = args.out.with_suffix(".validation")
        print("Stage: canonical vLLM validation", flush=True)
        code = run([sys.executable, "-u", "-X", "faulthandler",
                    str(Path(__file__).with_name("inference_tools.py")), "validate",
                    "--modes", "vllm", "--skip-startup-probes",
                    "--model", args.model, "--out", str(directory)], timeout=1500)
        summary = directory / "summary.json"
        report["stages"].append({"stage": "validation", "exit_code": code})
        report["validation_report"] = str(summary)
        report["scope"] = "selected_backends"
        # A successful subprocess exit alone is insufficient; require its canonical
        # correctness report before this compatibility wrapper can claim a pass.
        report["passed"] = code == 0 and summary.exists() and json.loads(summary.read_text()).get("passed") is True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
