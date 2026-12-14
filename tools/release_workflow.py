"""Run the CPU release checks, archive replay, and opt-in native workflows."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib import metadata, util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.download_model import model_ready
from tools.verify_release import checksum

RUNNER = "scripts/engaging/runner.py"
THROUGHPUT_PLANS = ("opt_final", "opt_confirm", "opt_8b", "opt_8b_confirm")
COST_FIT_PLANS = ("opt_ablation", "opt_system")
PAPER_PLANS = (*THROUGHPUT_PLANS, *COST_FIT_PLANS, "mech_probe", "exact_b1")
QWEN = "Qwen/Qwen3-1.7B"
QWEN_8B = "Qwen/Qwen3-8B"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def execute(command, *, env=None, capture=False):
    command = [str(arg) for arg in command]
    if not capture:
        print("+", shlex.join(command), flush=True)
    return subprocess.run(command, cwd=ROOT, env=env, capture_output=capture, text=True, check=True).stdout


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def environment():
    if os.environ.get("SLURM_JOB_ID"):
        return "allocation"
    if shutil.which("sbatch"):
        return "slurm-login"
    return "standalone"


def dependencies(names, installation):
    missing = [name for name in names if util.find_spec(name) is None]
    require(not missing, f"Missing {', '.join(missing)}. {installation}")


def run_check(out):
    dependencies(("pytest", "torch", "transformers", "matplotlib"), "Install the README CPU extras.")
    execute([sys.executable, "-m", "pip", "check"])
    scripts = execute(["git", "ls-files", "--", "*.sh", "*.sbatch"], capture=True).splitlines()
    for script in scripts:
        execute(["bash", "-n", script])
    execute([sys.executable, "tools/verify_release.py", "--out", out / "archive"])
    execute([sys.executable, "-m", "pytest"])


def paper_description(args, out, location):
    from scripts.engaging.runner import PLANS
    print(f"Fresh paper execution plan ({location})", flush=True)
    print("Each allocation needs one H200 SXM (141 GB VRAM), 200 GiB host RAM, and 16 CPU cores.")
    print("Submit from a Slurm login node, or run directly on a provisioned H200 with these resources.")
    print("Uses the pinned SparseSpec/FlashInfer environment in env.sh and the DAPO-Math-17k fixture.")
    print(f"Models: {args.model or QWEN}, {args.model_8b or QWEN_8B}.")
    print("Configuration: the plan constructors in scripts/engaging/runner.py and the Engaging lock file.")
    print("Fresh jobs reserve 1 hour for runner smoke and 90 minutes per sweep chunk. Each sweep")
    print("starts one job and may chain up to 12 continuations, with bounded bad-node retries.")
    print("Steps per job run on the same GPU where possible. Each plan retains per-cell raw logs.")
    print("Output directory:", out)
    for plan in ("smoke", *PAPER_PLANS):
        print(f"  {plan}: {len(PLANS[plan]())} cells -> {out / plan}")
    print("The independent Hugging Face reference and long GRPO training history have separate recipes.",
          flush=True)


def preparation_env():
    require((ROOT / "env.sh").is_file(),
            "Missing Engaging env.sh. Follow the paper environment setup in docs/reproducibility.md.")
    # Read the prepared environment without changing this process or printing its variables.
    result = subprocess.run(["bash", "-ec", "source scripts/engaging/lib.sh; ssrl_env >/dev/null; env -0"],
                            cwd=ROOT, env={**os.environ, "SLURM_SUBMIT_DIR": str(ROOT)},
                            capture_output=True, check=True)
    return dict(entry.split("=", 1) for entry in os.fsdecode(result.stdout).split("\0") if entry)


def validate_local_model(path):
    require(model_ready(path), f"Incomplete local checkpoint at {path}. Fetch the weights with the documented setup.")


def snapshot_details(model):
    path = Path(model)
    if not path.is_dir():
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(model, local_files_only=True))
    validate_local_model(path)
    revision = path.name if path.parent.name == "snapshots" else None
    download_metadata = path / ".cache/huggingface/download/config.json.metadata"
    if revision is None and download_metadata.is_file():
        revision = download_metadata.read_text(encoding="utf-8").partition("\n")[0].strip() or None
    return dict(identifier=model, config_sha256=checksum(path / "config.json"), hub_snapshot=revision)


def prepare_paper_inputs(model, model_8b, data, out):
    """Invoked in the prepared dataset/model environment."""
    from scripts.engaging.ssrl_run import dapo_prompts

    models = [snapshot_details(identifier) for identifier in (model, model_8b)]
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines() if line.strip()]
    answers = {row["id"]: row["ground_truth"] for row in rows}
    ground_truth = []
    for seed in (0, 1):
        prompts, ids = dapo_prompts(model, 64, 1, seed, str(data))
        ground_truth.extend(dict(seed=seed, id=problem, ground_truth=answers[problem], content=prompt)
                            for prompt, problem in zip(prompts, ids))
    dump(out / "ground-truth.json", ground_truth)
    packages = {}
    for name in ("torch", "transformers", "datasets", "flashinfer-python"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    dump(out / "inputs.json", dict(models=models, dataset="BytedTsinghua-SIA/DAPO-Math-17k",
                                  dataset_sha256=checksum(data), packages=packages,
                                  sparsespec_revision=os.environ.get("SSRL_SPARSESPEC_COMMIT")))


def paper_results(out, report):
    from scripts.engaging.runner import PLANS

    require((out / "ground-truth.json").is_file(), f"{out} does not contain prepared paper inputs")
    summary = {}
    for plan in PAPER_PLANS:
        path = out / plan / "summary.json"
        results = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        expected = len(PLANS[plan]())
        complete = (results.get("plan") == plan and results.get("done") == results.get("n_cells") == expected
                    and all(results.get(key) == 0 for key in ("failed", "pending", "running"))
                    and "halted" in results and not results["halted"])
        summary[plan] = dict(complete=complete, source=str(path.relative_to(out)), expected_cells=expected,
                             **{key: results.get(key) for key in
                                ("plan", "done", "n_cells", "failed", "pending", "running", "halted")})
    dump(report / "plan-status.json", summary)
    require(all(entry["complete"] for entry in summary.values()),
            f"Paper jobs are incomplete or failed. See {report / 'plan-status.json'} and per-plan logs.")
    dependencies(("matplotlib",), "Install the README reports extra to render fresh results.")
    for plan in THROUGHPUT_PLANS:
        execute([sys.executable, "scripts/analyze_opt.py", out / plan, "--json", report / f"{plan}.json"])
    execute([sys.executable, "scripts/make_report.py", "--out", report / "rollouts",
             "--runs", out / "opt_final", "--gt", out / "ground-truth.json"])
    execute([sys.executable, "scripts/make_report.py", "--out", report / "early-cost-fit",
             "--runs", *(out / plan for plan in COST_FIT_PLANS), "--dense-runs", out / "opt_final",
             "--gt", out / "ground-truth.json"])
    execute([sys.executable, "scripts/analyze_kernels.py",
             *(out / "mech_probe" / "cells" / f"kern_{arm}" for arm in ("base", "s2", "s4", "s7", "dense")),
             "--json", report / "kernel-costs.json"])
    # Bit identity is a diagnostic. A mismatch is written to the diagnostic JSON
    # even when it returns 1, as it does for the original archived experiment.
    diagnostic = report / "exactness.json"
    result = subprocess.run([sys.executable, "scripts/exactness.py", str(out / "exact_b1"),
                             "--report", str(diagnostic)], cwd=ROOT)
    require(result.returncode in (0, 1) and diagnostic.is_file(), "Greedy correctness diagnostic failed to run")
    dump(report / "diagnostics.json", {"exactness_exit": result.returncode, "exactness": "exactness.json"})


def native_prefix(location):
    return ["srun"] if location == "allocation" and not os.environ.get("SLURM_STEP_ID") else []


def run_paper(args, out, location, record):
    env = preparation_env()
    if args.account:
        env["SSRL_SBATCH_ACCOUNT"] = args.account
    env["SSRL_PAPER_MODEL"] = args.model or QWEN
    env["SSRL_PAPER_MODEL_8B"] = args.model_8b or QWEN_8B
    env["SSRL_PROMPT_TOKENIZER"] = env["SSRL_PAPER_MODEL"]
    data = Path(env.get("SSRL_DAPO_FILE") or Path(env["SSRL_SCRATCH"]) / "data/dapo_math17k_unique.jsonl")
    require(data.is_file(), f"Missing DAPO fixture at {data}. Run the documented paper setup.")
    python = shutil.which("python", path=env["PATH"])
    require(python, "Python is missing in the Engaging environment")
    execute([python, "-c", "from pathlib import Path; import sys; "
             "from tools.release_workflow import prepare_paper_inputs; "
             "prepare_paper_inputs(sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))",
             env["SSRL_PAPER_MODEL"], env["SSRL_PAPER_MODEL_8B"], data, out], env=env)
    if args.submit:
        commands = {}
        for plan in ("smoke", *PAPER_PLANS):
            command = ["bash", "scripts/engaging/submit.sh", plan, "--parallel", "1", "--out", out / plan,
                       "--id", out.name[-24:]]
            if args.partition:
                command += ["--partition", args.partition]
            if plan != "smoke":
                command += ["--after", commands["smoke"][0]]
            submitted = execute(command, env=env, capture=True)
            print(submitted, end="")
            job_ids = [line.split(": ", 1)[1].split()[0] for line in submitted.splitlines()
                       if line.startswith((f"submitted {plan} chunk: ", "submitted smoke: "))]
            require(job_ids, f"Slurm did not report a job ID for {plan}")
            commands[plan] = job_ids
            record["jobs"] = commands
            dump(out / "run.json", record)
        print(f"Jobs submitted. To check completion and generate results, run bash reproduce.sh paper-status --out {shlex.quote(str(out))}")
        return "submitted"

    prefix = native_prefix(location)
    execute([*prefix, python, "scripts/preflight.py", "--require-sxm", "--out", out / "environment"], env=env)
    for plan in ("smoke", *PAPER_PLANS):
        execute([python, RUNNER, "check", "--plan", plan], env=env)
        execute([*prefix, python, RUNNER, "run", "--plan", plan, "--out", out / plan], env=env)
        if plan == "smoke":
            execute([python, RUNNER, "mark-smoke-passed", "--out", out / plan], env=env)
    analysis = out / "analysis"
    analysis.mkdir()
    paper_results(out, analysis)
    return "completed"


def run_smoke(args, out, location, record):
    base = Path(os.environ.get("SSRL_BASE", ROOT))
    model = Path(args.model or base / "models/Qwen3-1.7B").resolve()
    validate_local_model(model)
    record["model"] = snapshot_details(str(model))
    dump(out / "run.json", record)
    grpo = args.mode == "grpo-smoke"
    command = ["scripts/grpo_smoke.py", "--backend", "fixed", "--score-share", "7", "--score-share-own-first", "2"] if grpo else [
        "scripts/inference_tools.py", "validate", "--modes", "sparsespec_fixed", "--batch-size", "1",
        "--samples", "1", "--max-new-tokens", "32"]
    flags = command[1:] if grpo else command[2:]
    common = ["--model", str(model), "--out", str(out / "native")]
    if args.submit:
        require((base / ".conda-sparsespec/bin/python").is_file(),
                "Missing prepared native environment. Run bash scripts/prepare_inference.sh setup first.")
        options = ["--wait", "--parsable", f"--gpus={args.gpu}:1", f"--output={out}/slurm-%j.out",
                   f"--error={out}/slurm-%j.err", "--time=00:30:00", "--mem=64G"]
        for key in ("account", "partition"):
            if value := getattr(args, key):
                options.append(f"--{key}={value}")
        (ROOT / "logs").mkdir(exist_ok=True)
        try:
            job = execute(["sbatch", *options, "slurm/inference.sbatch", "grpo_smoke" if grpo else "validate",
                           *flags, *common], capture=True, env={**os.environ, "SSRL_BASE": str(base)})
        except subprocess.CalledProcessError as error:
            record["slurm_submission_output"] = (error.stdout or "").strip()
            raise ValueError(f"Slurm smoke failed. Inspect {out}/slurm-*.err. {(error.stderr or '').strip()}") from error
        record["slurm_submission_output"] = job.strip()
    else:
        dependencies(("torch", "transformers", "serve"), "Activate the prepared SparseSpec CUDA environment.")
        prefix = native_prefix(location)
        try:
            probe = execute([*prefix, sys.executable, "scripts/gpu_readiness.py", "--probe"], capture=True)
        except subprocess.CalledProcessError as error:
            (out / "cuda-readiness.log").write_text((error.stdout or "") + (error.stderr or ""), encoding="utf-8")
            raise ValueError("CUDA execution failed. Inspect cuda-readiness.log in the run directory.") from error
        (out / "cuda-readiness.log").write_text(probe, encoding="utf-8")
        record["cuda"] = json.loads(next(line.split("=", 1)[1] for line in probe.splitlines()
                                         if line.startswith("GPU_READY_JSON=")))
        require(int(record["cuda"]["arch"].split(".")[0]) >= 8 and record["cuda"]["total_bytes"] >= 40 * 2**30,
                "Native smoke requires a BF16-capable GPU with at least 40 GiB; the reference GPUs are H200 and L40S.")
        execute([*prefix, sys.executable, *command, *common])
    require(json.loads((out / "native/summary.json").read_text(encoding="utf-8"))["passed"],
            "Native smoke summary did not record a pass")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="Start with check, figures, or paper --dry-run. "
                                            "Use paper-status to collect completed paper runs.")
    parser.add_argument("mode", choices=("check", "figures", "smoke", "paper", "grpo-smoke", "paper-status"))
    parser.add_argument("--out", type=Path, help="new run directory; existing paper directory for paper-status")
    parser.add_argument("--model", help="prepared Qwen3-1.7B model path or cached ID (paper only)")
    parser.add_argument("--model-8b", help="optional prepared Qwen3-8B path or cached ID for paper")
    parser.add_argument("--dry-run", action="store_true", help="display the paper plan without writing or submitting")
    parser.add_argument("--yes", action="store_true", help="confirm GPU resource use")
    parser.add_argument("--submit", action="store_true", help="submit Slurm jobs from a login node")
    parser.add_argument("--account", help="Slurm billing account (required when submitting paper jobs)")
    parser.add_argument("--partition", help="override the site Slurm partition")
    parser.add_argument("--gpu", choices=("h200", "l40s"), default="h200", help="GPU for submitted smoke tests")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    default = ROOT / "results/scratch/reproduction" / f"{args.mode}-{stamp}-{os.getpid()}"
    location = environment()
    if args.mode == "paper-status" and args.out is None:
        parser.error("paper-status requires --out pointing to the paper run directory")
    destination = (args.out or default).resolve()
    if args.dry_run:
        if args.mode != "paper":
            parser.error("--dry-run is only available for paper")
        paper_description(args, destination, location)
        return 0
    gpu_mode = args.mode in ("smoke", "grpo-smoke", "paper")
    if args.submit and (not gpu_mode or location != "slurm-login"):
        parser.error("--submit requires a GPU workflow on a Slurm login node")
    if gpu_mode and location == "slurm-login" and not args.submit:
        parser.error("GPU execution on a Slurm login node requires --submit --yes or an existing GPU allocation")
    if (args.submit or args.mode == "paper") and not args.yes:
        parser.error("GPU resource use requires --yes. For paper, inspect paper --dry-run first.")
    if args.mode == "paper" and args.submit and not args.account:
        parser.error("paper --submit requires your Slurm --account")
    out = destination / f"analysis-{stamp}-{os.getpid()}" if args.mode == "paper-status" else destination
    record = None
    try:
        if args.mode == "paper-status":
            require(destination.is_dir(), f"No paper run directory at {destination}")
        out.mkdir(parents=True)
        record = dict(mode=args.mode, status="running", execution=location,
                      git_commit=execute(["git", "rev-parse", "HEAD"], capture=True).strip(),
                      slurm_job_id=os.environ.get("SLURM_JOB_ID"), started_utc=stamp)
        dump(out / "run.json", record)
        status = "completed"
        if args.mode == "check":
            run_check(out)
        elif args.mode == "figures":
            dependencies(("matplotlib",), "Install the README reports extra.")
            execute([sys.executable, "tools/verify_release.py", "--out", out / "archive", "--figures"])
        elif args.mode == "paper":
            paper_description(args, out, location)
            status = run_paper(args, out, location, record)
        elif args.mode == "paper-status":
            paper_results(destination, out)
        else:
            run_smoke(args, out, location, record)
        record["status"] = status
        dump(out / "run.json", record)
        print(f"{args.mode}: {status}. Outputs: {out}")
        return 0
    except (OSError, ValueError, KeyError, StopIteration, subprocess.SubprocessError) as error:
        if record is not None:
            record.update(status="failed", error=str(error))
            dump(out / "run.json", record)
        detail = getattr(error, "stderr", None)
        print(f"{args.mode} failed: {error}. Outputs: {out}", file=sys.stderr)
        if detail:
            print(detail.strip(), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
