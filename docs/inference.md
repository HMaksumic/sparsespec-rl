# Fixed SparseSpec and vLLM inference

Single GPU, BF16 Qwen3-1.7B, one engine per process. Models/graphs/KV allocations persist across calls; each batch has fresh requests. SparseSpec uses its native scheduler. Controller integration and log probabilities are not implemented here.

All inference code lives together, with the public import unchanged:

```text
src/sparsespec_rl/inference/
  __init__.py
  backend.py
  sparsespec.py
  vllm.py
  weights.py
```

```python
from sparsespec_rl.inference import create_inference_backend

inference_backend = create_inference_backend("sparsespec_fixed", model_path)
# Or "vllm". Tokenize with the same Qwen chat template for both engines.
batch = inference_backend.generate(
    {"prompt-a": prompt_a_tokens, "prompt-b": prompt_b_tokens},
    num_samples=4, max_new_tokens=128, temperature=0.6,
)
tokens = batch.outputs["prompt-a"][0].completion_token_ids
reason = batch.outputs["prompt-a"][0].finish_reason  # eos or length
print(len(tokens), batch.metrics)
inference_backend.load_weights(training_model.state_dict())
# Also accepts a local HF safetensors directory (including sharded checkpoints),
# a safetensors file, or a torch.save(state_dict) file. Use canonical HF keys.
inference_backend.close()
```

EOS is retained; no padding/masks, log probabilities, or policy versions are returned. The caller owns masks, versions, TorchRL, and weight delivery. The map preserves caller keys and sample order, even when requests finish out of order. Greedy `num_samples>1` returns repeated greedy responses. `seed=None` advances RNG state; set a seed explicitly for repeatable calls within an engine. Cross-engine sampled strings need not match.

Full weights are validated before installation. SparseSpec merges Q/K/V and gate/up projections and copies in place; vLLM uses its native `apply_model`/`load_weights` path. Loading cannot overlap generation. A partial application failure blocks generation until a complete successful reload. Use one process per engine: upstream SparseSpec has global CUDA metadata, and `close()` cannot tear down every upstream global allocation. Exit the worker to release those allocations or switch engines.

Config keywords: both engines `max_model_len=4096`; SparseSpec `budget_ratio=0.05`, `spec_stride=6`, `max_batch_size=32`, `max_mem_per_rank=8` (GiB), `cuda_graph=True`, `async_cpu=False`; vLLM `gpu_memory_utilization=0.25`, `enforce_eager=False`. SparseSpec reserves speculative headroom inside the context limit. These are bring-up defaults, not matched benchmark memory budgets. Both engines support only temperature sampling in this API. Unsupported keywords fail rather than silently changing sampling.

Metrics include complete call wall time, committed tokens/s, input/output counts, lengths via tokens, EOS/length counts, sampling config, cold initialization time, peak worker GPU allocation, and local weight-load time. SparseSpec additionally reports native scheduler/acceptance counters and graph coverage; counters reset each call. Per-request latency/TTFT, phase timing, and round traces are not instrumented yet. The first generated batch can include JIT/warmup. These smoke tests establish functionality, not paper speedups.

## Sync from this Mac

The saved ORCD login is `jesusca@orcd-login.mit.edu`, matching the Fog of War workflow. `~/sparsespec-rl` contains the code and, by default, its own environment, native source checkout, and model. This sync does not delete remote files:

```bash
rsync -az --exclude='.git/' --exclude='__pycache__/' --exclude='.pytest_cache/' \
  --exclude='*.egg-info/' --exclude='.venv/' --exclude='results/' --exclude='logs/' \
  --exclude='.conda*/' --exclude='.cache/' --exclude='models/' --exclude='third_party/' \
  /Users/jesuscaraball0/code/school_code/65940/sparsespec-rl/ \
  jesusca@orcd-login.mit.edu:~/sparsespec-rl/
ssh jesusca@orcd-login.mit.edu
```

## Run on the server

This repository is self-contained. On the ORCD login node, one command prepares missing dependencies/model files and submits the GPU test:

```bash
cd ~/sparsespec-rl
unset SSRL_BASE  # Remove a previous override pointing to the old repo, if present.
mode=sparsespec_fixed  # Alternatively: vllm or diagnose_vllm
inference_job_id=$(bash scripts/run_inference.sh "$mode")
echo "$inference_job_id"
```

The command prints its Slurm job ID on stdout and setup progress on stderr. First-time setup can take a while; subsequent calls check readiness and skip completed work. Setup failures prevent submission. CPU/download setup logs append to `logs/inference-setup.log`; GPU logs remain `logs/inference-JOBID.out` and `.err`. To prepare assets without submitting anything, run `bash scripts/prepare_inference.sh`.

Default local assets (all ignored by Git and excluded from code-only rsync):

```text
sparsespec-rl/
  .conda-sparsespec/          Python, pinned PyTorch, CUDA toolkit, compilers, native deps
  third_party/SparseSpec/    pinned source/submodules with our two patches
  models/Qwen3-1.7B/         tokenizer/config and full weights
  .cache/huggingface/        download cache
```

`scripts/prepare_inference.sh` ports the original working environment recipe into this repo. It creates/completes the Conda environment when Python or required CUDA/RMM tools are missing, checks pinned package versions and editable fork paths without importing GPU extensions, installs missing dependencies, and skips completed work. Native vLLM binaries come from the SHA256-verified **0.11.0 x86-64 wheel**, while Python code stays on the pinned fork. Its upstream base is the 0.11.0 tag (`b8b302c`), and the fork changes no C++/CUDA source. The fork's default precompiled installer can fall back to an incompatible current nightly, especially with detached submodule HEADs; an explicit wheel path prevents that. Existing installations without our wheel stamp get this one-time binary replacement at the next setup, without recreating the environment/model. `requirements-inference.txt` keeps the original version constraints. Setup is serialized; the NVIDIA driver and `miniforge` module remain ORCD-provided prerequisites.

`scripts/download_model.py` checks config/tokenizer files and every listed weight shard. A complete local model is used without contacting Hugging Face; an absent or partial model is downloaded/resumed on the login node. A nonempty file check establishes local completeness, not a full checksum verification. Missing models fail explicitly in GPU jobs, which never download them.

GPU-dependent RAFT header installation runs inside the SparseSpec job only when its required installed header is absent; vLLM diagnostics skip that unrelated build. Native JIT/graph warmup remains engine-managed. All setup/launch/build code now lives here; teammates need no sibling repository. Fresh bootstrap and the pinned binary replacement have local CPU/mocked coverage, but still need ORCD verification.

Optional reuse: `SSRL_BASE` changes the asset directory. Existing assets under `~/sparsespec-project` can still be reused with `SSRL_BASE="$HOME/sparsespec-project" bash scripts/run_inference.sh sparsespec_fixed`. The default is this checkout; no path to the old repo is required. Conda environments and native builds contain absolute paths, so do not relocate them by copying their directories.

After initial preparation you may submit `sbatch --parsable --export=ALL slurm/inference.sbatch MODE` directly from the repo root, with `logs/` created first. The wrapper is preferable because it catches missing setup before a GPU queue wait. Always launch new jobs after syncing; existing running jobs are not changed by this local edit.

Each job generates two samples for two prompts, repeats a greedy batch, runs stochastic generation, loads a full snapshot with zeroed final normalization, checks that the changed weights affect tokens, restores the original full weights, and verifies the initial output returns. The model is never reconstructed during these checks. Jobs run in separate processes; they may queue independently.

Diagnostics are on by default from the first smoke run: Python/package versions and paths, GPU information, library path, Torch CUDA/ABI details, flushed startup/test-stage markers, Python/native crash tracing, and a shell exit-code summary. Keep this information in initial jobs because another GPU allocation can incur a long queue wait; do not wait for a bare smoke failure before enabling diagnostics.

```bash
squeue --me
tail -F "logs/inference-${inference_job_id}.out" "logs/inference-${inference_job_id}.err"
# Ctrl-C stops following logs without cancelling the job.
sacct -j "$inference_job_id" --format=JobID,JobName,State,Elapsed,ExitCode
# Diagnostics write a stage report and, after successful startup, a full smoke report.
cat "results/scratch/inference-${mode}-${inference_job_id}.json"
```

Success prints `"passed": true` and writes outputs/metrics/metadata to JSON. Check the arithmetic outputs (391 and 5) too. A failing job leaves its traceback in the logs and does not write a passing report. These GPU jobs must run before treating the integration as server-verified; local tests exercise contracts, weight conversion/copying, and mocked vLLM API calls.

From the Mac, retrieve results into a separate directory (change `RUN_LABEL` for each collection):

```bash
cd /Users/jesuscaraball0/code/school_code/65940/sparsespec-rl
mkdir -p results/remote/RUN_LABEL logs/remote/RUN_LABEL
rsync -av jesusca@orcd-login.mit.edu:~/sparsespec-rl/results/scratch/ results/remote/RUN_LABEL/
rsync -av jesusca@orcd-login.mit.edu:~/sparsespec-rl/logs/ logs/remote/RUN_LABEL/
```

Optional CPU checks in the active environment: `python -m pip install pytest`, then `python -m pytest -q tests/test_inference.py tests/test_inference_weights.py` (20 cases), or `python -m pytest -q` for the full suite (81 cases: 50 pre-existing, 20 inference, and 11 setup/diagnostic checks). These cover local-model reuse, downloads, submission gating, activation success/failure, pinned-wheel reuse, and diagnostics surviving aborts/timeouts. They do not load Qwen or run GPU inference. Tensor tests skip if PyTorch is absent. Native vLLM APIs are checked against the SparseSpec-vendored fork at `9cdebe5`; newer/different releases are not claimed compatible.

## Current GPU evidence and vLLM diagnosis

User-supplied logs/accounting: SparseSpec job `31158522` completed with exit 0 and a passing report (correct arithmetic, repeated batches, stochastic sampling, changed weights, restoration). vLLM job `31158523` aborted with `std::bad_alloc`, exit 134/SIGABRT, before generating. Its reported peak host RSS was 898084 KiB, well below the requested 64 GiB. This does not establish the precise failing allocation or rule out an unobserved allocation spike, but is not evidence of exhausting the Slurm host-memory limit. vLLM remains unverified; do not change the working environment speculatively.

Diagnostic job `31180917` failed with exit 1 during Conda activation: the CUDA hook read unset `NVCC_PREPEND_FLAGS` while the launcher had `set -u` enabled. No diagnostic stages ran. The launcher now relaxes unset-variable checking during module/Conda initialization, then restores it; command failures remain fatal throughout. Startup logs begin before activation, and the exit summary identifies the last shell stage. Setup also explicitly tolerates unset hook variables. These paths pass mocked success/failure checks; actual activation still needs ORCD verification.

The unpinned native-wheel fallback is a concrete compatibility bug and a plausible explanation for the earlier abort, not a confirmed diagnosis of that job. Setup now pins the matching release. The adapter also now closes the V1 engine via `engine_core.shutdown()`; the old `model_executor` fallback is absent under the fork's default multiprocessing mode and would have failed at cleanup. After syncing the entire checkout as above, test the default teammate setup and run one combined diagnostic/test:

```bash
cd ~/sparsespec-rl
unset SSRL_BASE  # Clear the old override once; teammates do not need to set this variable.
diagnostic_job_id=$(bash scripts/run_inference.sh diagnose_vllm)
echo "$diagnostic_job_id"
tail -F "logs/inference-${diagnostic_job_id}.out" "logs/inference-${diagnostic_job_id}.err"
# After exiting the log viewer:
sacct -j "$diagnostic_job_id" --format=JobID,State,ExitCode,Elapsed,MaxRSS,ReqMem
cat "logs/inference-${diagnostic_job_id}.out" "logs/inference-${diagnostic_job_id}.err"
cat "results/scratch/inference-diagnose_vllm-${diagnostic_job_id}.json"
cat "results/scratch/inference-diagnose_vllm-${diagnostic_job_id}.smoke.json"
```

All assets now live under `~/sparsespec-rl`, independently of the old `~/sparsespec-project` assets. If the default asset directories are absent, this exercises environment creation, source setup, and model download from scratch; otherwise completed steps are reused. Run `bash scripts/run_inference.sh sparsespec_fixed` too to verify the fresh SparseSpec GPU/RAFT build and smoke test; the vLLM diagnostic deliberately skips that build.

Setup fixes the binary pin before submission and skips it on subsequent runs. If setup fails, no job is submitted; inspect `logs/inference-setup.log`. The GPU diagnostic logs package origins, native-library hashes/linkage, CUDA/ABI details, and each probe's exit code. Independent subprocesses let later probes run after a native abort; negative probe codes are signal numbers (`-6` means SIGABRT). If available, gdb also captures a native backtrace. Timeouts kill the probe's process group. Successful probes lead directly to the normal grouped/repeated/stochastic generation and changed/restored-weight checks in the same allocation. A failed startup leaves a diagnostic JSON but no smoke JSON. Require `COMPLETED`, exit 0, and both reports' `passed: true` before claiming a vLLM GPU pass. The diagnostic identifies the failing stage; a precise native root cause may still need investigation.
