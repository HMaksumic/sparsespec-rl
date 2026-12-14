# Share the Scores: Cutting Verification Cost in Sparse Self-Speculative RL Rollouts

MIT 6.5940 TinyML and Efficient Deep Learning, Fall 2026.

Hamza Maksumic, Ishaan Sanghvi, Jesus Caraballo Anaya, Faiz Muhammad, and Hamza Wadiwala.

This repository studies efficient reasoning-model rollouts with SparseSpec.
Our initial adaptive KV-budget controller found only approximately 0.6%
oracle headroom on the tested workload. The final project instead targets
the cost of collecting selection scores during verification.

We compute scores and top-k indices in a subset of layers, reuse those
indices for neighboring layers' draft attention, and retain full-attention
verification. We also evaluate a larger KV cache and finer CUDA graph
buckets as separate engineering improvements.

## Final results

Frozen-policy rollout experiments on one H200 per run:

- Qwen3-1.7B.
- 64 DAPO-Math prompts, eight samples per prompt.
- Up to 256 concurrent requests.
- 16K-token response cap.
- Temperature 1, draft length k=6, sparse budget s=0.05.

| Configuration | Mean tokens/s | Gain vs stock | Sharing-only gain |
|---|---:|---:|---:|
| Stock SparseSpec (S3R-style) | 8,110 | — | — |
| Larger cache + finer graphs | 8,427 | +3.9% | — |
| Sharing, groups of 2 | 9,213 | +13.6% | +8.5% |
| Sharing, groups of 4 | 9,620 | +18.6% | +13.3% |
| Sharing, groups of 7 | 10,003 | +23.3% | +17.7% |

The table uses common-node throughput means. Sharing-only gains are
paired against the larger-cache and finer-graph configuration.

**Held-out replication:** groups of 4 and 7 with the engineering changes
improve throughput by **20.2%** (95% CI 15.6–24.9%) and **25.8%**
(24.0–27.6%), respectively, over stock SparseSpec, on four intact
same-node blocks.

On Qwen3-8B, sharing alone with groups of 4 improves throughput by
**11.4%** (95% CI 6.9–16.2%, three intact blocks). The cost model
predicted +9.5% before sharing throughput was read; the initial
measurement was +10.7%.

These are rollout-generation speedups, not measured end-to-end training
speedups. Our 50-step GRPO comparison on L40S GPUs is a training sanity
check and does not demonstrate a speedup at its much smaller concurrency.

Full-attention verification is unchanged by score sharing. Sampling
checks against an independent Hugging Face reference support the
speculative outputs. SparseSpec's ordinary non-speculative decoding has
an unresolved sampling discrepancy, so it is used only as a speed
reference. The S3R-style stock baseline does not include S3R's full
KV-aware admission scheduler.

## Interactive demo (no GPU required)

Open [the interactive demo](docs/sparsespec-rl-rollouts-demo.html) locally.

The demo visualizes:

- Cross-layer score sharing and source-layer selection.
- The fitted verification cost model.
- Measured rollout throughput and draft acceptance.
- Held-out node-paired replication results.
- Independent sampling correctness and GRPO experiments.

The demo is self-contained and uses archived measurements. It does not
run model inference or simulate unmeasured throughput.

```bash
git clone https://github.com/HMaksumic/sparsespec-rl.git
cd sparsespec-rl
python3 -m http.server 8000
```

Visit <http://localhost:8000/docs/sparsespec-rl-rollouts-demo.html>.

The HTML can also be opened directly in a browser. For a hosted demo,
the `docs/` directory can be served using GitHub Pages if enabled.

## Reproduce headline results (CPU only)

The compact `results-2026-12.zip` archive contains per-cell summaries
and node provenance.

Run the following command with Python 3.10+ (standard library only):

```bash
python3 scripts/reproduce_headlines.py
```

The script generates:

```text
results/reproduced-headlines/
    summary.json
    cells.csv
    throughput.svg
```

It recomputes the common-node throughput means, sharing-only paired
improvements, and held-out replication confidence intervals directly
from the archived results. Split-node blocks are excluded from primary
replication statistics.

Expected held-out replication results:

- Qwen3-1.7B, groups of 4: +20.2%.
- Qwen3-1.7B, groups of 7: +25.8%.
- Qwen3-8B, groups of 4: +11.4%.

The compact archive omits full `iterations.jsonl` and most
`requests.json` files. This CPU command therefore does not reproduce
kernel fits, per-iteration breakdowns, raw-token correctness tests, or
fresh GPU rollouts. Use the full logs for those analyses.

Earlier controller results are in `results.tar.gz` and
`results-controller_v2.tar.gz`.

## Reproduce experiments on MIT Engaging (GPU required)

The CPU reproduction command above analyzes existing measurements.
To generate fresh experimental results, follow the steps below.

### Prerequisites

- An MIT Engaging / ORCD account with GPU access.
- Access to NVIDIA H200 GPU nodes.
- Sufficient GPU allocation and scratch storage.
- An SSH configuration for connecting to Engaging.

For cluster access and account setup, consult the
[MIT ORCD documentation](https://orcd-docs.mit.edu/).

For project-specific environment installation, see
[`scripts/engaging/setup.sh`](scripts/engaging/setup.sh).
Our [experiment runbook](docs/runbooks/2026-12-12-mechanism-jobs.md)
contains additional setup, profiling, and troubleshooting instructions.

### Step 1: Connect to Engaging and clone the repository

Run the following from your local terminal:

```bash
ssh engaging
```

Here `engaging` is your configured SSH host alias.

On the Engaging login node:

```bash
git clone https://github.com/HMaksumic/sparsespec-rl.git
cd sparsespec-rl
```

If the repository is already cloned, enter that directory instead.

Record the repository revision for reproducibility:

```bash
git rev-parse HEAD
```

### Step 2: Set up the environment

If the project environment is not already installed, run:

```bash
bash scripts/engaging/setup.sh
```

Run this on a login node with internet access.

The setup script installs the pinned SparseSpec revision
(`5c9616c`), Python environment, CUDA dependencies,
custom FlashInfer implementation, model weights, and other
required packages.

Activate the generated environment:

```bash
source env.sh
```

If setup has already been completed, only the activation
command is necessary.

### Step 3: Prepare the DAPO-Math dataset

Prepare the deduplicated DAPO-Math-17k prompts on the
login node:

```bash
python scripts/prep_dapo.py \
    --out "$SSRL_SCRATCH/data/dapo_math17k_unique.jsonl"
```

This step is only necessary if the prepared dataset does
not already exist. GPU jobs read this file offline.

### Step 4: Validate the GPU environment

Run the repository's unit tests:

```bash
python -m pytest -q tests
```

Select the available Slurm partitions:

```bash
P=mit_normal_gpu,mit_preemptable
```

Submit the GPU smoke test:

```bash
bash scripts/engaging/submit.sh smoke --partition "$P"
```

The smoke test validates the GPU environment and the
dense and sparse decoding paths before expensive experiments
are submitted.

Monitor the job:

```bash
squeue -u "$USER"
```

After the smoke test completes, verify that it passed:

```bash
python scripts/engaging/runner.py smoke-ok
```

Do not proceed until the smoke test passes.

### Step 5: Reproduce the main Qwen3-1.7B results

The final comparison measures stock SparseSpec, the
engineering improvements, and score sharing at different
group sizes.

Submit the final comparison:

```bash
bash scripts/engaging/submit.sh opt_final \
    --parallel 1 \
    --partition "$P" \
    --id reproduce-final
```

Submit the held-out confirmatory replication:

```bash
bash scripts/engaging/submit.sh opt_confirm \
    --parallel 1 \
    --partition "$P" \
    --id reproduce-confirm
```

The confirmatory replication compares:

- Stock SparseSpec.
- Score sharing in groups of four, with engineering changes.
- Score sharing in groups of seven, with engineering changes.

It uses five planned blocks of experiments on held-out
DAPO-Math problems. Blocks split across cluster nodes are
excluded from the primary paired comparison.

The paper's reference replication results are +20.2%
and +25.8%, respectively. Fresh measurements may differ.

### Step 6: Reproduce the Qwen3-8B results (optional)

Download the larger model on a login node:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B')"
```

Run the dedicated 8B smoke test:

```bash
bash scripts/engaging/submit.sh opt_8b_smoke \
    --parallel 1 \
    --partition "$P" \
    --id reproduce-8b-smoke
```

Once the 8B smoke test succeeds, submit the replication:

```bash
bash scripts/engaging/submit.sh opt_8b_confirm \
    --parallel 1 \
    --partition "$P" \
    --id reproduce-8b
```

This experiment evaluates score sharing alone, without
the larger-cache and finer-graph changes.

The paper's reference held-out improvement is +11.4%.

### Step 7: Monitor experiment progress

Check the Slurm queue:

```bash
squeue -u "$USER"
```

Check the progress of individual experiment cells:

```bash
python scripts/engaging/runner.py status \
    --plan opt_final \
    --out results/opt_final/reproduce-final

python scripts/engaging/runner.py status \
    --plan opt_confirm \
    --out results/opt_confirm/reproduce-confirm

python scripts/engaging/runner.py status \
    --plan opt_8b_confirm \
    --out results/opt_8b_confirm/reproduce-8b
```

Job logs are written under `logs/`.

The experiment launcher supports continuation jobs and
resuming unfinished experiment cells after preemption.

The submission commands return after queuing Slurm jobs;
they do not wait for experiments to finish.

### Step 8: Analyze and reproduce the results

After the corresponding experiment completes, run:

```bash
python scripts/analyze_opt.py \
    results/opt_final/reproduce-final \
    --json results/opt_final/reproduce-final/analysis.json

python scripts/analyze_opt.py \
    results/opt_confirm/reproduce-confirm \
    --json results/opt_confirm/reproduce-confirm/analysis.json

python scripts/analyze_opt.py \
    results/opt_8b_confirm/reproduce-8b \
    --json results/opt_8b_confirm/reproduce-8b/analysis.json
```

The analysis reports:

- Committed output tokens per second.
- Rollout wall-clock time.
- Draft acceptance.
- Speedups relative to stock SparseSpec.
- Same-node paired comparisons.
- 95% confidence intervals.
- Throughput across rollout phases.

For confirmatory results, use the single-node paired
statistics rather than comparisons across unmatched nodes.

### Step 9: Reproduce additional paper experiments (optional)

Additional experiment plans cover verification kernel
costs, layer selection overlap, sampling correctness,
and greedy exactness.

| Experiment plan | Purpose |
|---|---|
| `probe_smoke` | Validate profiling instrumentation |
| `mech_probe` | Verification costs and selection overlap |
| `exact_b1` | Greedy output consistency |
| `dense_check` | Investigate ordinary decoding discrepancy |
| `opt_8b` | Larger-model evaluation and profiling |
| `opt_overlap` | Alternative source-layer selection |
| `k_sweep` | Draft-length sensitivity |
| `controller_v2` | Earlier adaptive KV-budget controller |

See the
[mechanism experiment runbook](docs/runbooks/2026-12-12-mechanism-jobs.md)
for the required smoke-test dependencies, submission commands,
and analysis procedures.

The [GRPO score-sharing documentation](docs/grpo-score-sharing.md)
describes the training integration. The existing GRPO instructions
later in this README describe the training CLI.

### Step 10: Download experimental results (optional)

From your local machine, inside the local repository:

```bash
bash scripts/engaging/pull_results.sh opt_final/reproduce-final

bash scripts/engaging/pull_results.sh opt_confirm/reproduce-confirm

bash scripts/engaging/pull_results.sh opt_8b_confirm/reproduce-8b
```

Downloaded results are stored under:

```text
results/remote/engaging/results/
```

The transfer script assumes the SSH host alias `engaging`
and remote repository directory `~/sparsespec-rl`.
These can be overridden with `ENGAGING_HOST` and `REMOTE_DIR`.

### Reproducibility notes

- The full GPU experiments require substantial GPU time.
  The CPU-only reproduction is recommended for reviewers
  who only need to verify the headline statistics.
- Record repository commits, GPU types, node assignments,
  model versions, and experiment configurations.
- The launch scripts request H200 GPUs and use Slurm
  account and partition settings appropriate for MIT Engaging.
  Adjust these settings if your allocation differs.
- Do not directly compare absolute throughput across
  different GPU types or unmatched cluster nodes.
- Score-sharing throughput improvements are measured
  during frozen-policy rollout generation. They should
  not be interpreted as end-to-end GRPO training speedups.
- Ordinary SparseSpec decoding is included only as a
  speed reference because of its sampling discrepancy.

## Final experiment evidence and provenance

- [Final 1.7B comparison](docs/reports/2026-12-12-opt-final-results.md)
- [Held-out 1.7B replication](docs/reports/2026-12-13-opt-confirm-results.md)
- [8B evaluation and replication](docs/reports/2026-12-13-opt-8b-results.md)
- [Verification mechanism and exactness](docs/reports/2026-12-13-mechanism-results.md)
- [Layer overlap experiments](docs/reports/2026-12-13-opt-overlap-results.md)
- [Predictions and protocols](docs/decisions/2026-12-12-mechanism-predictions.md)
- [50-step three-arm GRPO comparison](results/experiments/2026-12-13-grpo-50-three-way/analysis.md)
- [GRPO score-sharing implementation](docs/grpo-score-sharing.md)
- [Earlier rollout optimizations](docs/reports/2026-12-12-rollout-optimizations.md)

## Earlier experiments and implementation reference

The remaining sections preserve the original setup, training,
controller, checkpointing, and troubleshooting instructions.

### Published experiment evidence

The completed [50-step dense/fixed/score-sharing GRPO comparison](results/experiments/2026-12-13-grpo-50-three-way/analysis.md)
contains matched-history reward/truncation summaries, compact step records and
job logs. It is a training sanity check; efficiency results remain in the separate
rollout analysis below. The earlier [two-arm comparison](results/experiments/2026-12-12-grpo-50-dense-fixed/analysis.md)
is retained as historical evidence.

The [L40S experiment analysis](docs/reports/2026-12-11-separated-grpo-rollout-analysis.md)
and [complete downloaded evidence bundle](results/experiments/2026-12-11-l40s/README.md)
separate GRPO reward sanity checks from frozen-checkpoint rollout efficiency.
Reloaded trained-checkpoint rollout observations are quarantined pending loader
validation; they are retained for audit, not efficiency conclusions.

The earlier adaptive-controller implementation is retained for reproducibility. Its primary online controller selects between sparse budgets; dense fallback was not implemented in controller v2.

### Historical controller quickstart (tests and synthetic simulation)

The controller algorithm tests and synthetic simulator below do not require a GPU.
Inference API and scheduler integration are checked by the GPU `validate` command.

```bash
pip install -e '.[dev]'        # or just: python -m pytest  (pythonpath is configured)
python -m pytest
python scripts/simulate.py --quick                 # smoke test, about 1 s
python scripts/simulate.py --eval-alpha-scale 0.9  # eval checkpoint drafts worse than profiled
```

`simulate.py` runs the whole offline pipeline on a **synthetic** model: profiling, then
calibration, then tuning C, then evaluating A–E and the ablations. It writes
`profile_rounds.csv`, `headroom.json`, `summary.json` and per-config `traces/`.
**Synthetic numbers are for pipeline development only.**

### Shared inference API (GPU required)

See the [inference handoff](docs/inference-handoff.md) for Qwen3-1.7B backends, weight loading, GRPO/controller contracts, setup, and validation. See the final experiment evidence above for the completed score-sharing benchmarks.

On ORCD, `bash scripts/run_inference.sh validate` prepares missing dependencies and Qwen weights on the login node, then submits one GPU correctness suite covering all backends. Startup diagnostics and any needed adaptive calibration run in the same allocation. Completed setup/download steps are reused; no sibling repo is required. Profiling and benchmarking are separate measurement commands, not additional correctness suites.

### Controller and simulation layout

```
src/sparsespec_rl/
  optim.py          score sharing, cache and CUDA graph runtime patches
  types.py          Budget / DENSE, WorkloadState (pre-round), RoundResult (post-round), Decision
  controller/       stdlib-only, safe to import inside the engine process
    base.py           Controller protocol, FixedController (A/B/C), CausalityGuard
    latency.py        linear phase-cost model (exact NNLS fit) + online correction
    tau.py            τ̂(s | context) estimator: prior × drift ratio, shrinkage, decay, isotonic in s
    adaptive.py       the controller (D) and its ablations
    oracle.py         profiling-table oracle (E)
  engine.py         EngineAdapter protocol, which the SparseSpec integration must implement
  driver.py         run_rollout(): the one loop shared by the simulator and real engines
  records.py        round-level CSV schema for profiling, benchmarks and traces
  results.py        run metadata (git commit, seed, GPU, Slurm job, checkpoint) + JSON writer
  analysis/cells.py per-(B, M) latency tables → headroom estimate and oracle table
  sim/              request-level simulator, synthetic outcome model, model oracle (sim only)
scripts/simulate.py end-to-end offline pipeline
slurm/job.sbatch    generic GPU job template for Engaging
```

## GRPO through the shared inference API

The [draft-selection score-sharing arm](docs/grpo-score-sharing.md)
uses `--backend fixed --score-share 7 --score-share-own-first 2`. It ports the
teammate's groups-of-seven source-layer selection while retaining the L40S GRPO
profile. Start this arm from original Qwen with a separate run/checkpoint directory.

The trainer owns rewards, scoring, loss, optimizer steps and policy versions.
All GPU rollout modes (`dense`, `fixed`, `adaptive`, `vllm`) use the shared
`generate()` / `load_weights()` API and keep the engine resident across updates.
`hf` remains a CPU-capable control path. The earlier direct scheduler backend in
`grpo/sparse.py` is retained for reference; the training entrypoint no longer uses it.

For sparse GRPO, the API engine runs the existing aggregate-window scheduler hook:
draft length **6**, native async cycle **8**, controller window **8**, and KV floor
**192**. The v2 controller chooses the next sparse budget from completed windows;
SparseSpec owns drafting and full-attention verification. Controller state resets
per rollout batch so acceptance evidence does not cross a policy update.
This path does not require the separate per-request `AdaptiveController` adapter.
Dense AR is available as a separate backend; v2 does not select dense fallback.

Adaptive mode requires measured calibration matching these settings.
`results.tar.gz` already contains `results/calibration/window_model_paper.json`
with k=6, cycle=8, window=8 and floor=192. Extract that file to reuse the existing
paper-workload calibration (its fit is specific to the profiled hardware/workload):

```bash
tar -xzf results.tar.gz results/calibration/window_model_paper.json
```

128-token-floor or synchronous-cycle calibration is rejected. For a new fit,
collect rotation logs at the target settings, then run:

```bash
python scripts/fit_window_model.py --window 8 --cycle 8 --k 6 --num_min_budget 192 \
  --out results/calibration/grpo-window.json PATH_TO_ROTATION_ITERATIONS.jsonl
```

After preparing local DAPO JSONL with `scripts/prep_dapo.py`, submit a short run
from the cluster checkout (these commands submit GPU jobs):

```bash
bash scripts/run_inference.sh grpo --backend fixed --data data/dapo.jsonl \
  --steps 3 --prompts-per-step 2 --group-size 4 --max-new-tokens 256
bash scripts/run_inference.sh grpo --backend adaptive --data data/dapo.jsonl \
  --controller-model results/calibration/window_model_paper.json \
  --steps 3 --prompts-per-step 2 --group-size 4 --max-new-tokens 256
```

Use `--backend dense` or `--backend vllm` for comparisons, with matched prompts,
seed and sampling. Reserve GPU memory for both the HF training model/optimizer
and resident inference engine (`--inference-memory-gb` for SparseSpec,
`--gpu-memory-utilization` for vLLM). Step JSONL includes inference measurements,
controller decisions, generation/scoring/optimization/sync times and policy IDs.
Local CPU contract tests do not establish native GPU correctness or speedup.

### Checkpoints and resume

Training saves a complete checkpoint every 10 steps and at the final step. Use
`--checkpoint-every N` and `--checkpoint-dir DIR` to change the cadence/location;
the default directory is next to the log, named `OUT-stem-checkpoints`.
Each atomically published `step-NNNNNN/` contains the HF policy/tokenizer,
optimizer, policy version, completed-step history and Python/NumPy/Torch/sampler
RNG states. Interrupted writes remain unpublished. Retain the original base
model: it is still the fixed KL reference and engine initialization checkpoint.

By default, `--checkpoint-keep 1` retains only the newest complete checkpoint
**within that checkpoint directory**, pruning older complete siblings only after
the replacement is published. Use `--checkpoint-keep 0` to retain all. A failed
replacement leaves the previous checkpoint intact, so space for both copies is
still needed during a save. Separate job-numbered directories are not pruned
across runs; reuse a dedicated per-backend `--checkpoint-dir` for bounded storage.

A small `OUT-stem.steps.jsonl` journal is flushed and synced before every
checkpoint attempt. It preserves completed-step metrics if a later model/Adam
save fails. It does not certify that a checkpoint was saved; the checkpoint's
completion manifest does. Keep the journal and sibling `.run.json` with results.

On ORCD, place large checkpoint directories under
`$HOME/orcd/scratch/sparsespec-rl/checkpoints/` rather than HOME. Scratch is a
separate quota and is not backed up; see the
[ORCD filesystem guide](https://orcd-docs.mit.edu/filesystems-file-transfer/filesystems/).
The full FP32 Qwen3 training checkpoint includes model weights and two Adam
moment arrays, roughly 20 GB per checkpoint. Retention does not reduce the
temporary room required to publish its replacement safely.

Resume into a **new** log with the same training settings/data. `--steps` is the
total target, not the number of additional steps:

Resource settings may change on continuation: `--rollout-batch-size`,
`--inference-memory-gb`, `--gpu-memory-utilization`, `--max-model-len` and
`--prefill-chunk-size`. Changes are recorded in the new provenance segment;
changing concurrency can change sampled responses and the subsequent trajectory.
`--trust-resume` explicitly reuses saved model/data/calibration fingerprints,
avoiding fresh reads for hashing. The saved optimizer state still must be read
to resume. Backend, group size, learning rate and other training settings remain
checked. Use direct `sbatch` to skip login-node preflight entirely.

Teacher-forced response scoring computes the same rowwise log probabilities in
128-token chunks, recomputing each scoring chunk during backward. This bounds
FP32 scoring temporaries instead of retaining a full 4K-response log-softmax
matrix. It does not shorten responses or alter rewards/the GRPO objective.
See the [memory probe](docs/grpo-memory-probe.md) before using a larger concurrency.

```bash
python -m sparsespec_rl.grpo.train --backend adaptive --model models/Qwen3-1.7B \
  --data data/dapo.jsonl --controller-model results/calibration/window_model_paper.json \
  --resume results/train-checkpoints/step-000020 --steps 50 --out results/train-resumed.jsonl
```

Supply the original nondefault training flags when resuming. Settings and dataset
hashes are checked; the restored policy reaches the resident inference engine
before another rollout. Cumulative wall time includes checkpoint writes and
prior training segments, excluding queue downtime and engine initialization.
Exact CPU continuation is tested; native CUDA repeatability remains unverified.

### One run per backend and comparison reports

Use the same data, base checkpoint, seed, step count, group size, token limit and
sampling flags for each arm. Run each backend in its own process/allocation.
These launch one job per backend with the same S3R-style comparison defaults:
**50 steps, 8 prompts × 8 responses, 16,384 response tokens, 32,768 context,
temperature 1.0, learning rate 1e-5, one optimization epoch, KL coefficient 0**,
thinking and gradient checkpointing enabled. Sparse modes use k=6, s=0.05
(fixed arm), floor=192 and 8-iteration controller windows. The SparseSpec engine
budget is 32 GB; vLLM uses GPU memory utilization 0.25, leaving room for training.
These memory settings are initial allocations, not GPU-verified capacity claims.

The response/group/temperature/LR settings follow
[S3R Appendix C](https://arxiv.org/html/2610.13202v2#A3.SS2). Our single-GPU batch
is deliberately smaller than their 256 prompts, and we retain plain GRPO without
their DAPO-specific asymmetric clipping or soft overlong penalty.
The direct Python training CLI retains its small smoke-test defaults; the
Slurm launcher applies the comparison defaults from `scripts/grpo_defaults.sh`.
Explicit CLI arguments override the launcher defaults.

Selecting `SSRL_GPU_TYPE=l40s` applies the smaller memory profile in both the
login-node preflight and GPU job: **4,096 response tokens, 8,192 context,
5 GiB SparseSpec engine budget, and one active rollout request**. The training
batch remains 8 prompts × 8 responses, with 50 steps and checkpoints every 10
steps. Start from the original Qwen checkpoint by omitting `--resume`.

```bash
export SSRL_BASE="$PWD"
job_id=$(SSRL_GPU_TYPE=l40s bash scripts/run_inference.sh grpo \
  --backend fixed --data "$PWD/data/dapo.jsonl" --run-name fixed-l40s-4k)
echo "Submitted job: $job_id"
```

The current trainer's FP32 weights, gradients and Adam states occupy about
25.64 GiB. Job 32472338 completed its first real DAPO update, but failed during
step 2's backward pass at 4K tokens. Its gather-minus-logsumexp scoring path
exhausted VRAM; the CPU-based sizing estimate left insufficient headroom.
Scoring now uses mathematically equivalent negative cross entropy to avoid
that backward path. The batch job also enables expandable CUDA allocator
segments unless overridden.

The L40S profile enables `--verify-training-memory`: before generating rollouts,
the resident model scores/backpropagates a maximum-length response after the
longest dataset prompt, with preallocated gradients and simulated FP32 Adam
moments. It discards those buffers/gradients and restores RNG state without an
optimizer or policy update. This catches the observed memory failure before an
expensive generation batch, but does not verify native generation or every
optimizer workspace. This records an earlier bring-up state; see the completed 4K training results above.
Check truncation and reward variation in the real run. A 4K cap changes the paper's
16K-response workload; use the same cap across comparison arms. CLI flags can
override this profile as well. The vLLM engine still uses its separate
`--gpu-memory-utilization` setting.

```bash
bash scripts/run_inference.sh grpo --backend vllm --data data/dapo.jsonl --run-name vllm
bash scripts/run_inference.sh grpo --backend dense --data data/dapo.jsonl --run-name dense
bash scripts/run_inference.sh grpo --backend fixed --data data/dapo.jsonl --run-name fixed
bash scripts/run_inference.sh grpo --backend adaptive --data data/dapo.jsonl --run-name adaptive \
  --controller-model results/calibration/window_model_paper.json
```

GRPO submissions request **6 hours and 128 GB host RAM** instead of the generic
30-minute inference allocation. This requests resources; the scheduler still
enforces the partition's configured limits. Override with `SSRL_GRPO_TIME` and
`SSRL_GRPO_HOST_MEM` if needed, for example:

```bash
SSRL_GRPO_TIME=02:00:00 bash scripts/run_inference.sh grpo --backend fixed --data data/dapo.jsonl
```

For direct `sbatch slurm/inference.sbatch grpo ...`, also supply your desired
`sbatch --time=... --mem=...` options: the wrapper normally sets those overrides.
The final checkpoint can resume the remaining steps in another allocation.

For checkpointed continuation, pass a completed checkpoint directory to the
same launcher, keeping the GPU profile, backend, data and training flags the
same. `--steps` is the total target, not the number of additional steps:

```bash
# Example: continue from step 10 to the original target of 50.
SSRL_GPU_TYPE=l40s bash scripts/run_inference.sh grpo \
  --backend fixed --data "$PWD/data/dapo.jsonl" --run-name fixed-l40s-4k \
  --resume results/scratch/grpo-PREVIOUS_JOBID-checkpoints/step-000010 \
  --steps 50
```

Resume restores the trained weights, Adam state, random states and policy
version, then starts at step 11. The L40S memory probe runs before continuation
as well, without changing the restored training state. Each allocation uses a
new job-numbered log/checkpoint directory. Future continuations should use the
latest completed checkpoint across those directories. The sibling `.run.json`
preserves prior history so reports stitch the segments together. Work after the
last completed checkpoint is repeated; a failed run with no checkpoint starts
again from original Qwen.

The submission wrapper now runs a CPU-only input preflight before `sbatch`:
dataset/schema, tokenizer/chat template, context limits, calibration and resume
compatibility. It does not import native CUDA modules or load model weights.
Inside the allocation, CUDA readiness is checked under `srun` with an allocation,
kernel execution and synchronization before native builds or training. Error 802
is retried at most three times in fresh Python processes; persistent failures
record `nvidia-smi -q` and Fabric Manager status for ORCD support.

Job 32257503 failed on `node2433` with CUDA error 802 before model loading.
No host is excluded by default: one failure does not establish a persistent fault.
`SSRL_EXCLUDE_NODES` can specify a manual list if needed. Readiness checks cannot
repair Fabric Manager or guarantee the allocated node's CUDA health.

For a cheap bring-up test on an already provisioned rented H200 (or within an
existing Slurm GPU allocation), run:

```bash
python scripts/gpu_readiness.py
python scripts/grpo_smoke.py --model models/Qwen3-1.7B \
  --backend fixed --out results/scratch/gpu-smoke-001
```

The smoke executes two real training steps and checks optimization, policy sync
before the second rollout, and final checkpoint writing. It uses explicitly
synthetic alternating rewards and 64 response tokens to test plumbing quickly;
its outputs are not mathematical learning results. A short smoke does not
establish 16K-context memory capacity or sampling exactness. Model/dependency
download and first-time native compilation are additional to test runtime.

For a shorter Slurm allocation, use the dedicated smoke mode. First inspect the
cluster's actual GPU resource names:

```bash
sinfo -N -p mit_normal_gpu -h -o "%N %T %G" | awk 'tolower($0) ~ /l40|h100|h200/'
```

If the inventory lists `gpu:l40s:...`, request one explicitly:

```bash
job_id=$(SSRL_GPU_TYPE=l40s bash scripts/run_inference.sh grpo_smoke --backend fixed)
echo "$job_id"
squeue --start -j "$job_id"
```

This runs the same environment, readiness checks and native build path, but asks
for **20 minutes, 32 GB host RAM and one GPU**. Smoke defaults are two steps,
one prompt × four samples, one active request at a time, 64 response tokens, context limit 4096 and an 8 GB
SparseSpec inference budget. GPU type overrides apply only when explicitly set;
ordinary submissions still default to H200. The smoke inputs are checked on CPU
before queueing and do not require the DAPO data file.

Host RAM (`--mem`) is separate from GPU VRAM. `--rollout-batch-size 1` queues all
four samples through the resident engine serially, then computes the group
advantages from the complete group. Training already accumulates gradients one
response at a time. This lowers concurrent KV/activation memory without changing
the group size. Model parameters, gradients and optimizer state still occupy
GPU memory; smaller batches do not remove that memory floor.

`SSRL_SMOKE_TIME` / `SSRL_SMOKE_HOST_MEM` override smoke scheduler resources.
Results are `results/scratch/grpo-smoke-JOBID/{summary.json,steps.jsonl}` plus a
complete final checkpoint. A passing smoke requires two optimizer updates and
policy sync before the second rollout. It does not establish that the 16K
production run fits on L40S. First native compilation can exceed the short time
limit; retain compilation caches and inspect logs before deciding to retry.

Historical bring-up note: L40S job 32462329 exposed a pinned FlashInfer planner assumption: two cooperative
blocks per SM for head_dim=128. Setup now applies
`patches/flashinfer-cooperative-grid.patch` to the pinned FlashInfer submodule.
Pre-Hopper plans use one worker per SM; Hopper retains the original worker
count. Both persistent attention launch paths check real kernel occupancy.
Task distribution uses the corrected count from the start; launch dimensions
are never truncated after work has been assigned. Job 32467852 subsequently ran
the patched kernels, generated four responses and completed the first optimizer
update and weight sync on L40S, then exposed a NumPy metric serialization error.
Metrics are now normalized to Python numeric types before JSON logging and
checkpoint history. This was the status during bring-up; see the completed training evidence above.
The launcher uses a separate `FLASHINFER_WORKSPACE_BASE` under
`$SSRL_BASE/.cache/flashinfer-cooperative-v1` to avoid loading old operators;
previous caches are not deleted. First use of this workspace recompiles kernels.

Rewards follow S3R's hard correctness rule: **1 for a correct extracted final
answer from a completed response; 0 for incorrect/missing answers and truncated
responses**, even if a truncated response contains a correct answer. Extraction
uses the final boxed answer after thinking, with `Answer:` as a fallback for the
original DAPO prompt. Numeric forms are normalized before comparison. This simple
numeric grader targets DAPO answers; it does not reproduce DeepScaleR's general
symbolic-equivalence verifier. There is no soft length penalty or format bonus.

Each step log has a sibling `.run.json` containing the base checkpoint content
hash, dataset/calibration hashes, source content hash, Git commit/dirty status,
package versions, GPU/driver details, Slurm job ID, seed and all CLI parameters.
Resumed segments retain the original run ID and record their own environment.
Step logs retain rewards, loss, optional reference KL (`--beta > 0`), update counts,
truncation, memory peaks, acceptance, raw-sampler tau and controller overhead.
Checkpoint saving time is recorded separately and included in total wall time.

On the machine where you want the report, install `pip install -e '.[reports]'`
(plotting is CPU-only), then pass the actual log paths:

```bash
python scripts/training_report.py results/scratch/grpo-VLLM_JOBID.jsonl \
  results/scratch/grpo-DENSE_JOBID.jsonl results/scratch/grpo-FIXED_JOBID.jsonl \
  results/scratch/grpo-ADAPTIVE_JOBID.jsonl --baseline vllm --out results/training-comparison
```

The new output directory contains `report.html` (self-contained curves, comparison
table and provenance), `training-curves.png`, `comparison.csv`, `steps.csv` and
`summary.json`. Curves show reward against steps/time, throughput, step duration,
KL when recorded and a timing breakdown. It reports observed single-run speedups
without statistical significance claims. It withholds ratios when recorded
checkpoints/data, workloads, seeds, completed steps, code or environments differ.
Startup/loading and queue downtime are excluded from training wall time.
Inspect update counts and truncation before interpreting short runs as learning.

For a resumed run, passing its latest log is sufficient: the sibling `.run.json`
supplies earlier history. You can also pass all its logs; shared run IDs are
merged and overlapping steps are counted once. Keep the sibling metadata files
when transferring results. Use distinct `--run-name` labels across experiment arms.

## Earlier adaptive-controller experiment workflow

For the separate frozen-checkpoint dense/fixed/anchored rollout comparison, use
the [paper rollout experiment](docs/rollout-experiment.md). It includes fresh GPU
calibration, natural DAPO and long math-prefix workloads, paired repetitions,
controller/state/headroom diagnostics, resumable cells and a model-free metrics
download. Launch it with `scripts/run_inference.sh rollouts`.

1. **Profile.** Run fixed budgets and dense on a frozen checkpoint. Log one
   `records.COLUMNS` row per round. Vary batch size and context length *independently*:
   if B and M rise and fall together, the latency fit can't tell them apart.
2. **Headroom (go/no-go).** `analysis.headroom(rounds, weights=trajectory_weights(dense_rollout))`
   compares the best fixed `s` with the per-cell oracle on the same table.
3. **Calibrate.** `LatencyModel.from_results(rounds, k)` and `TauPrior.from_results(rounds)`.
4. **Evaluate.** Use the shared inference API and native verified-window hooks for
   real SparseSpec; keep `run_rollout` for round-based simulation. Benchmark each
   configuration with the same prompts, sampling settings, seed and GPU.

## Controller invariants

* **Causality.** `decide()` sees only a `WorkloadState`. `CausalityGuard` rejects observing
  an undecided round, re-deciding a round, or an engine that ran a different budget than
  the one chosen. `tests/test_causality.py` checks that perturbing round r's outcome
  leaves every prediction for rounds ≤ r unchanged. It has been checked against a leaky
  driver, and it fails as it should.
* **Honest overhead.** The driver charges measured decision time and engine-reported
  switch time to each round. `charge_decide_s` exists for deterministic tests only.
* **Engine-side exactness** (acceptance rule, same policy snapshot) is the adapter's job.
  It needs its own token-level equivalence test against dense decoding.
