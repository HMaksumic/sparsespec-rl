# sparsespec-rl

Adaptive sparse self-speculative decoding for efficient RL rollouts (MIT TinyML, Fall 2026).
An online controller picks SparseSpec's sparse KV budget `s` from the live workload, and
falls back to dense AR decoding when speculation won't pay off. Project context,
invariants and schedule: [.claude/agents/sparsespec-rl.md](.claude/agents/sparsespec-rl.md).
Every design decision is explained in [docs/design-report.pdf](docs/design-report.pdf)
(source: `docs/design-report.tex`, build with `latexmk -pdf`).

## CPU quickstart (tests and synthetic simulation)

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

## Real inference (GPU required)

See the [inference handoff](docs/inference-handoff.md) for Qwen3-1.7B backends, weight loading, GRPO/controller contracts, setup, and validation. The original fixed SparseSpec smoke passed; the new full GPU suite and paper-performance comparison remain pending.

On ORCD, `bash scripts/run_inference.sh validate` prepares missing dependencies and Qwen weights on the login node, then submits one GPU correctness suite covering all backends. Startup diagnostics and any needed adaptive calibration run in the same allocation. Completed setup/download steps are reused; no sibling repo is required. Profiling and benchmarking are separate measurement commands, not additional correctness suites.

## Layout

```
src/sparsespec_rl/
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

Real inference lives in `inference/`; adaptive execution uses verified-window hooks
in the native scheduler. `scripts/inference_tools.py` provides profiling, headroom,
validation, benchmarking, and an example. The round-level `EngineAdapter` remains
the simulator contract. GRPO/training integration and publication plots remain separate work.

## How the pieces fit

1. **Profile.** Run fixed budgets and dense on a frozen checkpoint. Log one
   `records.COLUMNS` row per round. Vary batch size and context length *independently*:
   if B and M rise and fall together, the latency fit can't tell them apart.
2. **Headroom (go/no-go).** `analysis.headroom(rounds, weights=trajectory_weights(dense_rollout))`
   compares the best fixed `s` with the per-cell oracle on the same table.
3. **Calibrate.** `LatencyModel.from_results(rounds, k)` and `TauPrior.from_results(rounds)`.
4. **Evaluate.** Use the shared inference API and native verified-window hooks for
   real SparseSpec; keep `run_rollout` for round-based simulation. Benchmark each
   configuration with the same prompts, sampling settings, seed and GPU.

## Invariants the code enforces

* **Causality.** `decide()` sees only a `WorkloadState`. `CausalityGuard` rejects observing
  an undecided round, re-deciding a round, or an engine that ran a different budget than
  the one chosen. `tests/test_causality.py` checks that perturbing round r's outcome
  leaves every prediction for rounds ≤ r unchanged. It has been checked against a leaky
  driver, and it fails as it should.
* **Honest overhead.** The driver charges measured decision time and engine-reported
  switch time to each round. `charge_decide_s` exists for deterministic tests only.
* **Engine-side exactness** (acceptance rule, same policy snapshot) is the adapter's job.
  It needs its own token-level equivalence test against dense decoding.
