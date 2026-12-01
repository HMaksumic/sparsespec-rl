# sparsespec-rl

Adaptive sparse self-speculative decoding for efficient RL rollouts (MIT TinyML, Fall 2026).
An online controller picks SparseSpec's sparse KV budget `s` from the live workload, and
falls back to dense AR decoding when speculation won't pay off. Project context,
invariants and schedule: [.claude/agents/sparsespec-rl.md](.claude/agents/sparsespec-rl.md).
Every design decision is explained in [docs/design-report.pdf](docs/design-report.pdf)
(source: `docs/design-report.tex`, build with `latexmk -pdf`).

## Quickstart (no GPU needed)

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

`src/sparsespec_rl/grpo/` implements synchronous training, reward grading and policy
synchronization. Planned: `engine/sparsespec.py` (round-level adapter),
`scripts/profile_sweep.py`, `scripts/headroom.py`, `analysis/plots.py`.

## GRPO training

Install `pip install -e '.[grpo,dev]'` for the Hugging Face control. Native rollouts
use the pinned SparseSpec and CUDA environment from `scripts/engaging/setup.sh`.
Run from that environment on one allocated GPU and use the local Qwen3-1.7B
checkpoint from `SSRL_MODEL`. Prepare the input JSONL with `scripts/prep_dapo.py`
or use a prepared training split with `prompt_id`, `messages` and `answer` fields.

~~~bash
python -m sparsespec_rl.grpo.train --backend hf --model "$SSRL_MODEL" \
  --data "$train_jsonl" --out results/scratch/grpo-hf.jsonl
python -m sparsespec_rl.grpo.train --backend fixed --budget 0.05 --model "$SSRL_MODEL" \
  --data "$train_jsonl" --out results/scratch/grpo-fixed.jsonl \
  --export results/scratch/grpo-fixed-Qwen3-1.7B
python -m sparsespec_rl.grpo.train --backend adaptive --model "$SSRL_MODEL" \
  --data "$train_jsonl" --controller-model "$window_model" \
  --out results/scratch/grpo-adaptive.jsonl
~~~

`--backend dense` runs the native dense baseline. Adaptive rollouts use the
existing anchored controller and SparseSpec hook to choose sparse budgets within a
batch. All native training uses synchronous scheduling. Fit its window model
from separate calibration prompts by running fixed budgets with `--steps 1` and
distinct `--profile-dir` paths under the same generation settings. Profile at
least two budgets, including the intended default. With the default draft length
and KV floor, fit with `python scripts/fit_window_model.py --window 7 --cycle 7
--out "$window_model" results/scratch/grpo-profile-*/*.jsonl`. Use matching
`--draft-length` and `--min-budget` when training with a different calibration.

The trainer generates a group per prompt, scores EOS-terminated answers, and
optimizes the clipped group-relative objective. Native rollouts use one frozen
policy throughout the batch. After a nonzero update, the trainer copies the
fused weights in-process and publishes the next policy version after CUDA
synchronizes. The step log records both versions and the adaptive budget
decisions. Start with an output cap long enough to see final answers and mixed
rewards. New result and export directories belong under `results/scratch/`.

## How the pieces fit

1. **Profile.** Run fixed budgets and dense on a frozen checkpoint. Log one
   `records.COLUMNS` row per round. Vary batch size and context length *independently*:
   if B and M rise and fall together, the latency fit can't tell them apart.
2. **Headroom (go/no-go).** `analysis.headroom(rounds, weights=trajectory_weights(dense_rollout))`
   compares the best fixed `s` with the per-cell oracle on the same table.
3. **Calibrate.** `LatencyModel.from_results(rounds, k)` and `TauPrior.from_results(rounds)`.
4. **Evaluate.** Implement `EngineAdapter` for SparseSpec and call
   `run_rollout(engine, controller)` with each config, using the same prompts, sampling
   params, seed and GPU.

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
