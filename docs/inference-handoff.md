# Shared inference API

The resident inference API serves Qwen3-1.7B through `sparsespec_fixed`,
`sparsespec_dense`, `sparsespec_adaptive` and `vllm`. It accepts tokenized prompts
keyed by prompt ID. Each group returns the requested number of completions
with response token IDs, finish reasons and generation metrics. EOS is included
when sampled, and responses are unpadded. The trainer scores policy and reference
log probabilities with the same sampling conventions.

Use the [reproduction guide](reproducibility.md) to prepare the native
environment, validate a backend and run the inference demonstration.

```python
from sparsespec_rl.inference import create_inference_backend

engine = create_inference_backend("sparsespec_fixed", model_path)
try:
    batch = engine.generate({"group-0": prompt_ids}, num_samples=2,
                            max_new_tokens=128, temperature=0.6)
    completion = batch.outputs["group-0"][0]
    print(completion.response_token_ids, completion.finish_reason)
    engine.load_weights(full_state_dict)  # Between batches after a policy update.
finally:
    engine.close()
```

Keep one engine per process and wait for `load_weights` before starting the next
rollout. The trainer owns rewards, loss, optimizer state, policy versions and
padding/masks. The shared backend marks a policy unavailable after a failed
weight update. See the [API contract](../src/sparsespec_rl/inference/backend.py)
and the [GRPO adapter](../src/sparsespec_rl/grpo/inference.py).

## Adaptive modes

The standalone per-request controller accepts `controller=...` or
`controller_profile=...`. It uses synchronous scheduling and completed
request windows. `decide_native_window` sees past state, and
`observe_native_window` receives verified outcomes. Host-side decision,
selection and switch timing is available. Align draft stride and KV floor
with calibration.

Adaptive GRPO uses the aggregate-window controller. It runs with async
scheduling, a six-token draft, an eight-iteration cycle and window, and a
192-token floor at the default settings. Calibration must match these settings.
The controller resets per rollout batch and chooses among calibrated sparse
budgets. Dense is available as a separate backend. [GRPO commands](reproducibility.md#grpo)

## Validation and evidence

- The native validation suite checks termination, grouping, live-versus-fresh
  weights and greedy outputs. Full coverage adds controller transitions and
  the sampling checks implemented by the tool. Require Slurm exit zero and
  inspect `passed`, `scope` and `requested_modes` in `summary.json`.
- The [L40S evidence package](../results/experiments/2026-12-11-l40s/README.md)
  records real training and rollout runs. The [three-arm 50-step comparison](../results/experiments/2026-12-13-grpo-50-three-way/analysis.md)
  includes score sharing. [Independent sampling and H200 results](reports/2026-12-12-opt-final-results.md#quality).
- The [memory probe](grpo-memory-probe.md) tests a specific maximum-response and
  concurrency fixture. The [storage failure report](reports/2026-12-12-overnight-grpo-storage-failure.md)
  describes checkpoint publication and resource limits.
- Setup applies the pinned FlashInfer cooperative-grid patch for pre-Hopper
  occupancy limits and uses a separate JIT cache. The login-node preflight
  checks training inputs. The GPU readiness stage checks allocations and
  kernels inside Slurm, with bounded retries for CUDA error 802.
