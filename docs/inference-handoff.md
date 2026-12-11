# Inference handoff

## Status and task 1

- Implemented Qwen3-1.7B inference behind one API for `vllm`,
  `sparsespec_fixed`, and `sparsespec_adaptive`; `sparsespec_dense` helps understand the effects of sparsity alone, not confounded with engine differences with vLLM.
- Engines stay loaded across batches. Outputs preserve prompt/sample groups and
  return token IDs, termination reasons, and metrics. Full weight updates are supported.
- The native patch connects the **existing controller** to SparseSpec; it does not
  introduce another controller algorithm.
- **Verification pending:** 131 local tests passed and the earlier fixed SparseSpec
  GPU smoke passed. The new all-backend GPU suite and comparison against the
  paper's performance have not finished yet

## Task 2: GRPO integration

- The training entrypoint now routes `dense`, `fixed`, `adaptive`, and `vllm`
  through the shared API via `grpo/inference.py`. Rewards, optimization, versions,
  and the between-batch update lock remain in the trainer.
- Sparse GRPO uses the existing aggregate-window hook inside the resident engine,
  with async scheduling, k=6, 8-iteration windows and a 192-token KV floor.
  This differs from the per-request native callback path described under task 3.
  Matching calibration is required; see the README for fitting and launch commands.
  GPU verification of this combined training path is pending.

- Import [the shared inference API](../src/sparsespec_rl/inference/backend.py).
  Change the backend name while keeping the same rollout collection code.
- Tokenize with the same Qwen chat template. Pass `{prompt_id: token_ids}`;
  `num_samples=G` returns G completions under each original key.

```python
from sparsespec_rl.inference import create_inference_backend

engine = create_inference_backend("vllm", model_path)
batch = engine.generate({"group-0": prompt_ids}, num_samples=G,
                        max_new_tokens=128, temperature=0.6)
completion = batch.outputs["group-0"][0]
# completion.completion_token_ids; completion.finish_reason; batch.metrics
engine.load_weights(full_state_dict)  # After optimization, between rollout batches.
```

- Keep one backend resident per process; call `close()` when finished. For adaptive
  mode, supply `controller=...` or `controller_profile=".../calibration.json"`.
- The trainer owns rewards, loss/optimization, rollout scheduling, padding/masks,
  policy versions, and weight delivery/TorchRL. Call `load_weights` between batches
  with a full HF state dict or local checkpoint and wait for it to return.
- EOS is included; outputs are unpadded and distinguish `eos` from `length`.
  Inference log probabilities are not returned: compute policy/reference scores in
  the trainer, with scoring conventions consistent with sampling temperature.

## Task 3: controller optimization

- Keep the native contract compatible: `decide_native_window(state, current_budget)`
  returns a `Decision` with a KV fraction or `DENSE`;
  `observe_native_window(window)` receives a completed verified outcome. Policy
  changes should work without changing the native patch when these meanings stay the same.
- Decisions see only past/verified state. Feedback is **per request window**, not
  per mixed GPU forward; the native learning clock advances per observed window.
- Acceptance adapts online. Phase costs come from calibration; cold/short draft
  windows do not train full-window yield. Decision/selection/switch **host** times
  are recorded; exclusive mixed-phase GPU times and GPU switch cost remain unavailable.
- Keep stride, KV floor, and units aligned with the engine (defaults: k=6, floor=128).
  Native decision interval is 1. Recalibrate after incompatible configuration changes.
  Adaptive execution currently requires `async_cpu=False`; native batching and CUDA graphs remain supported.

## Validation and task 4: Engaging evaluation

- Job `32472338` completed one real fixed-SparseSpec DAPO update on L40S
  (`reward=0.125`, first rollout 1931.70 seconds), then failed on step 2 in
  `LogsumexpBackward0` allocating 2.32 GiB. No periodic checkpoint was due yet.
  Scoring now uses equivalent negative cross entropy, and the L40S profile
  probes maximum-response backward with preallocated gradients and simulated
  Adam moments before generation. Checkpoints remain every 10 steps and at the
  final step; resume restores optimizer, RNG and policy state. GPU verification
  of the memory fix is pending.

- Job `32469955` passed the complete two-step fixed-SparseSpec synthetic smoke
  on L40S (94 seconds, exit 0, `passed: true`), including both optimizer updates,
  policy synchronization and final checkpoint writing. Its response cap was
  64 tokens; this did not establish 4K training memory capacity.

- Job `32467852` on L40S `node3402` passed CUDA readiness, used the patched JIT
  workspace, completed CUDA graph capture and all four first-batch responses,
  then completed scoring, optimization and weight synchronization. It failed
  writing the first step record because a native NumPy `int64` was not JSON
  serializable. Shared API metrics and trainer records now normalize native
  numbers/arrays before logging or checkpoint history; controller trace writers
  use the same conversion. A CPU regression covers strict JSON logging and
  safe-loadable checkpoints through two updates with native NumPy metrics.
  This verifies progress through the patched kernels and first update on L40S;
  the complete two-step GPU smoke and full-context run remain pending.

- Job `32462329` on L40S `node3502` passed the CUDA kernel readiness probe and
  native build, then failed during engine construction with `too many blocks in
  cooperative launch`. The pinned FlashInfer planner doubles SM count for
  head_dim=128 without a residency check. `flashinfer-cooperative-grid.patch`
  uses one worker per SM on pre-Hopper devices before assigning tasks, preserves
  the Hopper plan, and checks actual compiled-kernel occupancy before launching.
  This addresses a launch-resource assumption, not a training-memory shortage.
  Exact-source patch/host tests pass; subsequent job `32467852` also ran these
  patched kernels on L40S before encountering the independent logging issue.
- Setup applies this separate patch only to the pinned FlashInfer revision,
  refuses conflicting header edits, and refreshes the editable package once per
  patch hash. The batch launcher uses an isolated `flashinfer-cooperative-v1`
  JIT workspace so old cached operators are retained but not loaded.

- Job `32257503` failed on `node2433` at `gpu_preflight`, before model/native
  imports, with `cudaGetDeviceCount` error 802 (system not initialized). NVML
  visibility passed. This is consistent with node/driver/fabric readiness;
  the log does not establish the specific administrator-level cause.
- The wrapper has no default node exclusion and runs CPU training-input checks
  before queueing. CUDA allocation/kernel execution now runs under `srun`, with
  bounded fresh-process 802 retries and fabric diagnostics. Neither dependency
  reinstallation nor changes to GRPO math are indicated by this error.
- `scripts/grpo_smoke.py` provides a synthetic-reward two-step GPU plumbing test
  for provisioned machines. CPU-tested behavior is not GPU verification.

- Job `31217359` on L40S passed CUDA/native-extension checks, loaded Qwen, and
  captured CUDA graphs. Its first generation call failed because vLLM V1 rejected
  the Python callback sent by `collective_rpc`. The vLLM adapter now sets
  `VLLM_ALLOW_INSECURE_SERIALIZATION=1` before importing vLLM/spawning workers;
  memory metrics and weight updates both need this callback transport. This is
  for trusted local worker callbacks, not an externally exposed RPC service.
  No manual environment export is needed. The fix still needs a GPU rerun;
  no dependency reinstall is indicated by this log.
- After syncing/preparing the checkout, launch **one correctness suite**:

```bash
bash scripts/run_inference.sh validate --trace
```

- It includes startup diagnostics, needed calibration, all backends, EOS/limits,
  grouping, live-versus-fresh weight updates, budget/dense transitions, and sampling checks.
  Require Slurm `COMPLETED`/exit 0 and `passed: true`, `scope: all_backends` in
  `results/scratch/validate-JOBID/summary.json`.
- Then use `profile`/`benchmark` for evaluation. Match workloads, checkpoint,
  sampling, effective memory limits, and GPU type; current memory defaults differ.
  Collect throughput/latency, warmup, memory, acceptance, budget-switch data, and logs.
- Results are under `results/scratch/`; scheduler logs are under `logs/`.
  End-to-end training metrics, evaluation plots, and the poster are task 4 work.
- [Server setup, older-patch migration, commands, and report details](inference.md).
