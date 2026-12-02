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

- The shared API accepts the existing `AdaptiveController` through its `decide`
  and `observe` methods. `RoundControllerAdapter` converts each verified request
  window to a `RoundResult` with B=1 and that request's starting context. Full,
  warm windows train yield; cold, shortened, or EOS/length-clipped windows do not.
  Host overhead and the observation clock still update. Mixed forwards supply no
  exclusive phase times, so latency costs stay at their measured calibration.
  Decisions use the whole verified workload and each request's previous budget
  for hysteresis/switch costs. The policy persists between generation calls.
- Custom native controllers can continue using the existing contract:
  `decide_native_window(state, current_budget)`
  returns a `Decision` with a KV fraction or `DENSE`;
  `observe_native_window(window)` receives a completed verified outcome. Policy
  changes should work without changing the native patch when these meanings stay the same.
  The aggregate-window `WindowAdaptiveController` and `AnchoredWindowController`
  used by the Engaging benchmark are separate policies and are not adapted by this API.
- Decisions see only past/verified state. Feedback is **per request window**, not
  per mixed GPU forward; the native learning clock advances per observed window.
- Acceptance adapts online. Phase costs come from calibration; cold/short draft
  windows do not train full-window yield. Decision/selection/switch **host** times
  are recorded; exclusive mixed-phase GPU times and GPU switch cost remain unavailable.
- Keep stride, KV floor, and units aligned with the engine (defaults: k=6, floor=128).
  Native decision interval is 1. Recalibrate after incompatible configuration changes.
  Adaptive execution currently requires `async_cpu=False`; native batching and CUDA graphs remain supported.

## Validation and task 4: Engaging evaluation

- H200 job `31332064` passed the profile workers but calibration rejected exact
  decode-grown context lengths across batch sizes. Calibration now checks the
  requested cells that actually produced profiling rounds; fitting still uses
  measured KV lengths. Its saved `calibration/rounds.csv` can be refit without a
  GPU using `calibration(..., cells=...)` and the saved metadata.
- The same job's fresh SparseSpec workers rejected the random `weights-B-*`
  directory name: native `ModelArgs.element_size()` parses the model-size suffix
  from the path. The validator now creates the modified checkpoint under a child
  directory retaining the original model basename (for example `Qwen3-1.7B`).
  These fixes have local regression checks; a full GPU rerun remains required.
- Job `31330163` reached validation after native setup, but FlashInfer compilation
  included obsolete `sm_50`/`sm_60` targets and failed on CUDA barrier primitives.
  The launcher now exports `TORCH_CUDA_ARCH_LIST` from the allocated GPU before
  building or launching workers (H200: `9.0`; L40S: `8.9`). Previously the export
  was confined to the build subprocess and did not reach inference. FlashInfer
  uses architecture-specific cache directories, so no cache deletion is needed.
  This fixes the observed target-list error; GPU validation remains pending.
- Setup automatically replaces older patches or custom edits in the four native
  integration files with pinned upstream plus the current integration patch.
  Previous versions are saved under `.cache/native-patch-backups/`. Other source
  files, environments, model weights, and compiled assets are left in place.
  Setup validates the patch before replacing files and skips already matching
  files. Run setup on the login node before submitting GPU validation.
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
