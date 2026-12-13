# Separate GRPO reward checks and frozen-checkpoint rollout measurements

Analysis date: 2026-12-11. Model: Qwen3-1.7B. Available experiment hardware: NVIDIA L40S.

> **The GRPO training loops and the rollout efficiency benchmark ran in separate jobs. The GRPO runs are reward-consistency and optimization sanity checks only. Every efficiency result in this document comes from the separate frozen-checkpoint rollout benchmark. These experiments do not measure an integrated end-to-end GRPO training speedup.**

## 1. Why the experiments were separated

The experiments were constrained by the GPUs available to us: we were able to run on L40S GPUs, rather than the higher-memory H200 used for the earlier poster experiments. The observed L40S exposed approximately 44.39 GiB of CUDA memory.

In our full-parameter FP32 trainer, Qwen3-1.7B weights, gradients, and Adam's two moment arrays alone require approximately 25.64 GiB. A resident rollout engine also needs inference weights, a KV pool, activations, sampler probability buffers, CUDA graphs, and other workspaces. Under this implementation, the L40S could run GRPO, but could not simultaneously retain that training state and provide the large KV pool and concurrency needed to meaningfully test the controller in the poster's workload regime.

We therefore separated the experimental purposes:

| Experiment | Purpose | Interpretation |
|---|---|---|
| Separate dense/fixed/adaptive GRPO jobs | Check reward behavior and working optimization/weight synchronization | Training sanity checks; not efficiency measurements |
| Frozen-checkpoint rollout job, with no trainer or optimizer resident | Compare dense, fixed, and adaptive decoding under matched workloads | Sole source of throughput, speedup, latency, memory, acceptance, and controller-overhead measurements |

Training used one active rollout request and a 4,096-token response limit. The rollout benchmark released the training state and used a 34 GiB inference-engine budget, up to 16 active requests, and longer contexts/responses. This is a resource-driven experimental split, not evidence that L40S cannot run the model or that every possible training implementation would require this split.

## 2. Evidence status

The rollout output reports `status: complete`, `passed: true`, and **73/73 completed cells**. That establishes that the scheduled program finished; it does not certify model correctness or sampling exactness.

There is a material correctness concern in the reloaded trained-checkpoint results. Base-model measurements are the usable preliminary efficiency evidence. **The step-10 checkpoint's efficiency measurements should be withheld from paper conclusions until the reload path is validated**; Section 7 explains why.

| Evidence | Job(s) | Status |
|---|---|---|
| Fixed GRPO | 32518652 | 13 logged steps; step-10 checkpoint saved; six-hour timeout |
| Adaptive GRPO | 32553380 | 12 logged steps, 11 optimizer updates; step-10 checkpoint saved; six-hour timeout |
| Dense GRPO | 32588551 | 17 logged steps; six-hour timeout |
| Base-model rollout measurements | 32570174 | All base cells completed before the job encountered the trained-checkpoint path error |
| Rollout continuation | 32587405 | Completed; reused the saved base cells and finished trained-checkpoint cells |

The differing GRPO step counts are included for record completeness, not as an efficiency comparison. No training elapsed-time ratio, training token-throughput ratio, or training-memory benchmark is used below.

## 3. GRPO runs: reward-consistency checks only

### Matched training settings

All three training arms started independently from original Qwen3-1.7B, with the same dataset, seed, and first-ten-step prompt/generation-seed schedule. They did not resume one another's trained weights.

| Setting | Value |
|---|---|
| Batch | 8 prompts x 8 responses = 64 responses per step |
| Active rollout requests | 1 |
| Response / total-context limits | 4,096 / 8,192 tokens |
| Sampling | Temperature 1.0; thinking enabled |
| Learning rate | 1e-5 |
| Optimization epochs / KL coefficient | 1 / 0 |
| Training state | Full-parameter FP32, gradient checkpointing |
| Seed | 2026 |
| Checkpoint interval | Every 10 steps |

Rewards are binary: a completed response with a correctly extracted and normalized final answer receives 1; incorrect, missing-answer, or length-truncated responses receive 0. The grader is the repository's numeric DAPO-oriented grader, not a general symbolic-equivalence verifier. See the [reward implementation](../../src/sparsespec_rl/grpo/rewards.py).

### First ten steps: common comparison prefix

Each row below covers 640 responses on the same scheduled 80 prompt instances. Responses and subsequent policy trajectories can differ across arms even when the prompt and seed schedules match.

| GRPO arm | Optimizer updates | Rewarded responses | Mean reward | Truncated responses | Correct among completed responses |
|---|---:|---:|---:|---:|---:|
| Dense | 10 | 234 / 640 | 36.56% | 351 / 640 = 54.84% | 80.97% |
| Fixed 5% | 10 | 213 / 640 | 33.28% | 348 / 640 = 54.38% | 72.95% |
| Adaptive | 9 | 163 / 640 | 25.47% | 434 / 640 = 67.81% | 79.13% |

All recorded losses, gradient norms, and rewards are finite, and policy-version handoffs are consistent in all three logs. Adaptive step 2 had all-zero rewards, zero reward variation, and zero gradient, so it correctly skipped the optimizer update.

The intended check was whether the decoding modes retained comparable reward behavior inside a working GRPO loop. **The reward implementation and training settings match; the observed reward values do not exactly match, and this experiment does not establish reward equivalence.** Dense and fixed are closer on raw mean reward than adaptive. Adaptive has substantially more truncation, which is directly penalized by the reward rule.

Mean reward over steps 1-3 versus steps 8-10 increases in every arm:

| Arm | Steps 1-3 | Steps 8-10 |
|---|---:|---:|
| Dense | 8.33% | 65.63% |
| Fixed | 6.77% | 61.46% |
| Adaptive | 6.25% | 52.60% |

These are fresh training batches, not repeated evaluation on fixed questions. The curves show non-degenerate reward/optimization behavior; they do not establish generalization improvement. Correctness conditional on completion is also a selected subset, not an unbiased accuracy estimate. There is one training seed per arm and no formal equivalence test or held-out evaluation.

The adaptive training run used 3%, 5%, and 10% as available budgets. It actually selected 5% and 10%, with 1,217 switches across the full run. This differs from the poster-aligned rollout controller's restricted 3%/5% search space. Training and rollout-controller results must therefore be labeled separately.

Fixed/adaptive training record source hash `3d979052fdb4a706d338ad873e8f12b4ce92b9374cd7a743de3bdcd1b4d34a35`; dense records `216c730cda4c8432b9fd1c184b52d1c67a2da8fe04cff3f582eb97bafd705b0d`. The source snapshots differ and should not be presented as byte-identical deployments, even though the listed training parameters, base/data hashes, and first-ten-step schedules match.

![Separate GRPO reward and truncation sanity checks](../../results/experiments/2026-12-11-l40s/figures/grpo-reward-checks.png)

## 4. Rollout-only efficiency protocol

**Every efficiency number from this point onward comes from the frozen rollout job, not from the GRPO loop.**

| Setting | Value |
|---|---|
| Hardware | One NVIDIA L40S per allocation; TP=1 |
| Native revision | SparseSpec `5c9616c9af109ecec0fdf193221d3f5be6f05922`, with recorded integration/kernel patches |
| Measured arms | Same-engine dense AR; fixed s=0.05; anchored adaptive s in {0.03, 0.05} |
| Sparse settings | Draft length 6; 192-token floor; 8-iteration async controller windows |
| Maximum active requests | 16 |
| Engine budget / measured KV pool | 34 GiB including inference weights and KV; 288,672 KV tokens |
| Prefill chunk | 64 tokens per request, applied to every arm |
| Sampling / seed | Temperature 1.0; seed 2026 for workload selection, matched per-repetition generation seeds |
| Repetitions | 3 per arm/workload/checkpoint; arm order rotated |
| Checkpoints | Original Qwen; separately reloaded fixed-GRPO step 10 |
| Natural DAPO workload | 8 prompts x 8 samples; up to 16,384 response tokens |
| Controlled continuations | 2 math prefixes x 8 samples; start at 2,048 or 8,192 context tokens; up to 2,048 new tokens |
| Maximum total context | 18,432 tokens, including room for speculative execution |

The controlled inputs are prefixes of actual base-Qwen math continuations, not unrelated padding. Calibration and controlled-evaluation prefixes use disjoint parent prompt IDs. EOS remains enabled; the continuation limit is not a guarantee of equal output lengths. Calibration rotates 3%, 5%, and 10% at batches 8/16 and contexts 2K/8K. The deployed adaptive controller then uses only 3%/5%, with cost coefficients held fixed.

The two short memory fixtures use repeated tokens solely to check memory before the expensive runs. They are excluded from efficiency and quality comparisons.

### Timing and aggregation

- Primary throughput is returned output tokens divided by native engine wall time. It includes prefill, scheduling, and active instrumentation; it excludes cold loading, the short warmup, and post-generation trace serialization.
- API wall time and request-level host timestamps are separate diagnostics. They must not be substituted for GPU kernel timing or an end-to-end training measurement.
- Throughput speedup is speculative tokens/s divided by dense tokens/s. Elapsed-time speedup is dense generation time divided by speculative generation time. They can differ when response lengths differ.
- Speedup estimates are geometric means of three paired ratios. Intervals are two-sided 95% Student-t intervals on log ratios. They describe these timing repeats, not independent training runs, broad hardware variability, or a familywise-corrected collection of tests.
- Base comparisons ran on node3408; trained-checkpoint comparisons ran on node3205. Within each checkpoint, the three arms share the same node/allocation. Cross-checkpoint timing changes cannot be attributed solely to training because the physical GPU also changed.

See the [complete experiment protocol and metric definitions](../rollout-experiment.md).

## 5. Base-Qwen rollout efficiency results

These results are preliminary measurements under the recorded implementation. The numerical/exactness controls in Section 7 remain a limitation.

### Absolute throughput

Arithmetic mean of the three cell throughputs, output tokens/s:

| Workload | Dense | Fixed 5% | Adaptive 3%/5% |
|---|---:|---:|---:|
| Natural DAPO rollouts | 661.99 | 1,001.29 | 961.95 |
| Continuation from 2K context | 1,104.52 | 1,205.56 | 1,232.98 |
| Continuation from 8K context | 503.20 | 876.26 | 882.86 |

### Paired throughput speedups

Geometric mean ratio, with 95% interval; ratios above 1 favor the numerator:

| Workload | Fixed / dense | Adaptive / dense | Adaptive / fixed |
|---|---|---|---|
| Natural DAPO | **1.512x** [1.461, 1.565] | **1.453x** [1.391, 1.518] | **0.961x** [0.890, 1.037] |
| 2K continuation | **1.091x** [1.084, 1.099] | **1.116x** [1.100, 1.133] | **1.023x** [1.014, 1.032] |
| 8K continuation | **1.741x** [1.712, 1.771] | **1.754x** [1.706, 1.804] | **1.008x** [0.968, 1.049] |

On natural DAPO, fixed's elapsed-time speedup is **1.574x** [1.500, 1.651], while adaptive's is **1.430x** [1.234, 1.656]. The corresponding mean response lengths are approximately 10,123 tokens for dense, 9,727 for fixed, and 10,287 for adaptive. Consequently, elapsed-time differences contain a response-length effect; the token-normalized throughput comparison should be reported alongside them.

The main observed efficiency benefit is from sparse speculation relative to dense. Adaptive does not improve consistently on fixed: its natural-rollout point estimate is lower, and its 8K interval includes a tie. A positive 2K timing difference appears, but the controller evidence below does not support attributing it to sustained adaptive budget selection.

![Frozen base-Qwen rollout efficiency only](../../results/experiments/2026-12-11-l40s/figures/base-rollout-efficiency.png)

### Acceptance, controller activity, overhead, and memory

| Base workload | Mean fixed acceptance | Mean adaptive acceptance | Adaptive switches, total | Adaptive probe windows, total | Adaptive promotions | Adaptive hook time / engine time |
|---|---:|---:|---:|---:|---:|---:|
| Natural DAPO | 76.39% | 76.56% | 88 | 132 | 0 | 0.319% |
| 2K continuation | 77.70% | 78.60% | 8 | 12 | 0 | 0.382% |
| 8K continuation | 81.29% | 82.00% | 0 | 0 | 0 | 0.257% |

Across all measured base-model adaptive cells, the controller spent **99.50% of decision windows at 5%**, and 0.50% at 3%. All 3% use was probing; there were no sustained promotions. In the 8K continuation cells it made no budget changes at all. Their 0.75% point advantage over fixed therefore is not evidence of a benefit from choosing another budget.

The 2K continuation advances only to about 4K context. Much of that range makes 3% and 5% read the same 192-token floor, further limiting the mechanism available for an adaptive gain. The small positive timing result should be retained transparently, with these qualifications and the limited repetition count.

The rollout-only base-model cells peaked at approximately **38.98 GiB of tracked CUDA allocation**, including the persistent engine/KV pool. This is a rollout-job memory observation, not a GRPO training-memory efficiency result. Decision computation averaged about 55-59 microseconds per base-model adaptive window. Reported hook time includes decision/snapshot/observation work, so these components must not be added together again. Passive request-observer cost is recorded separately and may overlap instrumented hook timing.

## 6. Calibration and budget headroom

For the base checkpoint, 91 complete rotation cycles supported the headroom calculation. Relative to fixed 5%, the matched rotation estimate gives:

| Budget or selector | Observed gain relative to fixed 5% |
|---|---:|
| Fixed 3% | -1.92% |
| Fixed 10% | +0.21% |
| Twofold cross-validated state-dependent selector | -2.76% |
| In-sample per-cycle best choice | +9.19% |

The cross-validated selector's negative result is not a negative physical upper bound: a learned selector can lose to the baseline. The in-sample number includes fitting to timing noise and is not an achievable online speedup claim. These estimates use three rotation budgets, whereas the deployed controller uses two.

The base cost fit has RMSE 3.61 ms against mean iteration time 9.25 ms, approximately **39.0% relative RMSE**, and a negative fitted draft-KV coefficient. This is a warning about the fit's ranking reliability, not a physical claim that reading more KV is intrinsically cheaper. It weakens any attempt to explain small controller gains through the fitted cost model.

The observed headroom and controller behavior do not support a claim that online budget adaptation reliably outperforms fixed 5% in this experiment.

## 7. Correctness limitations and quarantined trained-checkpoint results

The follow-up [reward-mismatch investigation](2026-12-11-reward-mismatch-investigation.md)
separates RNG/sample differences, divergent training policies, and unresolved
greedy batch dependence. It also reports frozen-base reward counts and supplies
a CPU-only script to reproduce those comparisons.

### Greedy controls

For original Qwen, dense B=16 versus dense B=1 matches 8/16 requests; the earliest divergence is at zero-based token index 31. Fixed versus dense B=1 matches 7/16, and adaptive matches 5/16, also with earliest divergence at index 31. Dense's own batch-size control therefore already shows numerical sensitivity. These tests neither establish distributional exactness nor prove that all sparse/dense differences are a rejection-sampling bug.

For the reloaded step-10 checkpoint, all three comparisons match **0/16** requests and diverge at the **first token**, including dense versus dense at different batch sizes. Saved examples contain incoherent multilingual/code-like text rather than coherent math reasoning.

### Trained-checkpoint anomaly

Every natural-workload measured cell using the reloaded step-10 checkpoint records **zero reward**. Fixed draft acceptance is approximately 1.8-1.9% on natural rollouts and 1.4-1.7% on the continuation workloads, compared with approximately 76-81% on the base checkpoint. This combination is qualitatively different from a modest acceptance decline after training.

The archive's mechanical speed ratios are preserved for audit, but **are not accepted as evidence of post-training efficiency**:

| Reloaded step-10 workload | Fixed / dense throughput | Adaptive / dense throughput | Interpretation |
|---|---:|---:|---|
| Natural DAPO | 0.127x | 0.124x | Quarantined: zero rewards, malformed outputs, and acceptance collapse |
| 2K continuation | 0.184x | 0.209x | Quarantined |
| 8K continuation | 0.285x | 0.283x | Quarantined |

These rows must not be used to conclude that GRPO training makes speculation 4-8x slower or that dense intrinsically becomes preferable after ten updates.

### Concrete checkpoint-loading concern

The pinned native source creates Qwen3's per-head query/key RMSNorm modules only when the **model pathname contains `qwen3`**. Its checkpoint loader builds that name from the local config path and permits non-strict weight loading. The original model path contains `Qwen3-1.7B`; the trained path ends in `step-000010/model/config.json` and contains no `qwen3`. This exposes an architecture-selection defect that can omit Qwen3 normalization when reloading the trained model. The prior repair addressed only the pathname-based memory-size estimate, not this normalization gate. See the [pinned native loader and attention implementation](https://github.com/sspec-project/SparseSpec/blob/5c9616c9af109ecec0fdf193221d3f5be6f05922/serve/model/model.py#L440-L460) and its [Qwen3 normalization gate](https://github.com/sspec-project/SparseSpec/blob/5c9616c9af109ecec0fdf193221d3f5be6f05922/serve/model/model.py#L529-L536).

This code-level mechanism strongly explains the reload anomaly, but a corrected GPU reload has not been tested in this analysis. The downloaded archive does not include the worker's complete weight-loading warnings or model tensors. It therefore does not establish that the stored training checkpoint itself is corrupt, or that the GRPO reward logs are invalid: resident training inference began from the correctly named original model and used in-place weight updates.

Before publishing trained-checkpoint efficiency, select architecture from configuration rather than pathname, validate expected q/k-norm parameters and missing/unexpected keys, compare a small fresh reload against HF and/or the resident original-model-plus-weight-update path, then rerun the affected trained-checkpoint calibration/measurement cells. Preserve the completed base-model evidence.

### Other scope limits

- There is no integrated end-to-end GRPO efficiency measurement and no claim of an end-to-end training speedup.
- The GRPO reward checks and natural-rollout reward diagnostics are not held-out accuracy measurements. Reward equivalence across decoding modes has not been demonstrated.
- Three timing repetitions use one small fixed prompt set; responses within a prompt group are correlated. Intervals do not establish broad statistical significance across seeds, datasets, GPUs, or model sizes.
- Request TTFT/latency is host-observed and queue-inclusive. Token-level timing still requires validation of the committed-token observation boundary before a strong latency claim. Fused draft/verify GPU times and exclusive switch costs are not separately available.
- Base and trained-checkpoint measurements used different physical L40S GPUs. Within-checkpoint arm comparisons are matched; cross-checkpoint changes additionally have a hardware confound.

## 8. Relation to the earlier poster

The poster reported approximately 1.56x rollout throughput for fixed SparseSpec versus same-engine dense on H200, with up to 256 active requests. Its controller tied fixed 5%: a +1.7% point estimate was within the reported uncertainty, and separate cross-validated budget headroom was approximately 0.6%.

The new base-Qwen natural-rollout result, fixed/dense = 1.512x, is compatible in scale with that finding, while the 8K continuation result reaches 1.741x under a different controlled workload. Neither should be pooled with the poster as though hardware, concurrency, KV capacity, scheduling/admission, and inputs were identical.

Both experiments support a narrower interpretation: sparse speculation can provide a substantial rollout benefit; choosing the sparse budget online has not shown a robust additional benefit over fixed 5% in these measured regimes. The current GRPO jobs add training-loop/reward sanity evidence, not an end-to-end speedup measurement.

## 9. Suggested paper wording

> Due to GPU memory constraints, training sanity checks and decoding-efficiency measurements were conducted separately on NVIDIA L40S GPUs. The GRPO runs used serial rollout generation to check reward and optimization behavior. All reported efficiency metrics were measured in separate frozen-checkpoint rollout jobs, with no training model, gradients, or optimizer resident. On original Qwen3-1.7B, fixed SparseSpec achieved 1.51x token throughput over same-engine dense decoding on natural DAPO rollouts and 1.74x on an 8K-context continuation workload. The adaptive controller did not provide a consistent additional improvement over fixed 5%. These results do not establish end-to-end GRPO training speedup or reward equivalence. Reloaded trained-checkpoint measurements are withheld pending correction and validation of a native checkpoint-loading issue.

## 10. Local evidence and provenance

The analysis used the downloaded metrics/logs only; no model weights were downloaded. The [published evidence bundle](../../results/experiments/2026-12-11-l40s/README.md) contains the complete downloaded training logs as lossless gzip files and the original rollout archive, plus readable tables and checksums.

- [Fixed GRPO log](../../results/experiments/2026-12-11-l40s/training/fixed/grpo-32518652.jsonl.gz) and [metadata](../../results/experiments/2026-12-11-l40s/training/fixed/grpo-32518652.run.json).
- [Adaptive GRPO log](../../results/experiments/2026-12-11-l40s/training/adaptive/grpo-32553380.jsonl.gz) and [metadata](../../results/experiments/2026-12-11-l40s/training/adaptive/grpo-32553380.run.json).
- [Dense GRPO log](../../results/experiments/2026-12-11-l40s/training/dense/grpo-32588551.jsonl.gz) and [metadata](../../results/experiments/2026-12-11-l40s/training/dense/grpo-32588551.run.json).
- [Rollout summary and paired intervals](../../results/experiments/2026-12-11-l40s/rollouts/summary.json), [cell measurements](../../results/experiments/2026-12-11-l40s/rollouts/cell-metrics.json.gz), and [request CSV](../../results/experiments/2026-12-11-l40s/rollouts/requests.csv).
- [Workload/provenance manifest](../../results/experiments/2026-12-11-l40s/rollouts/manifest.json), [calibration/headroom](../../results/experiments/2026-12-11-l40s/rollouts/headroom.json), [text examples](../../results/experiments/2026-12-11-l40s/rollouts/examples.jsonl), and [native size-lookup repair audit](../../results/experiments/2026-12-11-l40s/rollouts/calibration-checkpoint-loader-repair.json).
- Earlier poster evidence: [S3R reproduction report](2026-11-27-s3r-reproduction.md), [controller-v2 evidence](controller_v2_evidence.md), and the `controller-v2-results` branch's archived `20261201-v2` results.

Key identities:

| Object | SHA-256 |
|---|---|
| Original Qwen checkpoint | `d4158094351bd738437606508d003c0dd24ccd4c9d9677a377f5e715061356e9` |
| Fixed-GRPO step-10 checkpoint | `52efebc76f2c18a3716ecf3d4c6288c5ef57e03d89157cbe50c98ad2a6aff344` |
| Training dataset | `ed1bbe3533aa3657c18564c135547d9ec352ecfc4146f093d4b5c96b1210ff89` |
| Rollout measurement source | `216c730cda4c8432b9fd1c184b52d1c67a2da8fe04cff3f582eb97bafd705b0d` |

The archive includes aggregate metrics and examples; full per-iteration worker traces and model checkpoints remain on the server. `passed: true` is a completion flag, not a blanket scientific-validity certificate.
