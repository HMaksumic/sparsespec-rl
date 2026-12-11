# Investigation of dense, fixed and adaptive reward differences

The evidence does not show that rewards should have been exactly equal. It does
show that the independent GRPO runs are unsuitable for establishing decoder
reward equivalence. A separate greedy reproducibility issue remains unresolved.
The checkpoint-reload defect identified in the original analysis is a third,
separate problem; it must not be used to explain the original-model training
reward differences.

This investigation uses the [published evidence](../../results/experiments/2026-12-11-l40s/README.md),
the adapter/trainer source and SparseSpec's pinned upstream source at
`5c9616c9af109ecec0fdf193221d3f5be6f05922`. It performs no GPU execution and
does not establish historical source identity beyond the recorded hashes.

## Where the training runs first diverged

The first ten steps have identical prompt IDs and generation settings, including
per-step seeds. All runs start from the same recorded base-model and data hashes.
They sample at temperature 1.0 with a 4,096-token response cap.

Before any optimizer update, step 1 already differs:

| Arm | Correct / 64 | Truncated / 64 | Gradient norm |
|---|---:|---:|---:|
| Dense | 9 | 54 | 0.290624 |
| Fixed | 7 | 57 | 0.264222 |
| Adaptive | 10 | 54 | 0.202781 |

Different responses produce different reward-weighted gradients. From step 2
onward these are independently trained policies, despite their shared version
labels such as `@grpo-1`; labels are not weight-content hashes. Adaptive then
receives all-zero rewards at step 2 and correctly skips that update, while the
other arms update. Later training reward gaps mix decoding variation with
different policy trajectories and cannot isolate a decoder effect.

The training runtime paths also differ: first-step raw metrics record dense
with `async_cpu=false`, and fixed/adaptive with `async_cpu=true`. All use maximum
concurrency 1. This adds an execution-path confound, even though dense still
performs full-attention decoding inside SparseSpec's engine.

## Why the same seed does not give the same sampled answers

The adapter reseeds through `setup_seed(seed)` once per generation call. It does
not assign a common random draw to each logical output token across algorithms.
In the pinned native [sampler](https://github.com/sspec-project/SparseSpec/blob/5c9616c9af109ecec0fdf193221d3f5be6f05922/serve/sampling/sampler.py#L147-L161),
sampling draws exponential random tensors sized to the model's forward logits,
including padded rows before clipping. Speculation changes forward shapes and
counts. Its [rejection sampler](https://github.com/sspec-project/SparseSpec/blob/5c9616c9af109ecec0fdf193221d3f5be6f05922/serve/sampling/rejection_sampler.py#L168-L200)
additionally draws acceptance uniforms and recovery-sampling randomness.
Changing sparse budgets changes acceptance and scheduling, hence subsequent RNG
consumption. The same initial RNG state therefore does not couple the final
responses across dense/fixed/adaptive modes.

Exact speculative sampling preserves a target probability distribution under
its algorithmic assumptions; it need not reproduce a dense sampler's realization
for the same seed. For example, let target probabilities for A/B be 0.8/0.2 and
draft probabilities 0.5/0.5. A shared candidate uniform of 0.6 selects A directly
under the target but B under the draft. B can be accepted with probability 0.4.
Both samplers can thus give different answers while preserving the same target
distribution: B's total probability is 0.5 × 0.4 = 0.2. This illustrates the
distinction; it does not validate the GPU implementation.

## Reward code and truncation

The inspected trainer has one arm-independent reward function. It grades the
decoded completion against the corresponding prompt answer, returning zero for
every truncated output. There is no decoder-specific reward coefficient or
reward clipping. The shared API restores prompt/sample order and the trainer
checks rollout IDs and policy versions before grading.

The first-ten-step decomposition is:

| Arm | Correct / 640 | Completed / 640 | Correct among completed |
|---|---:|---:|---:|
| Dense | 234 | 289 | 80.97% |
| Fixed | 213 | 292 | 72.95% |
| Adaptive | 163 | 206 | 79.13% |

Adaptive's lower raw reward coincides with substantially more truncation;
conditional correctness among its completed outputs is close to dense. This is
a descriptive decomposition, not proof that truncation alone caused the gap or
that conditioning on completion establishes equal quality. Samples, gradients
and policies differ. The downloaded training logs retain aggregate rewards and
metrics, not full per-response token sequences/text and rewards, so historical
training outputs cannot be independently regraded or aligned token by token.
Passing reward unit tests establishes the tested scoring rules, not the absence
of all implementation errors in historical runs.

## The frozen-model comparison is closer

The original-Qwen rollout experiment holds weights fixed and evaluates the same
eight prompts with eight samples over three repetitions:

| Arm | Correct / 192 | Raw reward | Truncated / 192 |
|---|---:|---:|---:|
| Dense | 117 | 60.94% | 48 |
| Fixed | 119 | 61.98% | 50 |
| Adaptive | 113 | 58.85% | 52 |

Fixed is 1.04 percentage points above dense; adaptive is 2.08 points below dense.
None of the 192 paired complete-response hashes match dense for either sparse
arm, yet binary rewards agree on 156 pairs for fixed and 154 for adaptive.
Different text does not necessarily imply different answer correctness.
These are only eight distinct prompts with repeated samples; treating all 192
responses as independent held-out questions would overstate the evidence.
The result does not establish distributional equality or reward equivalence.

## What is genuinely unresolved

The original-model greedy control contains repeated identical prompts within
each generation call. Dense B=1 produces one unique response per prompt group;
dense B=16 produces two unique responses for the first group and four for the
second. Fixed B=16 produces two/four; adaptive B=16 produces two/three.
These are temperature-zero outputs: stochastic RNG consumption is not an
explanation. Dense B=16 also matches only 8/16 complete responses from dense B=1,
with the first divergence at output index 31.

This proves batch/position dependence in the observed runtime, not its cause.
BF16 numerical differences, attention/GEMM kernel choices, CUDA graphs, or
metadata/KV handling need to be distinguished. We have no saved logits at the
first divergent prefix, so it is premature to call it harmless rounding or to
declare a rejection-sampling defect. Dense already exhibiting the issue means
the controller is not required to trigger it.

The malformed reloaded `fixed-step10` outputs are independently quarantined.
The pathname-dependent Qwen3 q/k normalization gate is a concrete loading
concern, but it has not been repaired and validated on GPU here. Original-model
GRPO starts from the correctly named `Qwen3-1.7B` path and updates weights in
place, so that reload-path mechanism does not explain its reward differences.

## Smallest useful follow-up

1. Validate original-checkpoint dense logits against a trusted HF reference at
   identical fixed prefixes. Compare duplicate prompts and B=1/B=16, then
   isolate CUDA graphs and asynchronous scheduling. Capture top logits and
   margins at output index 31 instead of comparing already-diverged histories.
2. Compare full-attention verification logits against those same dense-prefix
   logits, and check the sampler with controlled target/draft distributions.
   Use stochastic distribution tests, not same-seed response identity, as the
   criterion for sampled losslessness.
3. Keep weights frozen for reward comparisons across arms. Use more distinct
   prompts and repetitions before making a quality-equivalence claim; no new
   long GRPO run is needed to diagnose this issue.
4. For any further training audit, retain response IDs, token hashes, finish
   reasons, extracted answers and per-response rewards. Full token IDs/text
   should be retained for diagnostic cases if independent regrading is needed.

These are GPU follow-ups, not checks already completed. Existing timing results
remain measurements of the recorded runtime, with the exactness limitation.

## Reproduce the descriptive counts locally

From the repository root, without model weights or CUDA:

```bash
python3 tools/audit_reward_comparison.py
```

See the [original analysis](2026-12-11-separated-grpo-rollout-analysis.md) for the
broader experiment scope and all checkpoint-validity limitations.
