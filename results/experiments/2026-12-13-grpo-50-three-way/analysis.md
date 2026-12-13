# Completed 50-step GRPO comparison: dense, fixed and score sharing

**Scope:** training reward/optimization sanity checks only. All efficiency claims remain based on the separate frozen-checkpoint rollout experiments.

## Verification

All three histories cover steps 1–50, including pre-restart steps reconstructed from their own saved histories. Each arm contributes 3,200 responses from 400 prompt occurrences. Losses, gradient norms and rewards are finite; policy handoffs are continuous; each final step records a saved checkpoint.

Matching prompt IDs and generation settings at every step: **True**. Recorded base-model hashes match: **True**; data hashes match: **True**. All final job logs have exit-zero markers: **True**.

The score-sharing arm is verified from every step's recorded inference summary: fixed 5% sparse drafting, sharing groups of seven, first two layers independent, source indices `[0, 1, 5, 12, 19, 25]` (six of 28 layers). This is not the adaptive-budget arm and contains no synthetic smoke rewards.

## Full-history results

| Metric | Dense | Fixed 5% | Score sharing S=7 |
|---|---:|---:|---:|
| Correct / responses | 1098 / 3,200 | 874 / 3,200 | 971 / 3,200 |
| Mean training reward | 34.31% | 27.31% | 30.34% |
| Truncated responses | 946 | 1949 | 1670 |
| Truncation rate | 29.56% | 60.91% | 52.19% |
| Correct among completed responses | 48.71% | 69.86% | 63.46% |
| Mean response length | 2,408 tokens | 3,410 tokens | 3,186 tokens |
| Optimizer updates | 50 | 49 | 50 |

Score sharing minus fixed: **+3.03 percentage points of raw training reward**, **-8.72 points of truncation**. These are descriptive differences between independently trained policies, not a controlled evaluation of the same weights.

Every truncated response receives zero reward. Correctness among completed responses conditions on different subsets; it cannot establish intrinsic accuracy or recover the unknown correctness of truncated answers.

## Ten-step blocks

| Steps | Dense reward | Fixed 5% reward | Score sharing S=7 reward | Dense truncated | Fixed 5% truncated | Score sharing S=7 truncated |
|---|---:|---:|---:|---:|---:|---:|
| 1-10 | 36.56% | 33.28% | 35.00% | 54.84% | 54.37% | 54.53% |
| 11-20 | 39.53% | 34.22% | 34.38% | 19.38% | 47.50% | 39.53% |
| 21-30 | 38.91% | 28.44% | 34.38% | 19.84% | 60.94% | 43.28% |
| 31-40 | 33.44% | 22.81% | 30.16% | 24.69% | 67.66% | 50.47% |
| 41-50 | 23.12% | 17.81% | 17.81% | 29.06% | 74.06% | 73.12% |

![Reward and truncation over matched training batches](reward-and-truncation.png)

The aggregate score-sharing advantage over fixed is concentrated earlier in training. In steps 41–50, both average 17.81% reward, with 73.12% and 74.06% truncation respectively. The full-history difference does not establish a sustained late-training advantage.

Block-to-block changes include changing prompt difficulty and changing policies. These are fresh training batches, not repeated evaluation; the curves do not establish generalization improvement or convergence.

## Update health and provenance

- **Dense:** 50 updates; skipped-update records: `[]`. Pre-clipping norm above configured bound at steps `[30, 40]`. Gradient clipping remains applied by the optimizer.
- **Fixed 5%:** 49 updates; skipped-update records: `[{"step": 34, "reward": 0.25, "nonconstant_groups": 0, "grad_norm": 0.0}]`. Pre-clipping norm above configured bound at steps `[]`. Gradient clipping remains applied by the optimizer.
- **Score sharing S=7:** 50 updates; skipped-update records: `[]`. Pre-clipping norm above configured bound at steps `[25]`. Gradient clipping remains applied by the optimizer.

- Shared training settings: original Qwen3-1.7B, eight prompts × eight samples, temperature 1, thinking enabled, 4,096 response-token cap, learning rate 1e-5, one epoch, zero KL, full-parameter FP32 training and gradient checkpointing.
- Dense/fixed begin with serial generation and change resource/scoring implementations on continuation. Score sharing starts independently from original Qwen using the newer implementation. Source hashes, hosts and step ranges are recorded in `summary.json`; these are not byte-identical deployments differing in only one switch.
- Resumed jobs reuse saved input fingerprints. Matching recorded hashes are not fresh verification of model/data files; no model weights were downloaded or inspected.
- One training seed per arm, repeated prompts and different learned trajectories do not support equivalence, significance or held-out accuracy claims. Native sampling-exactness limitations remain.
- This L40S, four-concurrent-request GRPO profile does not reproduce the teammate report's H200 batch-256 workload, larger KV pool or finer CUDA graphs. No training timing or throughput ratio is used as an efficiency result here.

## Evidence and reproduction

Per-arm compact step histories and copied original run sidecars are included, with full stdout and losslessly compressed stderr from each final allocation, input provenance, summary and checksums. Pre-restart history is reconstructed from the saved sidecars. Large raw native metric arrays remain in the downloaded training logs.

```bash
uv run --no-project --with matplotlib python tools/compare_grpo_completed.py \
  --dense results/experiments/2026-12-13-grpo-50-three-way/dense/steps.jsonl \
  --fixed results/experiments/2026-12-13-grpo-50-three-way/fixed/steps.jsonl \
  --score-sharing results/experiments/2026-12-13-grpo-50-three-way/score-sharing/steps.jsonl \
  --out /tmp/grpo-three-way-recomputed
```
