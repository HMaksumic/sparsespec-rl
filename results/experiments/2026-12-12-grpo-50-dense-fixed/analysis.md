# Dense versus fixed SparseSpec: completed 50-step GRPO runs

**Scope:** separate training reward/optimization sanity checks. All efficiency claims remain based on the separate frozen-checkpoint rollout jobs.

## Completion and matching

Both downloaded histories contain steps 1–50, 64 responses per step, finite losses/gradients/rewards, consistent policy handoffs and a recorded step-50 checkpoint. Successful job-exit markers in both input stderr logs: **True**.

Prompt IDs and generation settings match at every step: **True**. Each arm covers 3,200 responses and 397 distinct prompts (400 prompt occurrences). Recorded base-model/data hashes match; resumed jobs trusted those saved fingerprints rather than rehashing the files.

The common settings are Qwen3-1.7B, temperature 1, thinking enabled, 4,096 response tokens, 8 prompts × 8 samples, learning rate 1e-5, one epoch, zero KL, full-parameter FP32 training and gradient checkpointing.

## Full-history comparison

| Metric | Dense | Fixed 5% |
|---|---:|---:|
| Correct / responses | 1098 / 3,200 | 874 / 3,200 |
| Mean training reward | 34.31% | 27.31% |
| Truncated responses | 946 | 1949 |
| Truncation rate | 29.56% | 60.91% |
| Correct among completed responses | 48.71% | 69.86% |
| Mean response length | 2,408 tokens | 3,410 tokens |
| Optimizer updates | 50 | 49 |

Fixed has **7.00 percentage points lower raw reward** and **31.34 points more truncation**. It emits substantially longer responses. Every truncated response receives zero reward.

Fixed has higher observed correctness among responses that finish. This conditions on different selected subsets and does **not** establish that fixed is intrinsically more accurate or that all of its raw-reward gap is caused by truncation. The outcomes of truncated answers are unknown.

## Ten-step blocks

| Steps | Dense reward | Fixed reward | Dense truncation | Fixed truncation |
|---|---:|---:|---:|---:|
| 1-10 | 36.56% | 33.28% | 54.84% | 54.37% |
| 11-20 | 39.53% | 34.22% | 19.38% | 47.50% |
| 21-30 | 38.91% | 28.44% | 19.84% | 60.94% |
| 31-40 | 33.44% | 22.81% | 24.69% | 67.66% |
| 41-50 | 23.12% | 17.81% | 29.06% | 74.06% |

![Rewards and truncation](reward-and-truncation.png)

Both arms have lower mean reward in steps 41–50 than in steps 1–10. Fixed truncation rises strongly late in the run. Since these are fresh batches rather than a repeated held-out evaluation, the data does not establish learning improvement, convergence, or a causal explanation for the decline.

Fixed skips step 34: each prompt group has constant rewards, so all within-group advantages and the gradient are zero, despite a nonzero aggregate reward (0.25). This is expected GRPO behavior, not a failed optimizer update. Dense has 50 updates; fixed has 49. Reported gradient norms are before clipping; dense exceeds the configured bound at steps 30 and 40, and the optimizer applies clipping.

## Provenance and interpretation limits

- These are independently trained policies, not identical weights evaluated under two decoders. Matched seeds do not force identical samples.
- Dense resumes original steps 1–10; fixed resumes its own saved steps 1–20. The histories are reconstructed from their respective `.run.json` sidecars, not stitched from failed alternative runs.
- Both use one concurrent rollout in steps 1–10 and four later. Engine memory increases from 5 to 6 GiB and prefill chunks become 64. Fixed has a separate intermediate source snapshot for steps 11–20; both latest allocations have the same source hash but run on different physical L40S GPUs. The summary records each source/host/step range.
- Source, resource settings and the bounded-memory scoring implementation changed across resumptions. This is not a byte-identical, decoder-only controlled experiment.
- One training seed per arm, repeated prompts, adaptive policy updates, no held-out evaluation and unresolved native decoding exactness limitations prevent significance/equivalence/generalization claims.
- The score-sharing arm is not included until its completed results are downloaded. No synthetic smoke rewards enter this comparison.

## Evidence and reproduction

This directory contains compact merged step records and copied original run sidecars in `dense/` and `fixed/`, plus `summary.json` and hashes/locations of all downloaded inputs in `input-provenance.json`. Full stdout and losslessly compressed stderr are in `logs/`. Large native arrays remain in the downloaded raw training JSONL files and are not copied into this compact bundle. No weights or optimizer tensors were downloaded or inspected.

Recompute from these compact records (write to a new output directory):

```bash
uv run --no-project --with matplotlib python tools/compare_grpo_completed.py \
  --dense results/experiments/2026-12-12-grpo-50-dense-fixed/dense/steps.jsonl \
  --fixed results/experiments/2026-12-12-grpo-50-dense-fixed/fixed/steps.jsonl \
  --out /tmp/grpo-50-recomputed
```
