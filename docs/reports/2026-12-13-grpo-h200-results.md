# GRPO on H200: score sharing vs. fixed budget (results)

Predictions and analysis plan: `docs/decisions/2026-12-13-grpo-h200-predictions.md`, committed before the job
started. Job 32936834, node3100, two H200s, both arms at the same time, 11:05–17:05 (6 h limit). The fixed arm
finished 12 iterations and share7 finished 11; the comparison uses the 11 iterations both completed. Raw per-iteration
records are on the cluster: `~/ssrl-grpo/results/scratch/grpo-h200-{fixed,share7}-32936834.steps.jsonl`.

## Summary

- **P1 fails.** Rollout throughput, share7 vs. fixed, paired by iteration: **+2.0%, 95% interval [−5.5, +9.4]**
  (predicted +13% [+7, +20]; below +5% counts as a failure).
- **The run did not test the batch it was designed to test.** The GRPO engine admits requests with SparseSpec's
  `oracle` policy (`src/sparsespec_rl/inference/sparsespec.py`, `admit_policy="oracle"`), which admits a request
  only if prompt + 16,384 new tokens fits in the KV pool for every running request. With 569,540 KV tokens that
  is 34 requests: the heartbeat batch size was 32 on average and never above 34, in both arms, though
  `max_batch_size` was 256. KV use averaged 33% of the pool (peak 65%), and nothing was ever offloaded. The frozen
  benchmark that gave +17.7% uses the `offloading` policy, which admits up to 256 requests and swaps KV to the host;
  its batch averaged 114–119 and was ≥200 in 22% of heartbeats. The design section of the predictions ("up to 256
  concurrent requests") was wrong, and so was the claim that this run puts the benchmark's batch inside training.
- **Node neighbours moved the result more than the method did.** Share7's time per decode step dropped 15% between
  iterations 7 and 8 and stayed there; the fixed arm's did not change. The drop coincides with the end of a 32-core
  CPU-only job on node3100 (10:59–14:57). Iterations 2–7 (during that job): share7 4–12% slower; iterations 8–11
  (after it): share7 9–11% faster. This is a correlation; the cause was not tested.
- **P2 holds.** Acceptance 3.6 points lower with sharing [3.1, 4.1], widening from 2.0 at iteration 1 to about 4.
- **P3 and P4 fail.** Rollout is 52% of step time (predicted 55–80%); step time per generated token −0.6%
  [−5.2, +4.1] (predicted −4 to −14%).

## Per iteration

Throughput = committed tokens / rollout seconds. ms/step = rollout seconds / engine iterations (draft and verify).

| Iter | Fixed tok/s | Share7 tok/s | Ratio | ms/step fixed | ms/step share7 | Acc fixed | Acc share7 | Share7 rollout start |
|---|---|---|---|---|---|---|---|---|
| 1 | 4071 | 4999 | +22.8% | 5.58 | 4.46 | .786 | .767 | 11:10 |
| 2 | 4847 | 4285 | −11.6% | 4.76 | 5.17 | .795 | .764 | 11:45 |
| 3 | 4826 | 4623 | −4.2% | 4.75 | 4.78 | .792 | .755 | 12:14 |
| 4 | 4891 | 4558 | −6.8% | 4.62 | 4.83 | .791 | .761 | 12:50 |
| 5 | 4792 | 4444 | −7.3% | 4.76 | 4.98 | .785 | .749 | 13:23 |
| 6 | 4896 | 4657 | −4.9% | 4.71 | 4.79 | .789 | .747 | 14:01 |
| 7 | 4957 | 4645 | −6.3% | 4.66 | 4.83 | .799 | .755 | 14:35 |
| 8 | 4989 | 5442 | +9.1% | 4.65 | 4.06 | .798 | .756 | 15:12 |
| 9 | 5073 | 5540 | +9.2% | 4.60 | 4.07 | .795 | .761 | 15:41 |
| 10 | 5027 | 5575 | +10.9% | 4.61 | 4.07 | .795 | .753 | 16:09 |
| 11 | 5030 | 5568 | +10.7% | 4.57 | 3.95 | .802 | .760 | 16:36 |

Iteration 1 is the only one with identical weights; there the fixed arm's ms/step (5.58) is 20% above its own
later values, so it is not a clean comparison either.

## Pre-registered analysis

| Quantity | Result | Prediction | Verdict |
|---|---|---|---|
| 1. Rollout tok/s, share7/fixed, 11 pairs | +2.0% [−5.5, +9.4] | +13% [+7, +20] | P1 fails |
| 2. Iteration 1 | +22.8% | (cleanest pair) | fixed arm abnormally slow |
| 3. Step time, share7/fixed | +7.9% [+1.0, +14.8] | — | share7 generates more tokens (see 5) |
| 3. Rollout share of step time, fixed | 51.8% (51.0–54.3) | 55–80% | P3 fails |
| 4. Acceptance gap, fixed − share7 | 3.6 pts [3.1, 4.1] | 2–5 pts | P2 holds |
| 5. Step time per generated token | −0.6% [−5.2, +4.1] | −4 to −14% | P4 fails |

Not pre-registered: ms per decode step, share7/fixed, −4.1% [−10.8, +2.5]; tokens committed per step −3.8%
(5.55 vs. 5.76). The policies diverge after iteration 1: share7 generated 52.9M tokens over 11 iterations,
fixed 48.9M (truncated answers 677 vs. 956). Mean reward 0.638 vs. 0.642.

## What this means

- The run shows no measurable rollout speedup from score sharing at 34 concurrent requests on a shared node, and
  it does not test S3R's scale: the 256-request batch never happened.
- The last four iterations (+9 to +11%, ms/step −12%) suggest sharing still saves per-step work at batch 34
  when the node is quiet. That contradicts the explanation given in chat mid-run (that at batch ~32 the weights
  dominate and sharing saves nothing); four iterations after an unplanned change are not evidence either way.
- The paper's GRPO text keeps its current claim (no speedup at the L40S scale; the speedup was measured on a
  frozen policy at batch 256). Nothing from this run goes in as a result.

## A valid run would need

1. `admit_policy="offloading"` in the GRPO engine, so the batch reaches 256 as in the benchmark (host mirror of
   about 1.5 × 65 GB pinned per arm; the job already requests 440 GB).
2. A quieter node: `--exclusive`, or at least more CPUs per arm than 4, since a CPU-only neighbour coincided with
   a 15% swing in one arm.
3. New predictions written before it starts.
