# opt_final: predictions and analysis plan, fixed before the results

Written 2026-12-11 23:45 EST. opt_final/20261211-1215 is running (jobs 32647295 and 32647297 on node5001). At the time
of writing, only rep1_dense and rep2_base had finished, and none of their per-iteration data had been analysed.

## Cost-model predictions (verification cost per verify-KV token)

Model: c(L) = a + b·L, fitted to 8 runs from opt_ablation/20261210-2138 and opt_system/20261210-2139, with
`scripts/analyze_cost.py` → `docs/reports/figures/rollout-opt/numbers.json`. Result: a = 27.5 ns, b = 0.813 ns per
scoring layer. A bootstrap over runs gives a 95% interval for b of [0.64, 0.99].

opt_final adds the bigger KV pool and finer graphs to every sharing arm, and its runs are on a different node.
Neither change should alter the cost per KV token of verification. For L = 6 the data are entirely new: no run with
6 scoring layers was used in the fit.

| Arm | Scoring layers L | Predicted c(L) | 95% prediction interval, one run | Predicted c(28) − c(L), same block |
|---|---|---|---|---|
| base | 28 | 50.3 ns | 45.9–54.7 | — |
| gp | 28 | 50.3 ns | 45.9–54.7 | 0 |
| gp_s2 | 15 | 39.7 ns | 35.4–43.9 | 10.6 ns [8.4, 12.8] |
| gp_s4 | 9 | 34.8 ns | 30.6–39.2 | 15.5 ns [12.2, 18.8] |
| gp_s7 | 6 | **32.4 ns** | 27.8–36.9 | **17.9 ns [14.1, 21.7]** |

The model counts as refuted if the mean of gp_s7 lies outside 27.8–36.9 ns, or if the paired difference
c(gp) − c(gp_s7) lies outside 14.1–21.7 ns.

Acceptance is not predicted by the cost model. The qualitative expectation is that gp_s7 has lower acceptance than
gp_s4 (76.2% in opt_ablation), and that gp_s7's throughput is no better than gp_s4's.

## Analysis plan

- **Primary endpoint.** Rollout throughput (committed tokens / total wall_s from hook_summary) of gp_s4 vs base.
  Both are at batch 256. Report the mean of the per-rep paired ratio, with a t-interval over reps.
- **Secondary endpoints.**
  - gp_s4 vs gp: sharing alone, on top of the larger pool and finer graphs.
  - gp_s2 vs base, and gp_s2 vs gp.
  - gp vs base: the pool and graphs alone.
  - base vs dense: the S3R reproduction.
- **Pairing.** Pairs are formed within the same rep block, and only when both cells ran on the same node.
  Cross-node pairs are reported separately and not used for the primary endpoint.
- **Exclusions.** A run is excluded only for a documented node anomaly. The criterion is a dense or base cell more than
  25% slower than the same arm's median, together with an `nvidia-smi` or log sign of a fault. Every exclusion is
  listed with its reason.
- **Quality.** `scripts/analyze_quality.py`: accuracy is paired by problem against base, with bootstrap 95% CIs.
