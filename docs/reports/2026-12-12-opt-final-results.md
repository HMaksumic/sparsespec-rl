# opt_final results, checked against the pre-registered predictions

Run: `results/opt_final/20261211-1215`. It has 4 blocks × 6 arms (dense, base, gp, gp_s2, gp_s4, gp_s7) at batch 256,
and all 24 cells finished. The predictions are in `docs/decisions/2026-12-11-opt-final-predictions.md`, written before
any of this data was analysed.

The jobs were preempted on mit_preemptable at 23:37 and requeued, so cells ran on three nodes: node3300 (17 cells),
node5001 (2) and node4300 (6). Every sharing arm ran on the same node as `gp` in its block. Only rep1 and rep4 also have
`base` on that node.

Reproduce:

```
R=results/remote/engaging/results/opt_final/20261211-1215
python scripts/analyze_opt.py $R
python scripts/analyze_cost.py $R
python scripts/analyze_quality.py $R --gt results/remote/engaging/data/dapo_gt_seed0_1.json
```

## Cost model: all predictions hold

Verification cost per verify-KV token, mean over 4 cells (sd):

| Arm | L | Predicted | 95% PI | Measured |
|---|---|---|---|---|
| base | 28 | 50.3 | 45.9–54.7 | 51.0 (0.5) |
| gp | 28 | 50.3 | 45.9–54.7 | 47.1 (0.2) |
| gp_s2 | 15 | 39.7 | 35.4–43.9 | 38.4 (0.5) |
| gp_s4 | 9 | 34.8 | 30.6–39.2 | 34.7 (0.1) |
| gp_s7 | 6 | **32.4** | 27.8–36.9 | **32.5 (0.3)** |

L = 6 was out of sample, and the prediction lands within 0.1 ns. The paired difference c(gp) − c(gp_s7) is 14.5 ns
(per block 14.7, 14.6, 13.9, 14.9), against a predicted 17.9 [14.1, 21.7]. That is inside the interval but near its
low end. The reason is that `gp` itself costs 3.9 ns less than `base` at L = 28: the finer graphs pad less, and the
original fit was made on runs that mixed graph settings. Refit on the opt_final gp arms alone (16 cells):
a = 28.6 ns, b = 0.66 ns per scoring layer, bootstrap 95% CI [0.64, 0.67]. This sits at the low end of the earlier
[0.64, 0.99].

## Throughput

Gain in rollout throughput (committed tokens per wall second):

| Comparison | Pairs that qualify (same block, same node) | Mean gain | 95% t-interval |
|---|---|---|---|
| **gp_s4 vs base (primary)** | rep1 +20.8%, rep4 +16.1% (n = 2) | +18.5% | [−11.4, +48.3] |
| gp_s4 vs gp (sharing alone) | +16.2, +13.7, +10.8, +12.6 (n = 4) | **+13.3%** | [+9.7, +16.9] |
| gp_s2 vs gp | +10.9, +10.5, +6.2, +6.5 | +8.5% | [+4.5, +12.5] |
| gp_s7 vs gp | +20.2, +17.7, +14.8, +18.2 | +17.7% | [+14.2, +21.3] |
| gp_s7 vs gp_s4 | +3.5, +3.5, +3.6, +5.0 | +3.9% | [+2.7, +5.1] |
| gp vs base | +3.9, +3.2 (n = 2) | +3.5% | [−0.9, +8.0] |

The primary endpoint as pre-registered has only 2 qualifying pairs, so its t-interval with 1 degree of freedom is
uninformative. This shortfall comes from the preemption, not from the result. The two pairs agree, and the evidence
that does not depend on the pairing rule is clear:

- Unpaired within node3300, gp_s4 is +18.6% over base, 95% CI [+13.3, +24.1], Welch p = 0.004. This uses 3 runs per
  arm: base 8,076/8,155/8,099 and gp_s4 9,757/9,699/9,405 tok/s.
- Sharing alone (gp_s4 vs gp) is the comparison that is same-node in every block. It gives +13.3% [+9.7, +16.9].

This is a supplementary analysis, not the pre-registered one, and should be labelled that way.

The cross-node blocks are reported but not used. rep2 gives +38.2%: its base ran on node5001 at 7,019 tok/s, 13%
below the other base runs. That is below the 25% exclusion threshold, so no run is excluded.

## Qualitative predictions: both refuted

- *gp_s7 has lower acceptance than gp_s4*: refuted. Acceptance is 77.2% for gp_s7 and 76.8% for gp_s4. In order:
  gp 79.5%, gp_s2 78.4%, gp_s4 76.8%, gp_s7 77.2%. Acceptance stops falling after groups of 4.
- *gp_s7 is no faster than gp_s4*: refuted. gp_s7 is +3.9% [+2.7, +5.1] faster, consistent across all 4 blocks. In
  this setting the most aggressive sharing tested is the fastest, and the curve has not turned over by S = 7.

## Quality

Paired by problem against base, with 95% bootstrap CIs:

| Arm | Accuracy diff (pts) | Length diff (tokens) |
|---|---|---|
| gp | +1.2 [−0.4, +2.7] | +77 [−46, +199] |
| gp_s2 | +1.6 [−0.1, +3.2] | +27 [−108, +158] |
| gp_s4 | +1.1 [−0.8, +3.1] | +104 [−31, +245] |
| gp_s7 | +1.2 [−0.8, +3.3] | +49 [−85, +173] |
| **dense** | **−13.5 [−18.8, −8.6]** | **+257 [+94, +426]** |

Every speculative arm matches base. **Dense does not.** Its accuracy is 46.7–48.8% in all 4 blocks, against
59.4–61.9% for base. The earlier dense reference shows the same gap: in `controller_v2/20261201-v2`, dense scores
30.3% against 43.7–44.8% for the three sparse arms.

Exact speculative sampling should make these equal at temperature 1. So either the dense path or the speculative path
does not sample from the model's temperature-1 distribution. SparseSpec's `RejectionSampler` is the standard vLLM
implementation. That is not yet a diagnosis, because the target and draft probabilities feeding it come from
different code than dense decoding uses.

**This is open.** It does not affect comparisons among the speculative arms (all against base). It does affect any
claim that compares with dense, including the S3R reproduction's speedup over dense and "outputs match the target
model".

### Follow-up: dense_check (`results/dense_check/20261212-1124`)

Same 64 problems (prompt seed 0), temperature 1, min budget 192. Scored with `scripts/analyze_quality.py`.

| Cell | What changes vs opt_final dense | n | Accuracy | vs base (paired) |
|---|---|---|---|---|
| dense_b16 | batch 16, so no KV offloading | 256 | 52.3% | −8.6 [−15.0, −2.1] |
| base_b16 | speculative, batch 16 | 256 | 65.2% | +4.3 [+0.9, +7.6] |
| dense_eager | CUDA graphs off (batch 256, as opt_final) | 512 | 49.0% | −11.9 [−17.7, −6.4] |

dense_b16 against base_b16, paired by problem: **−12.9 pts [−19.9, −5.5]**. That is the same size as at batch 256.
Dense answers as often (82.4% vs 78.5%) but is right less often when it answers (63.5% vs 83.1%).

So the gap is not offload/restore, not batch size and not CUDA graphs. dense_eager ran with
`enable_cuda_graph: False` on all 512 requests (1045 s). Every dense cell goes through `BaseScheduler`, and every
speculative cell goes through the speculative scheduler. The HF reference (`hf_reference.py`, plain transformers
sampling at T=1) decides which of the two samples the model's distribution.
