# opt_confirm results, checked against the pre-registered predictions (§7)

Run: `results/opt_confirm/20261213-0029`. 5 blocks × 3 arms (base, gp_s4, gp_s7), opt_final's settings
(Qwen3-1.7B, batch 256, 16K, temperature 1), on 64 DAPO problems opt_final never saw (prompt seed 1), 8 samples each.
Predictions: `docs/decisions/2026-12-12-mechanism-predictions.md` §7, committed (05ca514) before submission.

Blocks 1, 2, 3 and 5 ran entirely on one node (node4500 or node4800). Block 4 was split across the two nodes, so it
is excluded from the primary analysis, as §7 specified. Its gains (+16.8% and +24.5%) are reported for completeness.

## Throughput (`scripts/analyze_opt.py`)

| Cell | base | gp_s4 | gp_s7 |
|---|---|---|---|
| Mean tokens/s (5 blocks) | 7,652 | 9,143 | 9,605 |
| Acceptance | 78.0% | 75.2% | 75.7% |

Paired by block, single-node blocks (n=4), geometric mean with a 95% t interval on the log ratios:

| Comparison | Gain | Faster in |
|---|---|---|
| gp_s4 vs base | **+20.2%** [+15.6, +24.9] | 4/4 |
| gp_s7 vs base | **+25.8%** [+24.0, +27.6] | 4/4 |
| gp_s7 vs gp_s4 | **+4.7%** [+1.6, +7.9] | 4/4 |

## Accuracy (`scripts/analyze_quality.py`, paired by problem)

Base answers 45.3% correctly on these problems (a harder sample than opt_final's 60.9%).

| | On these 64 problems | Pooled with opt_final (128 problems) |
|---|---|---|
| gp_s4 − base | −0.1 [−1.6, +1.6] | +0.5 [−0.7, +1.8] |
| gp_s7 − base | −1.6 [−3.2, −0.1] | −0.2 [−1.5, +1.2] |

## Against the predictions

- **P7.1 holds.** gp_s4 vs base: +20.2% [+15.6, +24.9], inside the predicted [+12%, +26%]. Faster in every intact
  block, and in the split block too.
- **P7.2 holds.** gp_s7 vs gp_s4: +4.7% [+1.6, +7.9], inside [+1%, +7%].
- **P7.3 fails narrowly for gp_s7.** gp_s4's interval includes 0. gp_s7's upper bound is −0.08 points. Across the
  6 accuracy comparisons of opt_final and opt_confirm, one interval missing 0 at the 5% level is about what chance
  gives (1 − 0.95⁶ ≈ 26%). Pooled over both problem sets, gp_s7 is −0.2 [−1.5, +1.2]. The token-level check
  (`hf_score.py` over these cells, job 32893070) tests whether gp_s7's sampling deviates.
- **P7.4 holds.** Acceptance is 2.8 (gp_s4) and 2.3 (gp_s7) points below base, inside 1.5–4.

The headline replicates on new problems with node pairing: groups of 4 are 20% faster than S3R's configuration,
groups of 7 26% faster.
