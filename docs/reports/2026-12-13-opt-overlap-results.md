# Overlap-chosen score sources (opt_overlap, opt_overlap2; predictions §4, §11)

Runs: `results/opt_overlap/20261213-0402` (gp, gp_ovl15, gp_ovl9, gp_s2, gp_s4 × 3 blocks, prompt seed 0) and
`results/opt_overlap2/20261213-0611` (gp_s4, gp_ovl9 × 4 blocks, prompt seed 1). Qwen3-1.7B, opt_final's
workload, B = 256. The ovl arms choose source layers by measured selection overlap
(`results/calibration/share_plan_qwen3-1.7b.json`, from mech_probe), at the same number of scoring layers as the
middle-source arms: ovl15 vs s2 (L = 15), ovl9 vs s4 (L = 9). The gate passed: on held-out prompts the overlap plan
kept +0.022 (L15) and +0.020 (L9) more of each layer's own selection than middle sources.

## opt_overlap

| Block | node | gp | gp_ovl15 | gp_ovl9 | gp_s2 | gp_s4 |
|---|---|---|---|---|---|---|
| rep1 | node4803 | 8,142 | 9,657 | 9,763 | 9,372 | 6,372 * |
| rep2 | node4803 | 8,603 | 9,425 | 9,752 | 9,684 | 7,142 * |
| rep3 | node4500 (s4: node4803) | 8,826 | 9,338 | 10,168 | 9,478 | 10,151 |

Tokens/s. Acceptance:

| Block | gp | gp_ovl15 | gp_ovl9 | gp_s2 | gp_s4 |
|---|---|---|---|---|---|
| rep1 | 0.795 | 0.778 | 0.770 | 0.786 | 0.748 * |
| rep2 | 0.796 | 0.779 | 0.769 | 0.787 | 0.765 * |
| rep3 | 0.798 | 0.778 | 0.768 | 0.786 | 0.769 |

\* **Stalled cells.** rep1_gp_s4 and rep2_gp_s4 ran at the same time on node4803, in two jobs (32902600 and
32902603, 04:58–05:12). They lost 117 s and 110 s to iterations longer than 1 s (17 and 15 such iterations, up to
49 s). No other cell of the run lost more than 8 s. Their median iteration times are normal (9.9 and 9.3 ms vs 9.5
for rep3_gp_s4), but even without the >1 s iterations they reach only 7,574 and 8,622 tokens/s. Their acceptance is
also the lowest of the arm. We do not know the cause. rep3_gp_s4 is clean, but it ran on another node than its
block. So opt_overlap has no usable gp_s4 cell for P4.3, and opt_overlap2 re-tests it (§11, registered before
submission).

- **P4.1 fails.** Overlap-chosen sources at L = 15 accept *less* often than middle sources in every block (0.778 /
  0.779 / 0.778 vs 0.786 / 0.787 / 0.786). Its L9 half is re-tested as P11.3.
- **P4.2 holds.** Verification cost per KV token (analyze_cost iteration fit): gp_ovl15 38.6 vs gp_s2 38.4 ns;
  gp_ovl9 34.1 ns vs 34.7 ns for gp_s4 in opt_final. The fit for gp_s4 in this run is broken by the stalls (62 ± 51).
- **P4.3:** scored from opt_overlap2 (below). For reference, ovl15 vs s2 per block: +3.0%, −2.7%, −1.5%.

Higher kept overlap on held-out prompts did not give higher acceptance at L = 15. This agrees with P6.1 (mechanism
report): kept overlap does not explain why groups of 7 accept as often as groups of 4.

## opt_overlap2

Each block's two cells ran on one node (PLAN_KEEP_BLOCKS), and no cell had an iteration longer than 1 s.

| Block | node | gp_ovl9 | gp_s4 | ratio | acceptance ovl9 | acceptance s4 |
|---|---|---|---|---|---|---|
| rep1 | node4603 | 9,199 | 9,161 | +0.42% | 0.7538 | 0.7528 |
| rep2 | node4802 | 9,292 | 9,220 | +0.79% | 0.7522 | 0.7532 |
| rep3 | node4601 | 8,736 | 8,761 | −0.28% | 0.7545 | 0.7507 |
| rep4 | node4603 | 9,148 | 9,204 | −0.60% | 0.7530 | 0.7510 |

Paired geometric mean gp_ovl9 / gp_s4: **+0.08% (95% CI −0.92 to +1.09%)**, n = 4.

- **P11.1 holds** (= P4.3 holds), barely: the mean ratio is ≥ 1 by 0.08%.
- **P11.2 holds.** The interval lies within ±3%. Overlap-chosen sources neither help nor hurt.
- **P11.3 fails.** gp_ovl9 accepts more often in 3 of 4 blocks (+0.10, −0.10, +0.38, +0.20 points; mean +0.15).
- Verification cost: gp_s4 37.9 ± 0.9 ns per KV token. gp_ovl9 is 35.3–36.7 ns in three cells. The fit fails on
  rep3_gp_ovl9 (R² 0.90, 10 ns), so the four-cell mean (29.5 ± 13) is not meaningful.

## Conclusion

Choosing source layers by measured overlap does not beat fixed middle sources:

- At L = 15 it lowers acceptance by 0.8 points.
- At L = 9 it changes acceptance by +0.15 points and throughput by +0.1%, both within noise.

Fixed middle sources need no calibration data and are as good as any contiguous grouping we tried. Together with
P6.1, this means kept selection overlap is not what sets acceptance under sharing.

## Stalls in the other throughput runs

Prompted by the stalled cells, every cell of opt_final, opt_confirm, opt_8b and opt_8b_confirm was checked for
iterations longer than 1 s (`iterations.jsonl`, `wall_s`):

- opt_final: rep2_base lost 65 s of 655 s (23 stalls) and rep4_gp 5 s. rep2_base ran on node5001, outside the
  common-node set (node3300) that the paper's unpaired comparison uses, so the headline figures do not include it.
  It inflates the paired rep2 ratios (s4 vs base +38.2% raw, +24.4% with stall time removed).
- opt_confirm: rep4_gp_s4 lost 13 s and rep5_gp_s4 15 s. Over all 5 blocks, from iteration sums, removing stall time
  raises s4 vs base from +19.5% to +20.6% (the registered analysis, single-node blocks only, gives +20.2%). s7 vs
  base is unchanged (+25.5%). The registered figures stand, and they slightly
  understate s4.
- opt_8b: overlap_8b 37 s (a probe cell), rep1_dense 12 s, rep3_s2 38 s, rep3_s4 12 s. s4 vs base: +10.6% raw,
  +11.1% with stall time removed. opt_8b_confirm: no stalls.

None of the paper's figures changes.
