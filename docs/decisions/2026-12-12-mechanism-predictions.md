# Mechanism experiments: predictions, fixed before the runs

Written 2026-12-12, before any of these plans ran: probe_smoke, mech_probe, exact_b1, opt_8b and opt_overlap
(runner.py, commit 3574ba8 or later). The procedure is in docs/runbooks/2026-12-12-mechanism-jobs.md. The
opt_final predictions are in 2026-12-11-opt-final-predictions.md.

## Physical basis of the cost model (derived from model shapes, not fitted)

Qwen3-1.7B has 28 layers, 8 KV heads and head dimension 128, in bf16. Per KV token and layer, K is 2 KiB and
K+V is 4 KiB. The H200's peak HBM bandwidth is 4.8 TB/s. Both attention and the score kernel are memory-bound at
these batch sizes, so:

- **Attention.** Reads K+V in all 28 layers: 114.7 KB per token, a floor of 23.9 ns at peak bandwidth. The
  measured dense decoding attention is 24.9 ns, and the fitted intercept of c(L) is 27.5 ns.
- **Score kernel.** Re-reads K: 2 KiB per token per layer, a floor of 0.43 ns per scoring layer. The fitted
  slope b = 0.81 ns implies about 53% of peak bandwidth.

Qwen3-8B has 36 layers with the same 8 KV heads and head dimension 128, so its per-layer bytes are identical.

## 1. Kernel-level costs (mech_probe kern_* cells; scripts/analyze_kernels.py)

- **P1.1.** The score kernel costs between 0.43 and 0.81 ns per verify-KV token per scoring layer, in every
  kern_* cell. The low end is the roofline floor; the high end is the fitted b.
- **P1.2.** The per-layer score cost is the same at L = 28, 15, 9 and 6, within ±15% of the kern_base value.
  This is the linearity assumption of c(L), now tested on kernel time.
- **P1.3.** (score + top-k) / L, called b_kernel, lies in [0.64, 0.99] ns, the bootstrap 95% interval of b
  from the iteration-level fit.
- **P1.4.** The attention coefficient per verify-KV token is the same in every sparse arm within ±10%. It lies
  between 23.9 and 30 ns.
- **P1.5.** The eager cells (kern_base_eager, kern_s4_eager) agree with their graph counterparts within ±10% on
  the score and attention coefficients.

## 2. Exactness at batch 1 (exact_b1; scripts/exactness.py)

- **P2.1.** b1_s2, b1_s4, b1_s7 and b1_gp_s4 are bit-identical to b1_stock: 16 of 16 requests, every token.
  Reason: at batch 1 every verification computes 7 tokens with the same shapes and the same graph, whatever was
  drafted. The verdict is FAIL if any token differs.
- **P2.2.** These two batch-16 control pairs are reported, not scored:
  - b16_graphs vs b16_stock diverges early, within the first ~50 tokens for most requests, as greedy_s4 vs
    greedy_0.05 did in exact_opt.
  - b16_s4 vs b16_stock, sharing only, has more identical requests or later first divergences than b16_graphs.

## 3. Selection overlap (mech_probe overlap_* cells; scripts/analyze_overlap.py)

- **P3.1.** Adjacent-layer overlap is high but below 1: a mean of 0.5–0.9 at k ≈ 5% of the context.
- **P3.2.** The overlap matrices from validation prompts (seed 0) and held-out prompts (seed 1) correlate above
  0.95.
- **P3.3.** The kept overlap of the stride plans is ordered L15 > L9 > L6, the same order as acceptance (78.3% >
  76.2% > gp_s7's, from opt_final).

## 4. Overlap-chosen sources (opt_overlap; only if §3 shows a held-out gain)

opt_overlap is submitted only if the best plan's kept overlap on held-out prompts beats the middle-source plan's
by at least 0.01, for L9 or L15. If it does:

- **P4.1.** The acceptance of gp_ovl9 is higher than gp_s4's in every rep (paired), and gp_ovl15's is higher than
  gp_s2's.
- **P4.2.** Verification cost per KV token is equal within noise (|Δ| < 2 ns), since L is the same.
- **P4.3.** Throughput of gp_ovl9 is at least gp_s4's, with the mean paired ratio ≥ 1.

If the held-out gain is below 0.01, opt_overlap is not run. The conclusion is then that fixed middle sources are
already near the best contiguous grouping for this model.

## 5. Qwen3-8B (opt_8b; analyze_cost.py, analyze_kernels.py, analyze_opt.py)

- **P5.1.** For kern_8b_base, the per-layer score cost is within ±20% of the Qwen3-1.7B value, because the
  per-layer K bytes are identical. The attention cost per verify-KV token is about 36/28 of the 1.7B value.
- **P5.2.** Sharing improves throughput: s4 > base and s2 > base in mean paired ratio.
- **P5.3.** The 8B throughput gain is predicted before its sharing throughput is examined, by this protocol:
  1. From the base cells, fit the share of wall time spent verifying (f_v, analyze_cost.py).
  2. From kern_8b_base and kern_8b_s4, take c(L).
  3. Take acceptance from the s4 cells. Acceptance only, not throughput.
  4. Predicted gain = f_v · (1 − c(L_s4)/c(36)) − (acceptance-driven step increase).
  5. Write the prediction into this file, commit it, and only then compute the measured gain.

  The qualitative expectation is a gain smaller than Qwen3-1.7B's sharing-only gain, because the 8B model's GEMMs
  take a larger share of each step.

## 6. Addendum (2026-12-12, written after opt_final, before any mechanism data)

opt_final left two results the cost model doesn't explain. Both predictions below were written after reading
opt_final and before mech_probe produced any data. P3.3 stays as it was pre-registered; it is not edited.

**Groups of 7 vs 4.** opt_final measured acceptance of 77.2% for gp_s7 and 76.8% for gp_s4, and gp_s7 was faster
in all 4 blocks. P3.3 predicted kept overlap L9 > L6, the opposite of what acceptance now suggests.

- **P6.1.** If kept overlap drives acceptance, the L6 plan keeps at least as much overlap as L9 (on both seeds).
  If it does not (L9 > L6, as P3.3 says), overlap does not explain the L6 result. The next candidate is then *which*
  layers are sources: L6's sources are layers 0, 1, 5, 12, 19 and 25; L9's are 0, 1, 4, 8, 12, 16, 20, 24 and 27
  (`optim.score_share_plan`).
  The overlap matrix shows whether L6's source layers agree more with their groups' layers.

**Drafting cost.** The iteration-level fit's draft-KV coefficient is not stable. Per cell (ns per draft-KV token):
base 26.1, 26.5, 15.5 and 22.3; gp 41.5–47.7; gp_s4 31.5–35.8; gp_s7 32.7–37.1. The paper's "drafting got
cheaper" (gp 43 → gp_s4 34) holds against gp but not against base.

- **P6.2.** The fit's draft-KV coefficient is a fitting artifact, not a kernel cost. From the traces, kernel-level
  draft attention per draft-KV token (`analyze_kernels.py`, attn `draft_coef`) differs by less than 10% between
  kern_base and kern_s4. If it differs by more than 10%, drafting is genuinely cheaper under sharing, and the
  traces show which kernels account for it.

## 7. Confirmatory replication (opt_confirm; written 2026-12-13 ~00:28, before it was submitted)

opt_final paired S3R (base) with the proposed system (gp_s4) on the same node in only 2 of 4 blocks.
`opt_confirm` reruns base, gp_s4 and gp_s7 at opt_final's settings, with 5 blocks of 3 arms on **64 new problems**
(prompt seed 1). Each block fits one 90-minute job, so it runs on one node. The primary analysis is paired by block:
the ratio of throughput to the same block's base, reported as a geometric mean with a t interval on the log ratios
(analyze_opt.py). Blocks a preemption split across nodes are excluded from the primary analysis and reported apart.

- **P7.1.** gp_s4 vs base: the mean paired gain lies in [+12%, +26%] (opt_final: +18.6% unpaired; +20.8% and
  +16.1% paired), and gp_s4 is faster than base in every intact block.
- **P7.2.** gp_s7 vs gp_s4: gp_s7 is faster, and the mean paired gain lies in [+1%, +7%] (opt_final: +3.9%).
- **P7.3.** Accuracy: paired by problem, the 95% intervals for gp_s4 − base and gp_s7 − base both include 0.
- **P7.4.** Acceptance: gp_s4 and gp_s7 are 1.5–4 points below base (opt_final: base 79.6, s4 76.8, s7 77.2).

If P7.1 fails, the headline speedup is reported with opt_confirm's number, not opt_final's.

## 8. Change before mech_probe ran (2026-12-13 ~01:00)

probe_smoke (20261213-0020) halted: `smoke_kernels_eager` failed with a CUDA illegal memory access inside
SparseSpec's speculative scheduler (`RejectionSampler.parse_output`) with CUDA graphs off. `smoke_kernels_s4`,
with graphs on, recorded the score and top-k kernels, so the eager fallback is not needed. The eager cells
(kern_base_eager, kern_s4_eager) are removed from mech_probe, and **P1.5 is withdrawn untested**.

Disclosure: checking that the graph traces are usable printed the smoke cell's numbers (4K-token answers, two
10-iteration windows, not a measurement cell): b_kernel 1.05 ns, score 0.90 and top-k 0.15 ns per layer per KV
token, attention 36.5 ns. P1.1–P1.4 stand as written and are tested on mech_probe's kern_* cells.

## 9. P5.3 for Qwen3-8B, computed by the §5 protocol (2026-12-13 ~03:20, before any 8B sharing throughput was read)

Inputs. Only these were read: base cells (rep1_base, rep2_base), the two kernel probes, and the s4 cells'
acceptance. No s2 or s4 throughput, wall time or iteration fit was looked at. The s4 arm is score sharing alone on
stock SparseSpec (OPT_8B_ARMS), with 11 scoring layers of 36.

1. f_v, the share of wall time the iteration fit gives to verify-KV work in base cells (analyze_cost.py on a
   base-only view): 33.0% and 35.1%, mean **34.1%**. Verify-KV cost: 73.8 and 78.7 ns per token.
2. c(L) from the kernel traces (analyze_kernels.py): kern_8b_base: attention 36.95 ns, b_kernel 0.883 ns per scoring
   layer, so **c(36) = 68.7 ns**. kern_8b_s4: attention 39.14 ns, b_kernel 0.835 ns, so **c(11) = 48.3 ns**.
   1 − c(11)/c(36) = 0.297.
3. Acceptance: base 82.78% and 82.93% (mean 82.86%); s4 81.27%, 81.26% and 81.28% (mean 81.27%). Committed tokens
   per verify round, 1 + k·acceptance with k = 6: 5.972 vs 5.876, so s4 needs **1.6% more rounds**.
4. Time ratio s4 / base = (1 − 0.341 × 0.297) × 1.0162 = 0.913. **Predicted throughput gain: +9.5%**
   (+9.1% to +9.9% over the two base cells' f_v).

**P5.3 (registered): s4 vs base, paired by block, +9.5%; counted as holding if the measured mean is within ±4
points (+5.5% to +13.5%).** The ±4 points is the error of the same accounting on Qwen3-1.7B, where it predicted about
+9% for sharing alone on gp against +13.3% measured. P5.2 (s4 > base and s2 > base) stands as written.

Also read while computing the inputs, and recorded here for P5.1: the 8B per-layer score cost (0.83 ns score,
0.06 ns top-k per KV token) and attention 36.95 ns. The 1.7B kernel values for P5.1 come from mech_probe, which is
running.

## 10. 8B replication (opt_8b_confirm; written 2026-12-13 ~04:00, before it was submitted)

opt_8b measured s4 vs base at +9.2%, +11.5% and +11.3% per block (mean +10.7%, P5.3 holds), but only block 2 had
base and s4 on one node. `opt_8b_confirm` runs 4 blocks of base + s4 on 64 new problems (prompt seed 1), each
block sized for one job.

- **P10.1.** Paired by block over the blocks whose two cells share a node, s4 vs base lies in P5.3's band,
  +5.5% to +13.5%, and s4 is faster in every such block.
- **P10.2.** Accuracy, paired by problem: the 95% interval for s4 − base includes 0.

## 11. Overlap re-test (opt_overlap2; written 2026-12-13, after reading opt_overlap, before submitting)

opt_overlap ran. Read so far: every cell's throughput, acceptance and iteration times, and analyze_cost's verify-KV
fit. rep1_gp_s4 and rep2_gp_s4 lost 117 s and 110 s to stalls of more than 1 s (17 and 15 of them; no other cell
lost more than 8 s). Both ran at the same time on node4803, in two jobs (32902600, 32902603). Their median
iteration times were normal (9.9 and 9.3 ms), but each ran 25-35% slower overall. rep3_gp_s4 is clean, but it ran
on node4803 while rep3_gp_ovl9 ran on node4500. So P4.3 has no clean same-node pair, and the gp_s4 acceptances of
reps 1-2 come from the stalled runs. Values seen: gp_ovl9 acceptance 0.770 / 0.769 / 0.768, gp_s4 0.748 / 0.765 /
0.769. Throughput: rep3 gp_ovl9 10,168 vs gp_s4 10,151 tokens/s, on different nodes.

`opt_overlap2` reruns only those two arms, gp_s4 and gp_ovl9, with the same settings, on 64 new problems (prompt
seed 1), in 4 blocks of both arms.

- **P11.1 (P4.3 re-tested).** Paired over blocks whose two cells share a node, the mean ratio gp_ovl9 / gp_s4 is
  ≥ 1.
- **P11.2.** Our expectation from the clean opt_overlap cells: no difference. The 95% interval of that ratio lies
  within ±3%.
- **P11.3 (P4.1's L9 half re-tested).** gp_ovl9's acceptance is higher than gp_s4's in every block.

P4.3 is scored from opt_overlap2 alone. opt_overlap's stalled cells are reported, but not used for any verdict.
