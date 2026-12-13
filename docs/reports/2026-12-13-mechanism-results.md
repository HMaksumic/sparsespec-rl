# Mechanism results: kernel costs and selection overlap (predictions §1, §3, §6)

Run: `results/mech_probe/20261213-0054`. Qwen3-1.7B, opt_final's workload. Kernel probes: 4 windows of 20
profiled iterations per cell (kern_base, kern_s2, kern_s4, kern_s7 = 28, 15, 9 and 6 scoring layers, and dense).
Overlap: per-layer top-k selections sampled every 16 iterations for 32 requests, on validation prompts (seed 0) and
held-out prompts (seed 1). The eager cells were removed before the run (§8). Figures and JSON are in
`docs/reports/figures/mech/`.

## Kernel costs (`scripts/analyze_kernels.py`)

| Cell | L | score / layer | top-k / layer | b_kernel | attention / verify-KV | draft attention / draft-KV |
|---|---|---|---|---|---|---|
| kern_base | 28 | 0.759 | 0.039 | 0.799 | 33.00 | 51.2 |
| kern_s2 | 15 | 0.733 | 0.041 | 0.774 | 30.97 | 45.8 |
| kern_s4 | 9 | 0.788 | 0.054 | 0.842 | 29.87 | 52.2 |
| kern_s7 | 6 | 0.808 | 0.033 | 0.841 | 29.12 | 54.1 |
| kern_dense | — | | | | 25.49 (dense attention per KV token) | |

All in ns per KV token. Kernel-level c(L) = attention + b_kernel · L: 55.4 (L28), 42.6 (L15), 37.4 (L9) and
34.2 ns (L6). The iteration-level fits from opt_final give 51.0, 38.4, 34.7 and 32.5 ns, the same ordering, with
the kernel values 2–4 ns higher.

- **P1.1 holds.** The score kernel costs 0.73–0.81 ns per layer per KV token in every cell (predicted 0.43–0.81).
- **P1.2 holds.** The per-layer score cost is constant within +6.5% of kern_base at L = 28, 15, 9 and 6 (±15%). The
  linearity of c(L) holds at kernel level.
- **P1.3 holds.** b_kernel is 0.77–0.84 ns (predicted interval [0.64, 0.99]).
- **P1.4 fails.** Attention per verify-KV token is not constant: it falls from 33.0 ns (L28) to 29.1 ns (L6), 13%,
  and two cells lie above the predicted 23.9–30 ns. Non-scoring layers' attention is cheaper than scoring layers',
  so part of what sharing saves appears in the attention term, not the score term.
- **P1.5 withdrawn** (§8).
- **P6.2 holds.** Kernel-level draft attention per draft-KV token is 51.2 ns (base) and 52.2 ns (s4), 1.8% apart (<10%).
  Drafting is not cheaper under sharing. The iteration fit's draft coefficient (26 → 34 → 43 ns across cells) was a
  fitting artifact, and the paper must not claim a drafting saving.

### Fixed per-step costs and the unattributed gain (added after review)

Verification-KV savings predict about +9% for sharing alone (groups of 4), against +13.3% measured. Two candidates
for the other ~4 points were checked:

- **Fixed per-step kernel cost.** The intercepts of the kernel fits (`analyze_kernels.py` now writes
  `intercept_us`) give the score and top-k time per step that does not grow with context. That is 143 + 39 = 182 µs
  at L = 28 (kern_base) and 31 + 7 = 38 µs at L = 9 (kern_s4); kern_s2 and kern_s7 give 157 µs and 31 µs. The
  ~0.14 ms saved is ~1.5% of a 9.7 ms step, about 1.5 of the 4 points. The intercepts are noisy: the attention
  fit's intercept rises from 479 to 744 µs with sharing, with two collinear-ish regressors (per-step
  corr(verify KV, draft KV) ≈ 0.51). So this is an estimate, not an attribution.
- **Scheduling.** Not the cause. opt_final swap counts are unchanged by sharing alone: gp 2,145 / 1,986 / 1,829 /
  2,205 vs gp_s4 2,212 / 1,990 / 2,132 / 1,968 per batch. The share of wall time in each phase is unchanged too (full
  27–29%, middle 58–62%, tail 10–13%). Sharing raises throughput within every phase.

The kernel traces are the breakdown of the cost. The iteration fit is the predictive model; its split of step time
between verify-KV and draft-KV tokens is not identified well enough to read the drafting coefficient.

## Selection overlap (`scripts/analyze_overlap.py`)

51,614 request samples. Mean selected k is 338 tokens.

- **P3.1 fails.** Adjacent-layer overlap averages **0.439** (lowest 0.356, layer 27), below the predicted 0.5–0.9 and
  well below the 70–100% reported for sparse attention in other settings. It falls with context length: 0.543 below
  2K, 0.432 at 2–4K, 0.416 at 4–8K and 0.407 above 8K. Non-adjacent layers overlap about 0.3–0.4, so there is
  little block structure (figure `overlap.png`).
- **P3.2 holds.** Validation and held-out matrices correlate at 0.998 (adjacent mean 0.429 held out).
- **P3.3 holds.** Kept overlap of the stride plans: L15 0.740 > L9 0.622 > L6 0.566.
- **P6.1: overlap does not explain groups of 7.** L6 keeps less overlap than L9 (0.566 vs 0.622), yet its acceptance
  is no lower (77.2% vs 76.8% in opt_final; 75.7% vs 75.2% in opt_confirm). Across plans, kept overlap is not what
  sets acceptance. How much draft quality depends on which tokens non-source layers read is an open question.

**Reading.** Drafts tolerate poor selections: a non-source layer reads tokens of which fewer than half are its own
top-k, and acceptance falls by only 1–3 points. Each layer's top-k is chosen among the whole context, but its
attention mass is concentrated in fewer tokens than k. A neighbour's selection then probably covers most of that
mass even where the sets differ. That is a hypothesis; this run did not measure attention mass.

## opt_overlap (§4)

The gate passed: on held-out prompts the best contiguous grouping beats middle sources by +0.022 (L15) and
+0.020 (L9), against the 0.01 required. The plan was written (`results/calibration/share_plan_qwen3-1.7b.json`), and
`opt_overlap` was submitted on 2026-12-13 at 04:02. Given P6.1, P4.1 (higher acceptance with overlap-chosen sources)
is now in doubt.

## Exactness at batch 1 (`results/exact_b1/20261213-0055`, `scripts/exactness.py`)

Greedy decoding, batch 1, 16 DAPO prompts, 2,048-token cap (about 29.7K output tokens per arm). A request counts
as "stop only" when the shorter output is a prefix of the longer: the two match token for token and stop 1–4
tokens apart at the cap, which is applied per verification round (up to k + 1 = 7 tokens committed at once).

| Pair | Identical | Stop only | Token divergence |
|---|---|---|---|
| b1_s2 vs b1_stock | 6 | 10 | **0** |
| b1_s4 vs b1_stock | 9 | 7 | **0** |
| b1_s7 vs b1_stock | 7 | 9 | **0** |
| b1_gp_s4 vs b1_stock | 6 | 5 | 5 (first at tokens 65, 113, 140, 309, 317) |
| control: b16_graphs vs b16_stock | 0 | 0 | 16 (from token 4) |
| control: b16_s4 vs b16_stock | 2 | 1 | 13 (one at 24, the rest from 1,185) |

- **P2.1 fails as worded (bit-identical, including length), and holds for every committed token.** With score
  sharing alone, not one token differs from stock SparseSpec in 16 of 16 requests at any group size. The only
  difference is where the output stops at the cap. With finer CUDA graphs (gp_s4), 5 requests diverge early:
  different graph buckets change the kernels' shapes and so bf16 rounding.
- **P2.2 holds.** At batch 16, finer graphs diverge early (3 requests at token 4). Sharing alone diverges later
  (13 of 16, from token 1,185 except one at 24) and keeps more requests intact.

This also explains the small spread in `hf_score` excess between arms (opt_final report). Sharing changes which
tokens are drafted, not how verification computes. At batch > 1, what changes is how requests are batched per step,
and with it the bf16 rounding.
