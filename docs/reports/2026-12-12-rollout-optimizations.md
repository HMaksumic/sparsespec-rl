# Early score-sharing and engineering ablations

This dated report describes the exploratory ablations and preserves their
original measurement context. The [final comparison](2026-12-12-opt-final-results.md),
[confirmatory replication](2026-12-13-opt-confirm-results.md) and
[final paper](../final-paper.pdf) supersede the pending-work notes below.

*Course project report, 2026-12-12. Qwen3-1.7B on one NVIDIA H200 (MIT Engaging). Engine: SparseSpec `5c9616c`,
patched at runtime. Baseline: S3R (He et al., arXiv 2610.13202), reproduced on our hardware.*

## Summary

- **Result.** On S3R's rollout workload, our system generates rollouts **13–19% faster than S3R's configuration**,
  measured on the same node. All 8 clean full-system runs (9,254–9,811 tok/s) were faster than all 4 stock runs
  (7,393–8,239 tok/s); the slowest full-system run beat the fastest stock run by 12%. A batch of 512 rollouts
  takes 474 s instead of 586 s (−19%).
- **Main contribution: score sharing.** SparseSpec picks each layer's draft tokens from attention scores that a
  second kernel recomputes during verification, in every layer. This doubles the verification cost per KV token
  (50 ns, against 25 ns for dense decoding). We compute the scores in a few source layers only (9 of 28) and reuse
  each source layer's selection in its neighbours. Verification cost falls to 35 ns per KV token, exactly as a
  per-layer cost model predicts. Draft acceptance drops from 79.4% to 76.2%, a smaller loss than the time saved.
- **Two supporting fixes.** A larger KV pool (+24% tokens, by capping a host-memory mirror that PyTorch rounds up to
  a power of two), and finer CUDA-graph sizes (padding 31% → 10%).
- **Outputs are unchanged.** Verification is exact, so only speed should change. Measured: answer accuracy
  within ±1 point of stock for every configuration (all 95% intervals include 0), same response lengths and
  truncation rates. In greedy decoding, changing only the drafts perturbs outputs far less than batch shape
  perturbs dense decoding against itself.
- **Novelty.** Reusing token selections across layers is known for sparse attention (TidalDecode, OmniKV,
  IndexCache). Choosing draft tokens from verification scores is known for self-speculative decoding (SparseSpec,
  SparseSpec-L). We found no work that combines them, i.e. that shares verification-derived draft selections
  across layers to cut verification cost.
- **Negative results** that shaped the project: adapting the sparsity budget s has +0.6% headroom; tuning the draft
  length k is inconclusive (≤5%); a batch of 384 is 4% slower than 256.

**Still running** (queued on the cluster, results to be added): one job measuring the recommended configuration
(pool + graphs + sharing every 4 layers at batch 256) against stock and dense in 4 same-GPU blocks, including a
sharing stride of 7. See [Pending](#pending).

## 1. Background

**RL rollouts.** In GRPO-style RL training, each step samples several responses per prompt from the current
policy (here 64 prompts × 8 = 512 responses of up to 16K tokens), scores them, and updates the policy. Generation
("rollout") dominates the step: about 73% of step time, as implied by S3R's numbers (Section 8).

**Sparse self-speculative decoding (SparseSpec / S3R).** The model drafts k = 6 tokens using sparse attention over
a small subset of its KV cache (s = 5% of the context, at least 192 tokens), then verifies all drafts in one pass
with full attention. Accepted tokens follow the exact target distribution, so outputs keep the policy's
distribution while most decoding steps read only 5% of the KV cache. S3R applies this to RL rollouts and reports
1.62× faster rollouts and 1.39× faster end-to-end training on Qwen3-1.7B.

**How draft tokens are chosen (PillarAttn).** After attention in the verify pass, every layer runs a second kernel
that reloads Q and K and writes the attention scores out; a top-k over these scores picks the tokens that layer
attends to in the next draft round. This happens in all 28 layers, for every verified KV token.

## 2. Setup

| Item | Value |
|---|---|
| Model, data | Qwen3-1.7B (base); DAPO-Math-17k, 64 prompts × 8 samples, chat template, thinking on |
| Sampling | temperature 1.0, 16,384-token cap (prompt + response); mean response ~9.1K tokens, ~21% truncated |
| Speculation | k = 6, s = 0.05, minimum draft budget 192 (S3R's settings) |
| Engine | SparseSpec `5c9616c`, offloading admission, batch ≤ 256, CUDA graphs on, asserts off |
| Hardware | 1× H200 (141 GB), 16 CPU cores, 200 GB host memory per job (MIT Engaging) |
| Metric | committed tokens / wall time over the whole rollout (what an RL step waits for) |

All runs use the same 512 requests (prompt seed 0). Within a block, all configurations run back to back on one
GPU; Engaging nodes differ by up to ~10% in speed, so gains are computed within a node where possible.

## 3. Starting point: S3R reproduces, adaptive control does not help

**Reproduction (2026-11-27).** At these settings stock SparseSpec runs at 8,236 tok/s against 5,203 tok/s dense:
**1.58× throughput, 1.62× rollout time**, matching S3R's 1.558× and 1.62×, at 79.6% acceptance (paper: 75.7–79.5%).

**Adapting s.** The project's original goal was a controller that adapts the sparsity budget s per batch state.
Measured at matched states (648 rotation cycles over s ∈ {0.03, 0.05, 0.10}), the best budget per state gains only
**+0.6%** over fixed s = 0.05, below run-to-run noise (1–1.5%). Our first adaptive controller was slower than fixed s = 0.05 in 7 of 8 runs (by up to 13%), because noise
in its online estimates drove it to s = 0.10, the slowest budget. A second version that only switches on a
confident predicted gain never switched.

**Adapting k.** A sweep over k ∈ {4, 6, 8, 10, 12} (2 runs each): on matched states k = 8–10 looked 3–5% better than
k = 6, but at the run level the two repetitions disagree (−0.2% and +9.6% for k = 8), because they ran on nodes of
different speed. We report this as inconclusive.

So the budget knobs had little headroom, and we profiled where the time goes instead.

## 4. Where the time goes

From per-iteration logs (~63K iterations per run), fitted with a linear model of iteration time on the KV tokens
read by verifying and drafting requests (fit on 32-iteration windows, R² ≈ 0.99 on clean runs):

| | Cost per KV token | Share of wall time |
|---|---|---|
| Dense decoding attention | 24.9 ± 1.0 ns | — |
| Stock verification (attention + score kernel + top-k, every layer) | 50.3 ± 2.4 ns | 43% |
| Stock drafting (sparse attention) | 25–35 ns per sparse KV token | 7–9% |

Verification reads every KV token at roughly **twice** the dense cost, and it is the largest single item in the
iteration. The extra half is the score kernel, which reloads Q and K in every layer.

Two further observations:
- **The KV pool runs full.** For 58% of wall time (64–191 active requests) the pool is 95–99% occupied and requests
  are swapped to host memory and back (~2,400 times per run). The pool was capped at 785K tokens: SparseSpec mirrors
  1.5× the pool in pinned host memory, PyTorch rounds pinned allocations up to a power of two, and a larger pool
  would need a 256 GiB allocation. Peak use of that mirror in our runs was ≤ 22%.
- **CUDA graphs are padded.** Graphs exist for 12 token counts; each iteration pads up to the next one, wasting 31%
  of captured tokens.

## 5. Optimizations

All are applied in memory when the run starts (`src/sparsespec_rl/optim.py`, enabled per run through `SSRL_OPTS`);
SparseSpec itself is not forked. 159 unit tests cover them.

**5.1 Score sharing across layers (the main change).** Layers are grouped; layers 0–1 keep their own selection,
the rest form groups of S consecutive layers whose middle layer is the source. Only source layers run the score
kernel and top-k; the other layers in the group draft from the source layer's selected tokens. With S = 4, 9 of 28
layers compute scores (S = 2: 15; S = 7: 6). Implemented by patching three methods of SparseSpec's cache class:
attention always runs, scores are written only for source layers into a compact buffer, and the top-k runs on
that buffer and broadcasts its indices to every layer. Verification itself is untouched, so the output
distribution is unchanged; only which tokens the draft reads changes.

**5.2 Larger KV pool.** Cap the host mirror at 127 GiB (1.19M tokens, 1.25× the new pool) instead of 1.5× rounded up
to a power of two. GPU memory, not host memory, then bounds the pool: **766K → 949K tokens (+24%)**. The fixed
verification buffer grows from 256K to 512K tokens to match, and a guard raises an error if either fixed-size
buffer would overflow (SparseSpec only asserts this, and asserts are off in timed runs).

**5.3 Finer CUDA graphs.** Capture 20 token counts instead of 12 (adding 48, 96, 160, 192, 224, 320, 448, 576).
Padding falls from 31% to 10%, at ~3 GiB of extra graph memory (headroom 39.8 → 36.7 GiB).

**5.4 Batch 384 (rejected).** More concurrent requests per pool, with graphs up to 1,024 tokens.

## 6. Results

### 6.1 Throughput

![Rollout throughput per configuration](figures/rollout-opt/throughput.png)

| Configuration | Runs | tok/s (mean) | Range | Rollout time | Acceptance | GPU headroom |
|---|---|---|---|---|---|---|
| Stock SparseSpec (S3R setup) | 4 | 7,996 | 7,393–8,239 | 586 s | 79.4% | 39.8 GiB |
| All, sharing /2, B = 256 | 3 | 9,472 | 9,333–9,732 | 490 s | 78.6% | 16.1 GiB |
| All, sharing /2, B = 384 | 3 | 9,313 | 9,254–9,349 | 505 s | 78.7% | 8.0 GiB |
| **All, sharing /4, B = 384** | 2 | **9,798** | 9,784–9,811 | **474 s** | 76.9% | 7.5 GiB |

"All" = larger pool + finer graphs + score sharing. Same-node comparisons (node5200, stock 8,239 tok/s): sharing /2
at B = 384 **+13.0%**, sharing /2 at B = 256 **+13.4%**, sharing /4 at B = 384 **+18.9%**. Against the mean of all
stock runs the gains are +16.5%, +18.5% and +22.5%.

Relative to dense decoding, stock SparseSpec is 1.58× (same node, Nov 27); with our changes this becomes about
**1.8–1.9×** (1.58 × 1.13–1.19, derived, not measured in one run).

Two runs were excluded: one stock and one sharing-/4 run that ran at the same time on node5200 (05:51–06:16) and
were both ~2.6× slower in every phase, while the same jobs ran normally before and after. With them included,
the result does not change direction but the stock mean drops and the gains look larger.

### 6.2 Each optimization alone

Gain over stock in the same block (same GPU); "cross-node" marks a block that was split across two nodes after a
preemption.

| Optimization | Block 1 (node4400) | Block 2 (node4500) | Mean of runs vs stock mean |
|---|---|---|---|
| Larger KV pool | +2.8% | +11.9% | +4.2% |
| Score sharing /4 | +3.7% (cross-node) | +13.8% | +5.6% |
| Score sharing /2 | −1.0% (cross-node) | +24.0% | +8.0% |
| Finer CUDA graphs | +0.8% | +2.2% | −1.3% |
| Batch 384 | −8.9% (cross-node) | +1.2% | −6.6% |

The block-2 stock run (7,393 tok/s) was 10% below another stock run on the same node, so block-2 gains are
overstated and the per-component numbers are noisy. The robust statements are: the pool and score sharing each
help; finer graphs barely matter (attention over KV, not the padded GEMM rows, dominates iteration time); batch
384 does not help (more requests swap to host: 2,873 vs 2,405 events) and, in the combined system, halves GPU
memory headroom (16 → 8 GiB). The
recommended configuration is therefore pool + graphs + sharing /4 at batch 256; its measurement is pending.

Where the time is saved, by phase of the rollout (tok/s, share of wall time):

| | ≥192 active requests | 64–191 | < 64 (tail) |
|---|---|---|---|
| Stock | 15.8K (19%) | 7.2K (58%) | 4.1K (23%) |
| Larger pool alone | 14.8K (28%) | 6.5K (63%) | 2.4K (10%) |
| All, sharing /4 | 17.4K (27%) | 7.9K (60%) | 2.8K (13%) |

The larger pool keeps more requests on the GPU through the middle of the rollout, so the slow tail shrinks from 23%
to 10–13% of wall time. Score sharing makes every phase with verification work faster.

### 6.3 Why score sharing works

![Verify cost per KV token](figures/rollout-opt/verify_cost.png)

Verification cost per KV token falls linearly with the number of layers that compute scores:
**27.5 + 0.81 ns × layers** (8 runs). At zero layers this predicts 27.5 ns, close to the measured cost of dense
attention (24.9 ns); each score layer adds 0.81 ns, so the score kernel in all 28 layers costs ~23 ns per KV token,
almost as much as the attention itself.

| Layers computing scores | Predicted (ns) | Measured (ns) | Acceptance |
|---|---|---|---|
| 28 (stock) | 50.3 | 50.3 ± 2.4 (4 runs) | 79.4% |
| 15 (sharing /2) | 39.7 | 39.6 ± 2.5 (2 runs) | 78.3% |
| 9 (sharing /4) | 34.8 | 34.9 ± 2.0 (2 runs) | 76.2% |
| 6 (sharing /7) | 32.4 | pending | pending |

Back-of-envelope for sharing /4: verification is 43% of wall time and gets 31% cheaper per token, saving ~13% of
time; acceptance falls from 79.4% to 76.2%, which costs ~4% more iterations; net ≈ +9%, which matches the measured
+5.6 to +13.8%. Sharing more aggressively trades acceptance for verify cost; the stride-7 run will show where that
trade stops paying.

### 6.4 Outputs are unchanged

![Answer accuracy relative to stock](figures/rollout-opt/quality.png)

Speculative decoding with exact verification samples from the model's own distribution whatever the draft does, so
the optimizations must not change accuracy or length. Answers were scored against DAPO ground truth (last
`Answer:` line after `</think>`), paired by problem, 95% bootstrap intervals over the 64 problems:

| Configuration | Rollouts | Accuracy | vs stock (pts) | Mean length | Truncated |
|---|---|---|---|---|---|
| Stock | 2,048 | 62.2% | — | 9,128 | 21.3% |
| All, sharing /2, B = 256 | 1,536 | 62.4% | +0.3 [−1.5, +2.2] | 9,051 | 20.4% |
| All, sharing /4, B = 384 | 1,024 | 61.2% | −0.9 [−3.4, +1.4] | 9,075 | 20.8% |
| Score sharing /4 alone | 1,024 | 61.6% | −0.5 [−2.7, +1.6] | 9,107 | 21.0% |
| Larger pool alone | 1,024 | 61.3% | −0.8 [−3.1, +1.6] | 9,119 | 22.0% |

Every accuracy interval includes zero; mean lengths differ by at most 125 tokens (~1%), and every length interval
includes zero too.

**Greedy exactness.** With temperature 0, speculative output should equal dense greedy output token for token.
It never does exactly, but neither does dense decoding against itself: bf16 kernels round differently for
different batch shapes, and greedy decoding turns a flipped near-tie into a different continuation. Two greedy
runs on DAPO prompts (outputs ~1,900 tokens):

| Pair | Prompts identical | First divergence |
|---|---|---|
| Dense batch 1 vs dense batch 8 (Dec 1) | 0 / 8 | tokens 12–567 |
| Stock sparse vs dense batch 8 (Dec 1) | 0 / 8 | the same positions as the row above, 7 of 8 |
| Stock sparse, budget rotation vs fixed s (only drafts differ, Dec 1) | 6 / 8 | after token 1,743 |
| Dense batch 1 vs dense batch 16 (Dec 11) | 0 / 16 | tokens 11–367 |
| Sharing /2 vs sharing /4 (only drafts differ, Dec 11) | 0 / 16 | 15 of 16 after token 1,087 |
| Sharing (with finer graphs) vs stock sparse (Dec 11) | 0 / 16 | from token 4 |

Changing only the drafts (rotation, or the sharing stride) moves greedy outputs far less than changing the batch
shape moves dense decoding, which is what exact verification predicts. The early divergence between the sharing
runs and stock appears in sharing /2 and /4 at the same positions (12 of 16), so it comes from what both share:
the finer CUDA graphs, which change the padded matrix shapes and hence the rounding. We did not run the control
that would confirm this directly (stock with finer graphs, no sharing). The distributional check above (accuracy,
length) is the stronger evidence that outputs are unchanged.

### 6.5 Overheads

Our runtime hook (logging, guards) costs 0.7–1.0% of wall time. Score sharing needs no extra memory; the larger
pool uses GPU memory that was idle (headroom 40 → 16 GiB at batch 256).

## 7. Relation to prior work

| Work | Shares selection across layers | Self-speculative draft | Selection from verify scores |
|---|---|---|---|
| TidalDecode (ICLR 2025, arXiv 2410.05076) | yes (2 selection layers) | no | no (plain decoding) |
| OmniKV (ICLR 2025) | yes (filter layers) | no | no |
| IndexCache (arXiv 2603.12201) | yes (shared indexer layers) | no | no |
| SparseSpec / PillarAttn (arXiv 2512.01278) | no (per layer) | yes | yes |
| S3R (arXiv 2610.13202) | no (per layer, per KV head) | yes | yes |
| SparseSpec-L (arXiv 2607.27735) | no (per layer, per head) | yes | yes |
| DFly2 (arXiv 2611.34776) | paired draft/target layers | no (trained drafter) | partly |
| **This work** | **yes (source layers)** | **yes** | **yes** |

The cross-layer mechanism is TidalDecode's and IndexCache's observation (adjacent layers select 70–100% of the same
tokens) applied in a new place: inside the draft of sparse self-speculative decoding, where a wrong selection costs
only acceptance, never correctness. Our contribution is that application, the cost model showing why it pays
(verification, not drafting, is the cost to cut), and its evaluation on RL rollouts. The literature search was
targeted (nine papers read in full), not exhaustive.

## 8. Projected effect on training

We measured rollouts only. S3R's own numbers (1.62× rollout → 1.39× end-to-end) imply rollouts are 73% of a dense
training step. Applying Amdahl's law with our rollout speedup over dense (1.62 × 1.13–1.19 = 1.83–1.93×) gives
**1.50–1.54× end-to-end**, i.e. **~8–11% faster training than S3R**. This is a projection, not a measurement.

## 9. Limitations

- **One baseline per node.** Same-node comparisons for the full systems rest on one clean stock run on node5200.
  The pending same-GPU run (4 blocks) replaces these with paired estimates.
- **The recommended configuration (sharing /4 at batch 256) has not been measured yet**; sharing /4 was measured
  at batch 384 and sharing /2 at both sizes (nearly equal).
- **No AIMD admission.** S3R's KV-aware admission scheduler (+5.8% in their ablation) is not in SparseSpec and not
  in our baseline. It targets the same pressure as our larger pool, so the gain over S3R's *full* system is likely
  smaller than 13–19%.
- **One model, one workload, rollouts only.** Qwen3-1.7B on DAPO-Math with ~9K-token responses. Score sharing's
  acceptance cost may differ for deeper models; S3R also reports Qwen3-8B, which we did not run.
- **Acceptance drop.** Sharing /4 costs 3 points of acceptance. Where verification is a smaller share of time
  (short contexts, small batches), the trade could turn negative.

## Pending

Queued on Engaging since 2026-12-11 12:15 (the GPU queue had ~480 waiting H200 jobs):

- `opt_final`: 4 blocks on one GPU each; per block dense, stock, pool + graphs, and pool + graphs with sharing /2,
  /4, /7, all at batch 256. Gives the headline with a confidence interval, the recommended configuration, the
  same-run speedup over dense, and the stride-7 point of the cost model.

To update this report when they finish:

```bash
bash scripts/engaging/pull_results.sh opt_final/<id>
python scripts/make_report.py --out docs/reports/figures/rollout-opt \
  --runs results/remote/engaging/results/opt_ablation/20261210-2138 \
         results/remote/engaging/results/opt_system/20261210-2139 \
         results/remote/engaging/results/opt_final/<id> \
  --dense-runs results/remote/engaging/results/controller_v2/20261201-v2 \
  --gt results/remote/engaging/data/dapo_gt_seed0_1.json \
  --exclude opt_system/20261210-2139/rep2_base opt_system/20261210-2139/rep3_full_s4
python scripts/analyze_opt.py results/remote/engaging/results/opt_final/<id>
```

## Reproduce

```bash
# on an Engaging login node, from ~/sparsespec-rl (opt_smoke gates the others)
bash scripts/engaging/submit.sh opt_smoke --parallel 1 --time 01:00:00
bash scripts/engaging/submit.sh opt_ablation --after <smoke job> --parallel 2 --time 02:30:00
bash scripts/engaging/submit.sh opt_system --after <smoke job> --parallel 3 --time 02:30:00
# locally, after pulling results
python scripts/analyze_opt.py <run>        # throughput, same-block gains, phases
python scripts/analyze_cost.py <run>       # cost per verify / draft KV token
python scripts/analyze_quality.py <run> --gt results/remote/engaging/data/dapo_gt_seed0_1.json
```

Runs: `results/opt_ablation/20261210-2138` (6 configurations × 2 blocks), `results/opt_system/20261210-2139`
(4 × 3), `results/controller_v2/20261201-v2` (dense reference), `results/exactness/20261201-control` and
`results/exact_opt/20261211-1214` (greedy exactness; run `scripts/exactness.py` on the cluster, it reads absolute
result paths).
