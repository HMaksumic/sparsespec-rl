# Reproducing S3R's rollout speedup, and the headroom for adapting s

*Run 2026-11-27 on Engaging (1× H200). Reference: He et al., "S3R: Fast and Faithful RL Rollouts via Self-Sparse
Speculative Decoding", arXiv 2610.13202v2. Results: `results/paper_rollout/20261127-paper`, `results/bundles/20261127-paper`,
`results/eval_adaptive/20261127-1058`. Plan: [docs/decisions/2026-11-27-reproduce-s3r.md](../decisions/2026-11-27-reproduce-s3r.md).*

## Summary

- **We reproduce S3R's rollout speedup on Qwen3-1.7B.** At the paper's rollout settings, SparseSpec with s = 0.05
  generates rollouts **1.58× faster** in output throughput and **1.62× faster** in wall time than dense decoding,
  at **79.6%** acceptance. The paper reports 1.62× rollout time (Table 1) and 1.558× throughput over its RL steps
  (App. F.3). Two repetitions per config agree within 1.5%.
- **Adapting s has almost no headroom at these settings.** Measured at matched states, choosing the best budget
  per (batch, context) state gains **+0.6%** over fixed s = 0.05 (cross-validated; in-sample upper bound +1.7%).
  This is below the 1–1.5% run-to-run noise, so no controller that only picks s can show a measurable gain here.
- **Our previous adaptive controller lost 4–9% because it was unstable, not because of overhead.** The same
  workload settled on s = 0.03 in one repetition and on s = 0.10 (the slowest budget) in the other.
- **Our earlier "dense beats speculation on the RL checkpoint" result came from the checkpoint, not from RL.**
  `jaygala24/Qwen3-1.7B-DAPO-math-reasoning` was trained with a 4,096-token response cap on GSM8K + MATH, so it
  answers in ~2.1K tokens. S3R's 1.7B run (16K cap, DAPO-Math) stays at 6.5–10K tokens. In the short regime
  speculation does lose, which S3R's own cost model predicts.

The paper's in-engine budget sweep (Fig. 12) is set up and queued (plan `budget_sweep`, 21 runs); it had not
started when this report was written.

## Background

Before this work we had three results that did not fit together
([fixed-budget sweep](2026-11-26-fixed-budget-sweep.md), `eval_adaptive/20261127-1058`):

| Model | Mean response | Dense tok/s | Best fixed s tok/s | Speculation vs dense | Adaptive vs s = 0.05 |
|---|---|---|---|---|---|
| Base Qwen3-1.7B, B = 64 | ~10.6K | 4,355 | 6,381 (s = 0.05) | +46.5% | −3.6% |
| Base Qwen3-1.7B, B = 256 | ~10.6K | 4,471 | 7,142 (s = 0.03) | +59.7% | −3.7% |
| jaygala24 step 1400, B = 64 | ~2.1K | **10,881** | 9,202 (s = 0.05) | **−15.4%** | −8.9% |
| jaygala24 step 1400, B = 256 | ~2.1K | **14,676** | 13,015 (s = 0.10) | **−11.3%** | +0.8% |

*Means of 2 repetitions, temperature 0.6, minimum draft budget 128.*

S3R reports 1.39× end-to-end training throughput with the same engine (SparseSpec), model, s and k. To find out
which of our results reflect the system and which reflect our setup, we reproduced their measurements first.

## Setup

| Item | S3R paper (Qwen3-1.7B) | This reproduction |
|---|---|---|
| Engine | SparseSpec (PillarAttn) under veRL | SparseSpec `5c9616c`, stock `run.py` through our hook (`ssrl_run.py`) |
| Hardware | 8× H100, rollout replicas at TP = 2 | 1× H200, TP = 1 |
| Model | Qwen3-1.7B, trained with DAPO; 1.7B budget sweep at step 60 | Base Qwen3-1.7B (= their step 0) |
| Prompts | DAPO-Math-17k, chat template, thinking on | same; 64 prompts (seed 0) |
| Samples per prompt | G = 8 | G = 8 (512 requests) |
| Sampling | temperature 1.0, no top-p / top-k | same |
| Length limit | 16K response tokens | 16,384 tokens prompt + response (prompts are ~150 tokens) |
| Speculation | k = 6, s = 0.05, minimum draft budget 192 | same |
| Concurrency | ≤ 256 requests per replica, KV-aware AIMD admission | ≤ 256 requests, SparseSpec's offloading admission |
| KV pool | not reported | 785K tokens (capped, [decision](../decisions/2026-11-27-drop-s020.md)) |
| Baseline | vLLM AR (Table 1); same-engine AR (Fig. 12) | SparseSpec dense mode, same engine |

Base Qwen3-1.7B is the model the paper starts its training run from. Its responses average ~9.2K tokens under
these settings, inside the paper's 6.5–10K range over training (their Fig. 8a). We did not train our own
checkpoints: their run is 120 steps of 2,048 responses on 8 GPUs.

## Results

### Rollout speedup at the paper's settings

| Config | Rep | Output tok/s | Engine time (s) | Acceptance | Mean response (tokens) |
|---|---|---|---|---|---|
| dense | 1 | 5,178 | 922.0 | — | 9,325 |
| dense | 2 | 5,228 | 901.3 | — | 9,203 |
| s = 0.05 | 1 | 8,297 | 558.6 | 79.6% | 9,053 |
| s = 0.05 | 2 | 8,174 | 569.2 | 79.7% | 9,088 |
| rotating 0.03 / 0.05 / 0.10 | 1 | 8,115 | 566.9 | 80.4% | 8,986 |

*All runs on node3100, one after another. Output tok/s and engine time are `run.py`'s own figures (prefill included).*

| Metric | This reproduction | S3R paper |
|---|---|---|
| Throughput speedup over dense | **1.58×** (8,236 vs 5,203 tok/s) | 1.558× (pooled RL steps, App. F.3) |
| Rollout time speedup | **1.62×** (564 vs 912 s) | 1.62× (10.5 → 6.5 min, Table 1) |
| Draft acceptance at s = 0.05 | 79.6% | 75.7% (RL steps), 79.5% (budget sweep) |
| Run-to-run spread | 1.0% dense, 1.5% s = 0.05 | not reported |

The results match closely, even though the stacks differ: the paper used vLLM as its rollout baseline, ran
TP = 2 on H100s, and measured during training. Speculation preserves the dense distribution, so mean response
lengths agree between configs within run-to-run variation (9,070 vs 9,264 tokens).

### Headroom for adapting s

The rotating run cycles through s ∈ {0.03, 0.05, 0.10}, holding each for 4 windows (32 iterations), so every
budget is measured under nearly the same batch size and context ([analyze_rotation.py](../../scripts/analyze_rotation.py),
648 cycles).

| Policy | Throughput vs fixed s = 0.05 |
|---|---|
| Fixed s = 0.03 | +0.4% |
| Fixed s = 0.05 | 0 |
| Fixed s = 0.10 | −6.2% |
| Best s per state, chosen on held-out cycles (2-fold) | **+0.6%** |
| Best s per cycle, in sample (upper bound, counts noise as gain) | +1.7% |

States are binned by log₂ batch size and log₂ mean context. Where the cycle count is large, the best budget
differs from s = 0.05 by at most ~1–2%:

| State (batch, context) | Cycles | Best s | Gain vs s = 0.05 |
|---|---|---|---|
| B ≈ 64, ctx ≈ 8K | 146 | 0.03 | +1.8% |
| B ≈ 64, ctx ≈ 4K | 137 | 0.03 | +0.5% |
| B ≈ 32, ctx ≈ 8K | 117 | 0.03 | +1.3% |
| B ≈ 128, ctx ≈ 4K | 58 | 0.05 | 0 |
| B ≈ 256, ctx ≈ 2K | 43 | 0.03 | +0.4% |
| B ≈ 16, ctx ≈ 8K | 30 | 0.03 | 0 |
| B ≈ 1–4, ctx ≈ 8K (tail) | 4–19 | 0.03 / 0.10 | +1–14% (few cycles, noisy) |

The larger gains appear only in the last moments of the rollout, when 1–4 requests remain. Those states are
rare, and their estimates rest on a handful of cycles.

The controller's window model, refit on this run (`results/calibration/window_model_paper.json`), predicts
iteration time with RMSE 2.24 ms on a mean of 9.11 ms (25%). The fit on our earlier temperature-0.6 profiling had
RMSE 0.52 ms on 6.79 ms (8%). At 25% error the model cannot rank budgets that differ by 0.5%.

### Why the previous adaptive controller lost

Diagnosis of `eval_adaptive/20261127-1058`. Share of decision windows at each budget:

| Run | Windows | s = 0.03 | s = 0.05 | s = 0.10 | Switches | Decision time |
|---|---|---|---|---|---|---|
| base B = 64, rep 1 | 17,022 | 61% | 34% | 5% | 2,169 | 0.1% of wall |
| base B = 64, rep 2 | 16,366 | 31% | 1% | **68%** | 1,825 | 0.1% |
| base B = 256, rep 1 | 10,248 | 67% | 31% | 3% | 1,298 | 0.1% |
| base B = 256, rep 2 | 9,695 | 29% | 2% | **69%** | 1,244 | 0.1% |

Decision time is negligible. The loss comes from the choice of budget. Identical workloads settled on opposite
budgets, and twice on s = 0.10, which is the slowest fixed budget (−6.2% here). The model predicts all three
budgets within 1–2% of each other, so noise in its online estimates of acceptance and timing makes the choice.

### The short-response checkpoint

| | jaygala24 step 1400 | S3R's 1.7B run |
|---|---|---|
| Training data | GSM8K + MATH | DAPO-Math-17k |
| Response cap in training | 4,096 tokens (`max_response_length`) | 16K tokens |
| Response length at evaluation | ~2.1K tokens | 6.5–10K tokens |
| Speculation vs dense (ours) | −11% to −15% | +58% (base, this report) |

S3R's own stage-cost table (Table 7, Qwen3-8B) says speculation cannot break even, even at full acceptance,
below ~128K live KV tokens, and needs ~77% acceptance at 256K. Our step-1400 rollouts average ~70K live tokens at
B = 64 and ~280K at B = 256, at 75–77% acceptance, so the loss is what their model predicts. This regime is
real but outside what the paper measures, and adapting s does not help in it. Only a fallback to dense decoding
would, and our hook does not implement one (`sparsespec_hook.py` raises `NotImplementedError`).

## Caveats

- **Rollouts only.** We measure rollout generation, not end-to-end training. The paper's 1.39× includes actor
  updates and other step time that speculation does not shorten.
- **One model, one starting point.** Base Qwen3-1.7B only. The paper's checkpoints later in training have shorter
  responses (~6.5K by step 120) and slightly lower acceptance (their Fig. 9: later draft positions lose 3–7
  points over 100 steps). We expect a somewhat smaller speedup there.
- **Same node, two repetitions.** All Phase 2 runs ran on one node in one job. The 11-26 sweep saw up to 15% drift
  between repetitions on shared nodes at large batch sizes; here the spread was 1–1.5%.
- **Exactness is unresolved.** A greedy check (`results/exactness/20261127-0900`) found sparse and dense outputs
  diverging as early as token 12, at every budget. The paper's guarantee is distributional, and bf16 kernels
  differ between verification (k + 1 queries) and dense decoding (1 query), so this may be numerical. A
  dense-vs-dense control at two batch sizes would settle it. The matching response lengths above are consistent
  with a preserved distribution but do not prove it.
- **Different admission scheduler.** We used SparseSpec's offloading admission, not the paper's KV-aware AIMD
  scheduler, which added 5.8% in their ablation (Table 2).

## Fixes made along the way

- **`clip_length` bounds prompt + output.** `run.py` caps each request at `clip_length − len_input` tokens. Our
  budget-sweep plan first set `clip_length` to the number of tokens to generate (2,048), which is shorter than its
  8K prompts. It now uses 8,192 + 2,048. The same applies to every earlier run: "16K" meant prompt + response,
  which differs from the paper's 16K response cap by the ~150-token prompt.
- **Draft-KV buffer for large budgets.** The budget sweep's s = 0.5 drafts up to ~330K KV tokens per iteration;
  SparseSpec's buffer holds 131,072. With asserts off (as in timed runs), an overflow would go unnoticed, so the
  runner now raises `PillarCachePtr.MAX_TOTAL_DRAFT_KV_LEN` in memory, sized from the plan's worst case. The
  analysis reports the largest draft-KV load per run to confirm it.

## Next steps

1. **Budget sweep (queued).** Paper Fig. 12: B = 64 requests at 8K context, s from 3% to 50% plus dense, three
   bundles of 8K-token continuations sampled at temperature 1.0. Targets: 1.533× at s = 5%, falling to 1.094× at
   50%, with acceptance rising from 79.5% to 95.8%.
2. **Decide what the controller should adapt.** With +0.6% available, an s-only controller can at best avoid
   losing. Candidates with more headroom: falling back to dense when responses are short (the 11–15% regime above),
   and adapting the draft length k (per-position acceptance falls from ~95% to ~60% across the 6 drafts, paper
   Fig. 9).
3. **If we keep the s controller:** default to s = 0.05 and switch only when the predicted gain exceeds ~2% for
   several consecutive windows, then confirm it never loses to fixed s = 0.05.
4. **Exactness control:** dense vs dense at two batch sizes, to tell numerical divergence from a sampling bug.

## Reproduce

```bash
# on an Engaging login node, from ~/sparsespec-rl
bash scripts/engaging/submit.sh paper_rollout --parallel 2 --id <id>
python scripts/analyze_rotation.py results/paper_rollout/<id>
python scripts/fit_window_model.py --out results/calibration/window_model_paper.json \
    results/paper_rollout/<id>/cells/base_B256_rotate/attempt*/iterations.jsonl

# budget sweep: generate continuations, build bundles, then sweep
bash scripts/engaging/submit.sh bundles --parallel 1 --id <id>
python scripts/make_bundles.py results/bundles/<id>
bash scripts/engaging/submit.sh budget_sweep --parallel 2 --id <id>
python scripts/analyze_budget_sweep.py results/budget_sweep/<id>
```
