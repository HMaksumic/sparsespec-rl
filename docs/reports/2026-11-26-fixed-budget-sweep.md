# Fixed-budget sweep: SparseSpec on one H200

*Run 2026-11-26, results `results/sweep_fixed/20261126-1759` on Engaging.*

> **Update 2026-11-27:** following this sweep, s = 0.20 was dropped and the KV pool raised from 464K to 785K
> tokens for every config ([decision](../decisions/2026-11-27-drop-s020.md)). The large-batch numbers below were measured
> at the old 464K pool and are being rerun.

## Summary

- **SparseSpec's speedup over dense grows with batch size:** +1.8% at B=32, +27.6% at B=128 and
  +34.7% at B=256 (best budget at each B). At B ≥ 128 these runs were bound by a capped KV pool that also limits
  dense, so the large-batch speedups are likely overstated (see Caveats).
- **s = 0.05 is the best fixed budget at B=128 and B=256, and within 1.0% of the best at B=32.**
  Tuning one fixed `s` (config C) would gain at most about 1% over the default (config B).
- **Acceptance depends on `s`, not on batch size:** about 75.5% at s=0.03, rising to 88.8% at s=0.20,
  nearly constant across B. A larger budget costs more per draft step than its extra acceptance pays back.
- **At B=32, speculation barely helps:** dense matches the best budget within 2%, and s=0.20 is slower than dense.
- **Run-to-run variation reached 15% at B=128**, larger than most gaps between budgets. At B=32 and B=256
  repetitions agree within about 1% (one pair at 5%).

Implication: at the level of whole runs, the headroom for choosing among budgets is about 1%. The case for an
adaptive controller rests on dynamics within a rollout (the active batch shrinking into a long tail, where dense
or a larger `s` may win). This sweep cannot see those, because every response hit the length limit.

## Setup

| Item | Value |
|---|---|
| Hardware | 1× NVIDIA H200 SXM (141 GB), driver 595.112.07; nodes node4600, node4800 (mit_preemptable) |
| Software | SparseSpec `5c9616c`, torch 2.8.0+cu128, transformers 4.57.1; harness commit `8b15ab2` (dirty) |
| Model | Qwen/Qwen3-1.7B (base), bf16 |
| Workload | AIME prompts (`AI-MO/aimo-validation-aime`, run.py's own loader, no chat template), N = 2B requests |
| Lengths | clip 8,192 tokens (prompt + output); mean prompt 108 tokens |
| Sampling | temperature 0.6, seed 330 |
| Speculation | PillarAttn, k = 6, `num_min_budget` = 128, s ∈ {0.03, 0.05, 0.10, 0.20}; dense = full KV, no speculation |
| Batch sizes | max_batch_size B ∈ {32, 128, 256} |
| KV pool | `--max_mem_per_rank 54` → 464K-token pool for every config (keeps s=0.20 under SparseSpec's draft-KV assert) |
| Engine flags | CUDA graphs, async CPU, offloading admission, greedy batch policy, chunk size 2048 |
| Repetitions | 2 per cell, 30 runs; config order rotated per block |

Every run used the same weights, prompts, sampling parameters and KV pool size. All 30 runs completed on the
first attempt.

## Results

Output throughput in tokens/s (mean of 2 repetitions; spread = (max − min) / mean). Change is against dense at
the same B.

| B | Budget | Output tok/s | vs dense | Rep spread | Acceptance |
|---|---|---|---|---|---|
| 32 | dense | 5,141 | — | 0.3% | — |
| 32 | 0.03 | 5,063 | −1.5% | 1.1% | 75.9% |
| 32 | 0.05 | 5,181 | +0.8% | 0.7% | 78.4% |
| 32 | **0.10** | **5,234** | **+1.8%** | 0.0% | 83.5% |
| 32 | 0.20 | 5,003 | −2.7% | 0.9% | 89.1% |
| 128 | dense | 6,577 | — | 6.8% | — |
| 128 | 0.03 | 8,024 | +22.0% | 13.0% | 75.0% |
| 128 | **0.05** | **8,391** | **+27.6%** | 15.4% | 77.8% |
| 128 | 0.10 | 8,036 | +22.2% | 12.0% | 82.3% |
| 128 | 0.20 | 7,081 | +7.7% | 0.4% | 88.3% |
| 256 | dense | 7,171 | — | 0.1% | — |
| 256 | 0.03 | 9,503 | +32.5% | 1.0% | 75.7% |
| 256 | **0.05** | **9,662** | **+34.7%** | 0.7% | 78.1% |
| 256 | 0.10 | 9,292 | +29.6% | 4.8% | 82.9% |
| 256 | 0.20 | 8,367 | +16.7% | 0.3% | 89.0% |

Run times: 185–213 s at B=32, 326–425 s at B=128, 522–670 s at B=256. CUDA graphs covered 99.9–100% of tokens.

## Findings

1. **Speculation pays off only once decoding is memory-bound.** At B=32 the GPU has spare bandwidth for dense
   decoding, and sparse drafting saves little. At B=128 and B=256, dense throughput saturates (6,577 → 7,171 tok/s
   for twice the batch), while SparseSpec keeps scaling (8,391 → 9,662).
2. **The budget trade-off peaks at s = 0.05.** Raising `s` from 0.03 to 0.20 lifts acceptance from 75.5% to 88.8%,
   about 14% more committed tokens per round (≈ 5.5 → 6.3 with k = 6). But each draft step reads up to 6.7× more KV
   (less where the 128-token minimum budget applies), and at B ≥ 128 that cost dominates: s=0.20 is 13–16% slower
   than s=0.05.
3. **Acceptance is a property of the budget, not of the load.** At each `s`, acceptance varies by under 2 points
   across B = 32–256. A controller can treat acceptance per budget as nearly stationary within a workload, and learn
   it quickly.
4. **Tuned fixed `s` ≈ default.** Choosing the best fixed `s` per batch size (a per-B oracle) beats a fixed
   s = 0.05 by 1.0% at B=32 and by nothing at B=128 and B=256. Configs B and C will likely coincide.
5. **Dense is a real competitor at small batches.** At B=32, dense is within 2% of the best budget and beats
   s=0.03 and s=0.20. This supports the dense fallback in the controller design.

## Caveats

- **At B=128 and B=256 the runs were bound by KV capacity, not by B.** The KV pool was capped at 464K tokens for
  every config, so that s=0.20 stays under SparseSpec's draft-KV assert. SparseSpec's heartbeat lines show the
  GPU pool ~99–100% full for most of these runs, with requests offloaded to CPU memory:

  | Nominal B | Mean active batch | Requests offloaded to CPU at peak |
  |---|---|---|
  | 32 | 30–32 | 0 |
  | 128 | ~85 | ~64 |
  | 256 | ~102–106 | ~150 |

  So "B=256" ran about 100 requests at a time, swinging between ~60 and ~194. Without the cap an H200 holds about
  1.1M tokens. Dense needs no cap at all, so **the +28% and +35% speedups over dense are likely overstated**
  against a dense baseline that uses the full pool. Dropping s=0.20 (never the best budget) raises the draft-KV limit to 970K
  tokens; host memory then caps the pool at 785K (`python scripts/kv_cap.py`).
- **Noise drifts over time within a node.** At B=128, dense, s=0.03 and s=0.10 ran both repetitions on node4600 in
  the same job, yet the second was 7–14% faster; s=0.20 showed no change. So the variation is temporal (most likely
  contention from other jobs on the shared node), not node-to-node. Gaps under ~15% at B=128 are not resolved by
  2 repetitions.
- **Outputs are clip-bound.** Mean output was 8,012–8,089 tokens against an 8,192 clip, so nearly every response
  was truncated. The active batch stays full until all requests end together, which removes the long-tail phase
  where adaptation could matter.
- **The workload is not RL-shaped.** AIME problems without a chat template, cycled to N = 2B, one sample each.
  GRPO rollouts use chat-templated prompts with G samples per prompt and natural response lengths.
- **Whole-run averages only.** Stock `run.py` reports one throughput per run, so this sweep cannot show how the
  best budget changes as B and the live KV volume M change within a rollout.
- **One checkpoint.** Base Qwen3-1.7B only; RL-trained checkpoints may accept drafts at different rates.
- **Parser gap.** `total_output_tokens` failed to parse for the B=128 and B=256 sparse runs (throughput and
  acceptance parsed correctly). To be fixed in `scripts/engaging/parse_run_log.py`.

## Implications and next measurements

The adaptive controller's value will come from tracking state within a rollout, not from picking a better
constant. To test that:

1. **Profile within rollouts with per-iteration logs.** Use the adapter (`scripts/engaging/ssrl_run.py`) with
   budgets rotating every few windows, on GRPO-shaped DAPO-Math-17k batches (chat template, G = 8), at a 16K length
   limit so natural lengths and the long tail appear. Run it for the base model and an RL checkpoint
   (`jaygala24/Qwen3-1.7B-DAPO-math-reasoning` at step 1400).
2. **Measure where dense overtakes speculation as B shrinks.** The B=32 result suggests a crossover in the tail;
   the per-iteration logs give the (B, M) at which it happens.
3. **Use interleaved designs for comparisons.** Rotating budgets inside one run measures them under the same
   conditions, which sidesteps the temporal drift above. Separate whole-run comparisons need ≥ 3 repetitions at
   B=128.
4. **Report the negative result if it holds.** If per-iteration oracles also show ~1% headroom, the finding is that
   s = 0.05 is robust for this model and workload, and the dense fallback is the only lever.

## Reproduce

```bash
# on an Engaging login node, from ~/sparsespec-rl
bash scripts/engaging/submit.sh sweep_fixed --partition mit_preemptable --id <new id>
python scripts/engaging/runner.py status --plan sweep_fixed --out results/sweep_fixed/<new id>
```

Per-run results: `results/sweep_fixed/20261126-1759/cells/<tag>/result.json` (full config, git commit,
SparseSpec commit, node, GPU, seed). Table: `summary.json` and `runs.jsonl` in the same directory. `run.py`'s own
outputs for these runs (`summary.log`, `requests.json` with the generated text) landed in
`~/src/SparseSpec/serve/results/sweep_fixed/20261126-1759/` because of a relative-path bug, since fixed.
