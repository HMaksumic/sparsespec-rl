# Plan: reproduce S3R's rollout results, then add the adaptive-s controller

*2026-11-27. Reference: He et al., "S3R: Fast and Faithful RL Rollouts via Self-Sparse Speculative Decoding",
arXiv 2610.13202v2. Same engine (SparseSpec, Zhao et al. 2025), model (Qwen3-1.7B), s = 0.05, k = 6, DAPO-Math-17k.*

## Why

Our evaluation (`results/eval_adaptive/20261127-1058`) found speculation +41–53% over dense on the base model but
−13–18% on the RL checkpoint, and adaptive s 4–9% *slower* than fixed s = 0.05. S3R reports 1.39× end-to-end
(1.62× rollout) on Qwen3-1.7B. The two agree once the workload is matched:

- **Our RL checkpoint is not RL-shaped in the paper's sense.** `jaygala24/Qwen3-1.7B-DAPO-math-reasoning` was trained
  with `max_response_length: 4096` on GSM8K + MATH (its `training_config.yaml`), so it answers in ~2.1K tokens.
  S3R's 1.7B run (16K cap, DAPO-Math) stays at ~6.5–10K tokens throughout (their Fig. 8a).
- **Their own cost model predicts our loss** in that short regime (Table 7: no acceptance breaks even below ~128K live
  KV tokens; ~77% needed at 256K).
- Our base-model speedups (1.47–1.60×) already match their rollout speedups (1.50–1.62×).

So the comparison that matters for the controller is in their regime. We reproduce it first, so that any gain
from adapting s is measured on a workload where speculation is the right choice to begin with.

## Settings we adopt from the paper (App. C.2)

Temperature 1.0 (no top-p/top-k), minimum draft budget 192 tokens, G = 8 samples per DAPO prompt, chat template
with thinking, 16K response cap, k = 6. Ours so far: temperature 0.6, minimum budget 128. The KV pool is unchanged
(785K tokens; m = 192 lowers the draft-KV cap to 806K, still above the host-memory cap).

## Phases

Model: base Qwen3-1.7B throughout. It is the paper's step 0 (~10K-token responses, inside their 6.5–10K
range), and its outputs are already ours. The jaygala24 checkpoints are not used: they come from a different run
(4K cap, GSM8K + MATH) and are not the paper's system. No training of our own (their run is 120 steps of 2,048
responses on 8×H100).

1. **In-engine budget sweep, as in their Fig. 12 / App. F.2.3** (plan `budget_sweep`,
   `scripts/analyze_budget_sweep.py`). B = 64 requests starting at S = 8K, s ∈ {3, 5, 10,
   20, 35, 50}% and dense, temperature 1.0, EOS disabled, no KV offloading, three fixed bundles of 8K-token math
   continuations. Targets (their 1.7B step-60 checkpoint): speedup 1.469× / 1.533× / … / 1.094× and acceptance
   79.5% → 95.8% from s = 5% to 50%. Needs: an ignore-EOS switch in `ssrl_run.py`; continuation bundles generated
   once (plan `bundles`, then `scripts/make_bundles.py`) and replayed as prompts; a larger `MAX_TOTAL_DRAFT_KV_LEN` for s ≥ 0.2 (B·S·s ≈ 290K at
   s = 0.5, limit 131K), patched in memory like the scheduler hook.
2. **RL-shaped rollouts at paper settings** (plan `paper_rollout`). DAPO prompts, G = 8, 16K cap, B = 256,
   dense vs s = 0.05, 2 repetitions, plus one budget-rotation run that is the controller's calibration data at
   these settings. Target: rollout speedup ≈ 1.5–1.6× (their pooled RL steps: 1.558× at 75.7%
   acceptance, App. F.3; Table 1 rollout time 10.5 → 6.5 min).
3. **Adaptive s on top.** Refit the window model on phase 2's rotation run
   (`scripts/fit_window_model.py`), then evaluate dense / 0.03 / 0.05 / 0.10 / adaptive, 2 repetitions, evaluation
   prompts (seed 1). Before that, fix the controller's instability. Diagnosis of `eval_adaptive/20261127-1058`:
   decision time is negligible (0.1–0.2% of wall time); the losses come from *which* budget it settles on. The
   same cell settles on different budgets in different repetitions (base B=64: rep 1 chose s=0.03 in 61% of
   windows, rep 2 chose s=0.10 in 68%, and fixed s=0.10 is the slowest budget there, −6% vs 0.05), and it
   switches in ~12% of windows. Its window model predicts the three budgets within 1–2% of each other, so noise
   in the online α and time estimates decides. Fix: keep s = 0.05 as the prior, switch only when the predicted
   gain exceeds a margin (≈ 2%) for several consecutive windows, and check the model's per-budget ranking
   against the fixed-budget runs before evaluating.

## Expectations and success criteria

Rotation profiling measured ≤ 1.1% headroom for choosing s per state, and the paper's own sweep is flat between
5% and 10%. So the realistic bar for phase 3 is: adaptive ≥ fixed s = 0.05 everywhere (no regression), with a
gain of 1–3% where the state moves through regimes. A dense fallback in the short regime is the larger lever and
is tracked separately (`sparsespec_hook.py` does not implement it yet).

## Out of scope

End-to-end GRPO training throughput (their 1.39×; needs veRL on 8 GPUs), the vLLM AR baseline (we compare
against SparseSpec's own dense mode, as their Fig. 12 does), their KV-aware AIMD admission scheduler, and task
accuracy.
