# Decision: replace the window controller with an anchored one, and time the hook

*2026-11-30. Configuration D becomes `AnchoredWindowController` (v2). The hook gains a one-pass
snapshot and per-iteration timers. Two plans at the paper's settings evaluate both.*

## Decision

v2 runs s = 0.05 unless the calibrated model gives s = 0.03 a gain whose lower confidence bound
stays above 2% for four consecutive windows. It never refits its time model online, and it
drops s = 0.10. The hook now walks the active requests once per iteration instead of six times,
and it logs its own host time and the host's waits on the GPU, so controller overhead can be
reported rather than assumed.

## Why

Choosing s per state is worth about +0.6% over fixed 0.05 at paper settings (rotation run,
cross-validated), yet v1 lost 3.6–8.9% in three of four `eval_adaptive` cells and settled on
s = 0.10 for 68–69% of windows in one repetition of each base cell. Reading
`controller/window.py` explains the loss:

1. A probe lasts one window, and `observe()` skips the first window after any switch. That
   discards the probe and the switch back, so probes never teach the controller anything.
2. `refit_every` (32) is a multiple of `explore_every` (16), so every refit check lands on a
   skipped probe window. Refits are rare and randomly timed.
3. When a refit does run, it is unconstrained least squares on the controller's own choices.
   With one budget dominating, draft KV is collinear with M, so the coefficient that separates
   the budgets can land anywhere. A low value makes s = 0.10 look cheap.
4. Acceptance for budgets not being run goes stale, and there is no hysteresis.

The hook's per-iteration walk was never timed: only `decide()` was. A laptop re-implementation
put the walk at ~250–470 µs per iteration at B = 256 (it varies run to run), against
~120–210 µs per decision every eight iterations. The one-pass walk took ~40–80 µs.

v2 credits each window's acceptance to the previous window's budget. With `--async_cpu` a
request's cycle is k + 2 = 8 iterations, one window, so window w's verifications score drafts
made under window w−1's budget. A three-window probe therefore yields three windows of
acceptance data for the challenger.

## What changed

- `controller/anchored.py`: the v2 controller. `TauEstimator.update` takes a `weight`, so
  windows count by drafted tokens.
- `sparsespec_hook.py`: one-pass snapshot (`impl="fast"`, the default; `"legacy"` keeps the
  six passes for comparison); per-iteration `t_snapshot_s`, `t_observe_s`, `t_hook_s` and
  `sync_wait_s`; the same one-pass logging for dense runs.
- `ShadowController`: decides with an inner policy but runs a fixed budget, to time deciding
  without switching.
- `ssrl_run.py`: policies `anchored` and `shadow`; `SSRL_HOOK=fast|legacy|none`, where `none`
  is stock SparseSpec on the same prompts. Flags are read at their last occurrence, as argparse
  does, so v2 sees the paper's `--num_min_budget 192` rather than COMMON_FLAGS' 128.
- `fit_window_model.py --num_min_budget`: calibration files used to record 128 for every run.
- Plans `controller_v2` (none@0.05, fast@0.05, fast+v2, legacy+v1, fast dense; 3 rounds) and
  `overhead_ladder` (none@0.05, legacy@0.05, fast@0.05, shadow-v2@0.05, none dense, fast dense;
  2 rounds). Arm order is shuffled per round.

## How to run

On an Engaging login node, from the repo root:

```bash
python scripts/fit_window_model.py --num_min_budget 192 --out results/calibration/window_model_paper.json \
    results/paper_rollout/20261127-paper/cells/base_B256_rotate/attempt*/iterations.jsonl
bash scripts/engaging/submit.sh controller_v2 --parallel 3
bash scripts/engaging/submit.sh overhead_ladder --parallel 2
```

Success means: v2's paired 95% CI against fast@0.05 has a lower bound above −2.5%, it switches
in under 2% of windows and learns from at least 90% of its probe windows; legacy+v1 reproduces a
loss; the hook costs at most 100 µs per iteration at B = 256, and fast@0.05 is within 0.5% of
none@0.05 (95% upper bound under 1%).

## Costs and risks

- v2 gives up the small upside: with a 2% margin it will rarely leave 0.05, where the
  measured headroom is 0.6%. In a toy simulation (`Claude outputs/controller_analysis/`,
  mechanism only) it stayed within +0.02% to +0.16% of fixed 0.05, including with a cost model
  whose draft-KV coefficient was halved, while v1 ranged from −3.1% to +1.4%.
- Nothing has run on a GPU yet. The sync-wait timer shadows a method on a `torch.cuda.Stream`
  instance; if that assignment fails, the run records `sync_timer: unavailable` and continues.
- The `legacy` hook reproduces the old snapshot cost but not its per-iteration dataclass, so
  it slightly understates the old hook's overhead.

## How to revert

Use policy `{"type": "adaptive", ...}` (v1) and `SSRL_HOOK=legacy`. Both code paths are unchanged.
