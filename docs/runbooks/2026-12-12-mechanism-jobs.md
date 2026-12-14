# Runbook: mechanism experiments (2026-12-12)

This dated runbook records the commands and preregistered sequence for the
mechanism experiments. See the [completed results](../reports/2026-12-13-mechanism-results.md)
and [current setup](../reproducibility.md) before rerunning. The predictions are fixed in
docs/decisions/2026-12-12-mechanism-predictions.md. Read them before looking at any result.

| Plan | What it shows | Cells | GPU time (est.) |
|---|---|---|---|
| `probe_smoke` | The new probe code works on a GPU. Halts on any failure. | 4 short | ~30 min |
| `mech_probe` | Layer selection overlap (2 prompt sets); kernel-level costs at L = 28/15/9/6, plus dense | 7 | ~2.5 h |
| `exact_b1` | Greedy outputs bit-identical with sharing at batch 1; batch-16 controls | 8 | ~1–1.5 h |
| `opt_8b_smoke` | The 8B code paths (36 layers, sharing, offloading). Halts on any failure. | 3 short | ~40 min |
| `opt_8b` | Qwen3-8B: dense / base / sharing over 2 and 4 layers, 3 reps; 8B overlap and kernel probes | 15 | ~8 h |
| `opt_overlap` | Conditional: overlap-chosen source layers vs middle sources at equal L, 3 reps | 15 | ~2.5 h |

Probe cells (`overlap_*`, `kern_*`, `smoke_*`) run slower than plain runs. Never compare their throughput.

## 0. State at writing (2026-12-12 ~00:30)

- **opt_final.** Done: all 24 cells finished on 2026-12-12 at 07:39. Results are in
  `docs/reports/2026-12-12-opt-final-results.md`. Dense decoding answers 13.5 points worse than every speculative
  arm; plan `dense_check` and the HF reference (§2b) find out which path is wrong. Nothing is running now, so
  pushing is safe.
- **Qwen3-8B.** Downloaded on the cluster: `$HF_HOME/hub/models--Qwen--Qwen3-8B` (16 GB).
- **New code.** The new code (commits 5758c3c … 0f39de0) is backward compatible with opt_final. The plan and its
  code path are unchanged, and the probes are off unless a cell sets `probe`. Pushing it while opt_final is queued
  is therefore safe. Results from cells that run after the push record the new repo commit.

## 1. Push the code (locally)

```bash
python3 -m pytest -q tests          # Run from the local repository root.
bash scripts/engaging/push.sh
```

## 2. Submit (on the Engaging login node)

```bash
ssh engaging
cd ~/sparsespec-rl
P=mit_normal_gpu,mit_preemptable   # as for opt_final: both partitions, requeued on preemption

bash scripts/engaging/submit.sh probe_smoke  --parallel 1 --partition $P    # note the job id -> S1
bash scripts/engaging/submit.sh opt_8b_smoke --parallel 1 --partition $P    # note the job id -> S8

bash scripts/engaging/submit.sh mech_probe --after S1 --parallel 3 --partition $P
bash scripts/engaging/submit.sh exact_b1   --after S1 --parallel 1 --partition $P
bash scripts/engaging/submit.sh opt_8b     --after S8 --parallel 4 --partition $P
```

Each `submit.sh` first runs the dry run (`runner.py check`, about 2 min). If the dry run fails, nothing is queued.
A failed smoke job cancels the jobs that wait on it (`afterok`).

### 2b. Dense accuracy gap (submit with the rest; ~2 h of runner cells + ~1-1.5 h HF)

```bash
bash scripts/engaging/submit.sh dense_check --after S1 --parallel 1 --partition $P
sbatch --partition=$P --requeue scripts/engaging/hf_reference.sbatch    # writes results/hf_reference/<job id>
```

`dense_check` reruns opt_final's 64 problems (seed 0) at temperature 1: dense and stock speculative at batch 16
(no offloading), and opt_final's dense cell with CUDA graphs off. `hf_reference` samples the same prompts with plain
HuggingFace `generate` (temperature 1, top-k/top-p off), independent of SparseSpec. It has not run on a GPU yet:
check the first lines of its log for the generation config and a `32/256 requests` progress line.

**Check progress.** Use the `<id>` that submit.sh printed (the date-time):

```bash
python scripts/engaging/runner.py status --plan mech_probe --out results/mech_probe/<id>
squeue -u $USER
tail -f logs/ssrl-mech-probe-<id>-<job>.out
```

## 3. Overlap → decide on opt_overlap (on the login node, once overlap_seed0 and overlap_seed1 are done)

```bash
python scripts/analyze_overlap.py results/mech_probe/<id>/cells/overlap_seed0 \
    --heldout results/mech_probe/<id>/cells/overlap_seed1 \
    --write-plan results/calibration/share_plan_qwen3-1.7b.json
```

The script prints the kept overlap of the middle-source and best plans for L9 and L15, on the calibration
prompts and on the held-out prompts.

- **Submit opt_overlap** only if, for L9 or L15, the best plan's held-out value exceeds the middle plan's by at
  least 0.01 (prediction §4):

  ```bash
  bash scripts/engaging/submit.sh opt_overlap --parallel 3 --partition $P
  ```

- **Otherwise,** record that fixed middle sources are already near-optimal. That is a result too, and the plan is
  not run.

## 4. Analysis (locally, after pulling)

```bash
scripts/engaging/pull_results.sh mech_probe/<id>
scripts/engaging/pull_results.sh exact_b1/<id>
scripts/engaging/pull_results.sh opt_8b/<id>
R=results/remote/engaging/results

# exactness (prediction §2): PASS = every b1_* request bit-identical to b1_stock
python3 scripts/exactness.py $R/exact_b1/<id>

# kernel costs (§1): per-layer score and top-k cost, attention per verify-KV token
python3 scripts/analyze_kernels.py $R/mech_probe/<id>/cells/kern_{base,s2,s4,s7,dense} \
    --json docs/reports/figures/mech/kernels.json

# overlap (§3), with a figure
python3 scripts/analyze_overlap.py $R/mech_probe/<id>/cells/overlap_seed0 --heldout $R/mech_probe/<id>/cells/overlap_seed1 \
    --fig docs/reports/figures/mech --json docs/reports/figures/mech/overlap.json

# dense accuracy gap: score everything against opt_final's base (same 64 problems, paired by problem)
scripts/engaging/pull_results.sh dense_check/<id>
scripts/engaging/pull_results.sh hf_reference/<job id>
python3 scripts/analyze_quality.py $R/opt_final/20261211-1215 $R/dense_check/<id> $R/hf_reference/<job id> \
    --gt results/remote/engaging/data/dapo_gt_seed0_1.json
# 2026-12-12: the HF reference runs twice for a ±5-point interval: results/hf_reference/32793709 (sample seed 1000)
# and results/hf_reference/run2 (seed 100000). Both cells are tagged hf_ref, so passing both runs pools them.
#   hf_ref ~ base (61%), dense ~ 47%  -> SparseSpec's dense path is wrong; then:
#       dense_b16 ~ 61% -> offload/restore of the full KV cache; dense_eager ~ 61% -> CUDA graph replay
#       neither recovers -> something else in the dense path (chunked prefill, admission); keep looking
#   hf_ref ~ dense (47%)              -> the speculative path is not exact: every speculative result (incl. S3R's)
#                                        samples a sharper distribution. The paper must say so.
#   hf_ref in between                 -> both are off; report as such

# 8B (§5): follow the protocol in the predictions file. First base cells + kernel probes, write the prediction,
# commit it, then the sharing arms.
python3 scripts/analyze_cost.py $R/opt_8b/<id>
python3 scripts/analyze_kernels.py $R/opt_8b/<id>/cells/kern_8b_{base,s4}
python3 scripts/analyze_overlap.py $R/opt_8b/<id>/cells/overlap_8b
python3 scripts/analyze_opt.py $R/opt_8b/<id>
python3 scripts/analyze_quality.py $R/opt_8b/<id> --gt results/remote/engaging/data/dapo_gt_seed0_1.json
```

## 5. If something goes wrong

- **A cell failed.** Its log is `results/<plan>/<id>/cells/<tag>/attempt<N>.log`, and its outcome is in
  `attempts.jsonl` in the same folder. A plan halts after 3 consecutive failures in one job. A smoke plan halts on
  the first failure.
- **No score kernels in the kernel traces.** `analyze_kernels.py` fails with "could not align". The profiler did
  not record kernels replayed from CUDA graphs. (It does: probe_smoke 20261213-0020. The eager fallback cells were
  removed because SparseSpec's speculative path crashes without CUDA graphs; see predictions §8.) Formerly: use the
  `kern_*_eager` cells, which run the same kernels without
  graphs.
- **8B out of GPU memory in the smoke run.** Lower `BIG_POOL_MAX_MEM_GB` for 8B only, or drop `--mem_fraction`.
  Ask before changing shared settings: opt_final is still running with them.
- **Preemption.** On mit_preemptable a job can be cancelled at any time. It is requeued, and the runner resumes
  unfinished cells. An interrupted cell is rerun from the start; it doesn't count as a failure.
