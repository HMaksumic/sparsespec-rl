# Historical L40S frozen-rollout protocol

This protocol documents the controller-era L40S study. See the
[final paper](final-paper.pdf) for the separate H200 score-sharing evaluation,
and the [L40S evidence](../results/experiments/2026-12-11-l40s/README.md) for
completed runs and the checkpoint-loader limitations.

This is separate from GRPO training: it loads one BF16 inference model at a time,
without an actor, gradients, reference policy or optimizer. It compares same-engine
dense AR, fixed s=0.05, and the anchored v2 controller over s in {0.03,0.05}.
The sparse paths use the same aggregate hook as training: k=6, an 8-iteration
async window, and a 192-token floor. Dense uses the full-attention BaseScheduler.

## Workloads and measurement order

The default profile is one L40S, a 34 GiB total native engine budget (weights and
KV pool), at most 16 active requests, temperature 1.0, and 8 samples per prompt.
It requests six hours and 128 GiB host memory. The native pool pins a CPU mirror;
host memory is separate from the GPU budget. This new memory/concurrency profile
is CPU-checked, not yet GPU-verified.

Job 32559354 passed seed generation and three calibration cells, then exhausted
VRAM in the fused sampler's float32 probability allocation during B=16/8K prefill
(1.88 GiB requested, 1.76 GiB free). The profile now sets
`--prefill-chunk-size 64` for every arm, preserving concurrency and the KV budget.
At B=16/V=151936, the main sampler probability tensor is bounded by
`16 * 64 * 151936 * 4 = 0.58 GiB`, versus up to 2.32 GiB at chunk size 256.
This bound is for that tensor, not the entire process's GPU peak. CPU preflight
rejects a requested chunk/batch combination exceeding 1 GiB for that tensor.
Short full-batch 8K memory fixtures run in fixed and dense modes before expensive
seed generation. These use repeated input tokens solely to exercise memory;
their timing/reward is excluded from the benchmark comparisons. The smaller
chunks still require GPU confirmation; worker errors now appear directly in
the allocation's main stderr as well as their original worker log.

Use a new output directory (for example `rollouts-paper-l40s-v2`) after this fix:
prefill timing changed, so old and new measurements must not be silently mixed.

The job first generates math continuations from eight original-Qwen DAPO prompts,
four samples each, up to 16,384 response tokens. Four parent prompts are reserved
for calibration prefixes, four for controlled-evaluation prefixes. It requires
two distinct sufficiently long parents in each partition; it fails clearly if
they are unavailable rather than padding or substituting unrelated text.

For each requested checkpoint:

1. Calibrate by rotating 3%, 5%, and 10% budgets every four windows, at batches
   8/16 and starting contexts 2K/8K, with 1,024-token continuations. Fit the four
   iteration-cost coefficients and acceptance priors on this GPU/checkpoint.
   Calibration inputs are separate from the measured controlled inputs. Cost
   coefficients remain frozen in subsequent evaluation. Adaptive uses only 3/5%.
2. Run short greedy controls: dense B=1, dense B=16, fixed, and adaptive. Record
   token equality/earliest divergence as numerical diagnostics, not a proof of
   distributional sampling exactness. Differences do not silently invalidate or
   certify the benchmark; they remain explicit in the report.
3. Measure three arms, three repetitions, rotating their order. Each cell is a
   fresh process with a separately recorded short warmup and model initialization.
   Each repetition uses the same prompts and generation seed across arms.
   - Natural DAPO: eight prompts x eight responses, up to 16,384 response tokens.
   - Controlled math continuations: two generated prefixes x eight responses,
     starting at 2,048 or 8,192 tokens, up to 2,048 new tokens. EOS remains enabled.
     These are engineering workloads, not held-out math evaluation.

The default total context limit is 18,432. It includes prompts, responses and
seven speculative headroom tokens. The actual active batch and KV occupancy are
recorded, so admission limits and shrinking batches are visible. No controller
switch is forced to manufacture a gain.

## Metrics checklist

| Evidence | Outputs |
|---|---|
| Fixed/dense, adaptive/dense, adaptive/fixed speedup | Paired throughput and elapsed-time ratios, geometric means, per-repetition measurements, 95% log-t intervals |
| Timing scope | Native generation wall time, API wall time, prefill included; cold loading and warmup reported separately |
| Output workload | Per-response lengths, EOS/cap rates, token counts/hashes, matched input/seed fingerprints |
| Controller behavior | Budget occupancy, switches, probes, promotions/reverts and states, decision reasons, active batch, live KV |
| Speculation | Drafted/accepted/committed counts, acceptance, raw sampler tau, actual draft/verify KV read proxies |
| Controller cost | Decision latency quantiles, decide/hook/observe/snapshot time, host GPU-stream waits, passive timing-observer cost |
| State-dependent benefit | Throughput by log2(batch)/log2(context), dense comparisons, matched rotation headroom with twofold cross-validation |
| Memory and runtime | CUDA allocated/reserved peaks, KV pool size, raw graph counters, GPU identity/driver, clock/temperature/power snapshots |
| User-visible latency | Host-observed queue-inclusive committed-token TTFT and completion latency, mean post-TTFT token interval, timing coverage |
| Reward diagnostics | Natural-DAPO numeric rewards, extracted answers, small text examples; no held-out accuracy claim |
| Reproducibility | Checkpoint/data/source hashes, CLI configuration, package versions, native revision, Slurm/GPU metadata, sampled prompt IDs |

The headroom estimate covers the measured calibration workload and the three
rotation budgets. State-binned dense comparisons are observational comparisons
of separate trajectories, not matched-cycle causal estimates. Intervals describe
three timing repetitions in one allocation, not independent training runs. Sparse
and dense RNG streams can produce different response lengths even at the same
seed; throughput and time ratios are therefore both retained. Exclusive draft/
verify GPU times and isolated GPU switching costs are unavailable in fused native
iterations. Dense logger overhead is not claimed to be zero; its separate hook
cost is unavailable. Greedy controls do not establish distributional exactness.

## Sync and submit

On the Mac, use the existing code-only rsync excluding `.git`, environments,
caches, models, third_party, data, results and logs. Do not sync deletion or model
weights. The new scripts, Python sources and this document are sufficient.

On ORCD, this submits one allocation (the checkpoint remains on the server):

```bash
cd ~/sparsespec-rl
export SSRL_BASE="$PWD"

job_id=$(SSRL_GPU_TYPE=l40s bash scripts/run_inference.sh rollouts \
  --data "$PWD/data/dapo.jsonl" \
  --checkpoint "fixed-step10=$PWD/results/scratch/grpo-32518652-checkpoints/step-000010/model" \
  --out results/scratch/rollouts-paper-l40s)
echo "Submitted rollout job: $job_id"
squeue --start -j "$job_id"
```

The original model is included automatically. Additional `--checkpoint LABEL=PATH`
options add other frozen checkpoints without comparing different weights within
an arm triplet. CPU preflight validates checkpoint weight headers/shapes, local
tokenizers, data, context bounds and KV sizing before submission. It downloads
no checkpoint. Each GPU worker checks for the engine budget plus 4 GiB of free
workspace before loading, then performs a warmup before measured generation.

## Monitor, continue and download

```bash
tail -f "logs/inference-${job_id}.out"
# If a worker fails, its exact stdout/stderr location is printed here.
tail -n 60 "logs/inference-${job_id}.err"
sacct -j "$job_id" --format=JobID,State,Elapsed,ExitCode
cat results/scratch/rollouts-paper-l40s/summary.json
```

`status: complete` / `passed: true` means all planned cells finished. A timeout
is not completion: resubmit the identical command with the same output directory.
Successful cells are reused; an interrupted cell restarts in a new attempt
directory. A lock prevents two allocations from measuring the same output plan
concurrently. Changed code/data/weights/measurement settings require a new output
directory. No automatic job submission or retry occurs inside the allocation.

`metrics.tar.gz` is rebuilt after every completed cell, including partial runs.
It contains summary/provenance, calibration/headroom, cell/request CSVs, compact
controller/state measurements, small text examples, and HTML/plots when matplotlib
is available. It excludes model weights, generated seed-token bundles, worker
logs and raw per-iteration traces; those remain on the server.

On your local machine, set `ENGAGING_LOGIN` to your own SSH host or alias.

```bash
mkdir -p "$HOME/Downloads/sparsespec-rollouts"
scp "$ENGAGING_LOGIN:~/sparsespec-rl/results/scratch/rollouts-paper-l40s/metrics.tar.gz" \
  "$HOME/Downloads/sparsespec-rollouts/"
tar -xzf "$HOME/Downloads/sparsespec-rollouts/metrics.tar.gz" \
  -C "$HOME/Downloads/sparsespec-rollouts"
```

To regenerate plots and HTML locally, run the following from the repository root.

```bash
uv run --no-project --with 'matplotlib>=3.9,<4' python scripts/rollout_experiment.py \
  --report-only --out "$HOME/Downloads/sparsespec-rollouts"
```
