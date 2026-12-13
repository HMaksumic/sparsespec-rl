# GRPO at S3R's rollout scale: score sharing vs. fixed budget (predictions, written before any data)

Committed after submitting Slurm job 32934269 and before it started; nothing from it has been read.

Update, 10:59: job 32934269 was allocated one GPU instead of two (`--gpus=h200:2` with `--ntasks=2`), so the
share7 arm could not start; it was cancelled while the fixed arm was still building its engine, before any
iteration ran, and resubmitted as job 32936834 with `--gres=gpu:h200:2`. Predictions and plan are unchanged.

## Why

The L40S GRPO runs (teammates, 50 iterations) could not test whether score sharing speeds up training: with four
concurrent requests and 4K-token answers each forward pass mostly reads the weights, so neither sparse
self-speculation nor sharing pays (iterations 11-50: dense 484, fixed 425, sharing 414 tokens/s). The H200 rollout
benchmarks measure the regime where it should pay, but on a frozen policy. This run puts the benchmark's batch
inside the training loop.

## Design

- One Slurm job, two H200s of one node, both arms at the same time (`grpo_h200_pair.sbatch`, kept on the cluster
  in `~/ssrl-grpo`, branch `merge-controller-v2-into-grpo` at aaee6d4).
- Arms: `fixed` = stock SparseSpec fixed budget (k=6, s=0.05, min 192); `share7` = the same plus score sharing,
  groups of 7 after 2 own layers (sources 0, 1, 5, 12, 19, 25; 6 scoring layers).
- Both from original Qwen3-1.7B, seed 2026, so every iteration draws the same 64 prompts in both arms; 8 samples
  each = 512 answers per iteration; up to 256 concurrent requests; 16,384-token answers; temperature 1; thinking on.
- GRPO: lr 1e-5, 1 epoch, beta 0, FP32 full-parameter Adam, gradient checkpointing; no checkpoints written.
- Engine budget 64 GB per GPU (about 530K KV tokens, against 766K in the stock benchmark), because the trainer's
  state shares the GPU. No bigger-cache or CUDA-graph changes in either arm.
- 40 iterations requested; the 6 h limit will end the run earlier. The arms run at different speeds; the
  comparison uses the iterations both completed.

## Analysis plan

1. Primary: rollout throughput (committed tokens / rollout seconds) per iteration, ratio share7/fixed, paired by
   iteration over the iterations both arms completed; mean and 95% t-interval over iterations.
2. Iteration 1 separately: both arms have the same weights and prompts there, so it is the cleanest single
   comparison.
3. Step time per iteration (rollout + scoring + optimization + sync), same pairing; and rollout share of step time.
4. Acceptance per iteration, both arms.
5. Policies diverge after iteration 1, so answer lengths (and thus rollout and training work) drift apart;
   tokens/s normalizes rollout work, and step time is reported per generated token as well.

## Predictions

- P1. Rollout throughput, share7 vs. fixed, paired by iteration: +13%, 95% interval +7% to +20%. (Frozen benchmark,
  sharing alone on top of the cache and graph changes: +17.7%; here the KV pool is smaller, so more time falls in
  the tail where fewer requests read less KV.) Below +5% counts as a failure of the claim that sharing speeds up
  GRPO rollouts at this scale.
- P2. Acceptance: share7 below fixed by 2 to 5 points, averaged over iterations.
- P3. Rollout share of step time in the fixed arm: 55-80%.
- P4. Step time per generated token falls by about the rollout share times the rollout saving (P1 x P3): 4-14%.
