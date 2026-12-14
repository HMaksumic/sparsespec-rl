# Draft-selection score sharing in GRPO

The teammate implementation is ported from `controller-v2-results` at
`48d35b27fe8184fef07f3b5bb2faad0851bbc32b`. `src/sparsespec_rl/optim.py` is the
same implementation from that snapshot. The new inference wrapper scopes its
class patches to one engine and installs them before model/CUDA-graph creation.

Use `--backend fixed --score-share 7 --score-share-own-first 2`. This follows the
best-throughput sharing configuration in the supplied report: fixed sparse
budget 5%, six draft tokens, minimum KV selection 192, first two layers selecting
independently and groups of seven thereafter. For Qwen3's 28 layers, source
indices are `[0, 1, 5, 12, 19, 25]` (zero-based): six scoring layers total. Other
layers reuse the corresponding selection. Full-attention verification and the
rejection sampler are not replaced by this patch.

This L40S GRPO adaptation retains eight prompts × eight samples, four concurrent
requests, 4,096 response tokens, a 6 GiB inference-engine budget, 64-token prefill
chunks, the existing optimizer/reward settings, and bounded-memory training
log-probability scoring. It does not reproduce the report's H200 batch-256
resource profile, enlarged KV pool, or finer CUDA graphs. Its timing must not be
represented as a replication of the report's 19–23% rollout improvement. These
GRPO runs supply reward/optimization sanity checks; frozen rollout experiments
remain the source of efficiency metrics. The report's dense-versus-speculative
accuracy gap is now resolved (docs/reports/2026-12-12-opt-final-results.md): an
independent Hugging Face sampler at T=1 scores 61.7%, matching the speculative
arms (S3R +0.8 points, groups of 4 +0.3), and token-level checks found speculative outputs consistent with independent
sampling under the tested conditions. The discrepancy appeared in SparseSpec's
ordinary full-cache decoding path. The synchronous GRPO dense path is different:
with async_cpu=false they decode densely in the pillar cache, a path that has not
been checked against an independent sampler. Training rewards from one seed per
arm still do not establish equal sampling distributions.

Start the new arm from original Qwen, with a fresh checkpoint directory and no
`--resume`. Reusing an adaptive checkpoint would mix methods in its training
history. Sharing settings are recorded in CLI provenance and each inference
summary, including observed source layers and implementation commit. Changes
to sharing settings on resume are rejected. Legacy checkpoints default to
sharing disabled and continue to work for existing dense/fixed/adaptive arms.

`grpo_smoke` accepts the same sharing flags, `--prefill-chunk-size`, and
`--verify-training-memory`. Its two synthetic-reward training steps must perform
two optimizer updates, synchronize the updated policy and observe reduced-layer
scoring in both generation calls. Store its output on SCRATCH and use an
`afterok:SMOKE_JOBID` Slurm dependency on the 50-step job. The test is a GPU
plumbing/memory check of its fixture, not proof of sampling exactness or all
future memory patterns. It never supplies weights to the real run; that run
starts separately from original Qwen and uses real DAPO rewards.

The existing `score_share` draft-selection option is distinct from the
128-token training log-probability scoring chunks: the latter addresses backward
memory; the former reduces native inference selection-score work.
