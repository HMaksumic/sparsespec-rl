# Share the Scores: Cutting Verification Cost in Sparse Self-Speculative RL Rollouts

MIT 6.5940 TinyML research project · [Final paper (PDF)](docs/final-paper.pdf)

**Hamza Maksumic, Ishaan Sanghvi, Jesus Caraballo Anaya, Faiz Muhammad, and Hamza Wadiwala**

[SparseSpec](https://github.com/sspec-project/SparseSpec) drafts with a subset of
past key/value (KV) entries and verifies with full attention. While verifying,
the engine scores past KV positions at every layer and selects positions for the
next draft. We compute and select at a subset of layers and let neighboring
layers reuse those selected positions. The verifier still attends to the full
context and uses the same speculative acceptance and rejection rules.

## Demo

[Interactive demo and video](https://hmaksumic.github.io/sparsespec-rl/sparsespec-rl-rollouts-demo.html)

The demo replays actual Qwen3-1.7B rollout experiments
conducted on an NVIDIA H200 on MIT's Engaging cluster,
comparing stock SparseSpec with our optimized configurations.
No installation or GPU access is required.

## CPU reproduction

Reproduce the headline results from archived experiments:

    bash reproduce_cpu.sh

This requires Python 3.10+ and no third-party dependencies.
No GPU, model downloads, or Engaging access is required.

For comprehensive validation and figure generation, install
the CPU dependencies described below, then run:

    bash reproduce_cpu.sh check
    bash reproduce_cpu.sh figures

Fresh GPU experiments are handled separately by
\`reproduce.sh\`, using the original experiment plans
and the pinned SparseSpec environment.

## Contributions

- Profiled verification, separating the cost of scoring and top-k selection
  from attention and draft work.
- Implemented cross-layer reuse of the verification-derived KV selections.
  The first two layers compute their own selections in the evaluated sharing
  configurations. One source layer supplies each subsequent group.
- Fit a linear model of verification cost per verify-KV token as a function of
  the number of scoring layers and checked it against held-out configurations
  and kernel traces. [Mechanism report](docs/reports/2026-12-13-mechanism-results.md)
- Increased GPU KV capacity by capping the pinned host mirror and adjusting
  the verification workspace. Evaluated that change and finer CUDA graph
  buckets in separate ablation arms. [Engineering ablations](docs/reports/2026-12-12-rollout-optimizations.md)
- Integrated score sharing with GRPO through a resident inference engine that
  receives new policy weights between rollout batches. [GRPO integration](docs/grpo-score-sharing.md)
- Checked greedy outputs and compared stochastic outputs with independent
  Hugging Face sampling and token-level scoring. [Correctness results](docs/reports/2026-12-12-opt-final-results.md#quality)

Tuning the sparse budget offered under 1% headroom in the paper's rollout
workload. The adaptive controller study motivated the verification experiments,
and the controller remains available for earlier benchmarks and adaptive GRPO. [Controller evidence](docs/reports/controller_v2_evidence.md)

## Measured results

The throughput metric is committed output tokens per wall second. The H200
benchmarks use DAPO prompts at temperature 1, a 16,384-token prompt-plus-output cap,
batch capacity 256, six draft tokens, a 5% sparse budget and a 192-token KV floor.
Combined arms also enable the larger KV pool and finer CUDA graph buckets.

| Experiment | Comparison | Throughput gain |
| --- | --- | --- |
| Qwen3-1.7B, four same-node pairs | Sharing in groups of 4 or 7, each against the same pool/graph configuration without sharing | **13.3%** (95% CI 9.7–16.9%) and **17.7%** (14.2–21.3%) |
| Qwen3-1.7B, initial comparison, unpaired on one node | Pool + graphs + groups of 4 or 7 vs stock SparseSpec | **18.6%** (13.3–24.1%) and **23.3%** (20.4–26.3%) |
| Qwen3-1.7B, confirmatory prompt draw, four same-node pairs | Pool + graphs + groups of 4 or 7 vs stock SparseSpec | **20.2%** (15.6–24.9%) and **25.8%** (24.0–27.6%) |
| Qwen3-8B, initial comparison, three blocks | Groups of 4 with stock pool and graphs vs stock SparseSpec | **10.7%** mean gain (one same-node pair) |
| Qwen3-8B, confirmatory prompt draw, three same-node pairs | Groups of 4 with stock pool and graphs vs stock SparseSpec | **11.4%** (6.9–16.2%) |

[Initial 1.7B study](docs/reports/2026-12-12-opt-final-results.md) ·
[Node-paired replication](docs/reports/2026-12-13-opt-confirm-results.md) ·
[8B study and replication](docs/reports/2026-12-13-opt-8b-results.md)

Both confirmations use a separately seeded draw of 64 DAPO problems. Each
draw contains 63 new problems and one problem shared with its original
comparison. The throughput measurements cover all 64. [Paper verification audit](docs/paper_verification_audit.md)

The baseline is stock SparseSpec configured for S³R's workload. It omits
S³R's KV-aware admission scheduler. The graph ablation reduced padding but
had little effect on throughput by itself. The recorded 8B prediction was 9.5%.
The Git record preserves the prediction and the authors' account of when they inspected throughput. [Final paper, §§3.2 and 3.6](docs/final-paper.pdf)

The six-scoring-layer configuration measured 32.5 ns per verify-KV token,
against an out-of-sample prediction of 32.4 ns. Kernel traces put score and
top-k cost at roughly 0.77–0.84 ns per scoring layer per KV token. Attention
cost also shifted with sharing, and drafting did not get cheaper in the kernel
measurements. [Cost analysis](docs/reports/2026-12-12-opt-final-results.md#cost-model-all-predictions-hold) ·
[Kernel profiling](docs/reports/2026-12-13-mechanism-results.md)

At batch 1, score sharing alone matched stock speculative greedy tokens on
the common output prefix for all 16 tested prompts. Some stop positions differed
at the cap. At larger batches, token divergence occurred. In the temperature-1
reference check, independent Hugging Face sampling scored 61.7% on 512 answers.
Stock speculative decoding and groups of four agreed with the reference within
the measured uncertainty. SparseSpec's ordinary full-cache decoding arm scored
14.3 percentage points below the reference (95% CI 9.2–19.5 points). Treat
throughput ratios involving that arm as comparisons with that implementation.
Its outputs were longer and truncated more often, which can affect whole-batch
throughput. The source of the sampling gap is unresolved. [Sampling evidence](docs/reports/2026-12-12-opt-final-results.md#quality)

The [L40S three-arm GRPO experiment](results/experiments/2026-12-13-grpo-50-three-way/analysis.md)
completed 50 steps per arm with synchronized policy updates. It used a 4,096-token
response cap and one training seed per arm. In steps 11–50, all three arms ran
with four concurrent requests. Dense, fixed and score-sharing rollout rates
were 484, 425 and 414 tokens/s, respectively. Different nodes and learned
policies limit that comparison, and no end-to-end training speedup was
demonstrated. [Final paper, §3.5](docs/final-paper.pdf)

## Quick start on Linux

Use Python 3.12 with virtual-environment support (`python3.12-venv` on Ubuntu 24.04).
Clone the repository.

~~~bash
git clone https://github.com/HMaksumic/sparsespec-rl.git
cd sparsespec-rl
python3.12 -m venv .venv
source .venv/bin/activate
~~~

Install PyTorch 2.8 CPU and the package's test and plotting extras, then run:

~~~bash
python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,grpo,reports]'
bash reproduce_cpu.sh check
bash reproduce_cpu.sh figures
bash reproduce.sh paper --dry-run
~~~

`check` runs the tests and verifies the archive and benchmark data. `figures`
recomputes throughput and accuracy and draws plots from the retained records.
The batch plot uses scheduler heartbeats. The cost plot uses published fit and
measurement summaries. The compact archive lacks the per-iteration data needed
to refit the cost model and recreate the paper's instantaneous throughput
curve. See the [figure-to-evidence mapping](docs/reproducibility.md#paper-evidence-map).

Each command writes a new directory under `results/scratch/reproduction/`.
Use `--out PATH` to choose a new directory. The dry run prints the plan and
estimated resources without opening a Slurm job.

## Fresh native execution

Use a provisioned Linux CUDA system or a Slurm GPU allocation with the pinned
SparseSpec build and complete local Qwen weights. From an allocation or a
supported standalone system, run:

~~~bash
bash reproduce.sh smoke --model models/Qwen3-1.7B
bash reproduce.sh grpo-smoke --model models/Qwen3-1.7B
~~~

The inference smoke exercises native generation and checks the output and weight
handoff. The GRPO smoke runs two real optimization steps with synthetic rewards
to test training, policy synchronization, and checkpointing.

On MIT Engaging, prepare the [native dependencies and weights](docs/reproducibility.md#native-setup-and-validation)
first. For Slurm submission, set `SLURM_ACCOUNT` to your billing account.

~~~bash
bash reproduce.sh smoke --submit --yes --account "$SLURM_ACCOUNT"
bash reproduce.sh grpo-smoke --submit --yes --account "$SLURM_ACCOUNT"
bash reproduce.sh paper --dry-run
bash reproduce.sh paper --submit --yes --account "$SLURM_ACCOUNT" --out results/scratch/paper-rerun
bash reproduce.sh paper-status --out results/scratch/paper-rerun
~~~

`paper` submits the H200 baseline, sharing and ablation configurations, paired
replications, 8B runs, and mechanism and greedy checks. Submission records job
IDs. `paper-status` reports any unfinished cells and produces analysis when all
plans complete. The [reproduction guide](docs/reproducibility.md#fresh-paper-reruns)
covers setup, resources, direct execution and separate reference/training runs.
The [release checklist](docs/release_checklist.md) records the verification scope.

## Repository and evidence

```text
reproduce.sh          Fresh GPU experiment reproduction
reproduce_cpu.sh      Archived CPU results and validation
docs/                 Experiment reports, preregistered decisions and runbooks
patches/              Pinned SparseSpec and FlashInfer integration patches
results/experiments/  Published L40S rollout and GRPO evidence
scripts/              Setup, experiment launch, profiling, analysis and plots
slurm/                GPU allocation and experiment entry points
src/sparsespec_rl/    Inference adapters, score sharing, controllers and GRPO
tests/                CPU tests and patch fixtures
tools/                Evidence export, audit and training comparison utilities
```

Start with the [H200 evidence archive](results-2026-12.zip), the
[archive inventory and provenance](docs/reproducibility.md#archives-and-provenance),
and the [rollout figures](docs/reports/figures/rollout-opt).
The [L40S evidence bundle](results/experiments/2026-12-11-l40s/README.md)
separates frozen-checkpoint efficiency from training diagnostics and identifies
reloaded-checkpoint observations that are excluded from efficiency conclusions.

## References and license

This project builds on [SparseSpec](https://github.com/sspec-project/SparseSpec),
uses rollout settings from [S³R](https://arxiv.org/html/2610.13202v2#A3.SS2),
and uses [GRPO](https://arxiv.org/abs/2402.03300) with
[DAPO math data](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k).
See the [repository license](LICENSE) and [third-party code and evidence notices](docs/third_party_notices.md).
