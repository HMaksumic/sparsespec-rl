# Reproducing the experiments

Use the [final paper](final-paper.pdf) for the experimental claims and the
[archive manifest](archive-manifest.csv) for file-level provenance. Run the
commands from the repository root. The Bash examples target Linux or a shell
with equivalent tools. The CPU analysis avoids model downloads and Slurm jobs.

## Native setup and validation

Use Linux and the [pinned SparseSpec checkout](https://github.com/sspec-project/SparseSpec/tree/5c9616c9af109ecec0fdf193221d3f5be6f05922).
Both Engaging workflows acquire upstream code directly, with different
integration and environment needs.

- **Inference API and GRPO smoke.** On the Engaging login node, run
  `bash scripts/prepare_inference.sh setup`. This prepares Python 3.12, CUDA
  12.8, PyTorch 2.8, [inference dependencies](../requirements-inference.txt),
  SparseSpec and the Qwen3-1.7B checkpoint. The setup script applies the
  [SparseSpec integration patch](../patches/sparsespec-integration.patch) and the
  [cooperative-grid patch](../patches/flashinfer-cooperative-grid.patch) to
  FlashInfer at `fd1c44a4f76431e019f796ba561c786edf5e8e7f`. Build the missing
  native pieces in the allocation with `bash scripts/prepare_inference.sh build`,
  or let the submitted Slurm launcher do so. Export `SSRL_BASE` to reuse a
  prepared assets directory. Use a complete local Qwen3-1.7B checkpoint with
  `--model`. Model downloads happen during setup.
- **H200 throughput plans.** On the Engaging login node run
  `bash scripts/engaging/setup.sh download`, then build with
  `sbatch --account "$SLURM_ACCOUNT" scripts/engaging/build.sbatch` or
  `bash scripts/engaging/setup.sh build` on a compatible allocated node.
  This workflow uses Python 3.12, the Engaging CUDA 12.9.1 toolchain, PyTorch
  2.8 with CUDA 12.8, and [the package snapshot](../scripts/engaging/requirements.lock).
  It loads the research scheduler and runtime patches through the runner.

The native smoke paths target H200 or L40S hardware. Inside an allocation,
activate the prepared inference environment before calling `reproduce.sh`.
On a Slurm login node, use `--submit --yes --account "$SLURM_ACCOUNT"`.
Smoke submission waits for a terminal result. Use `--gpu l40s` and
`--partition` if appropriate for your allocation. A standalone Linux CUDA host
needs the same patched native dependencies already installed.

The [API handoff](inference-handoff.md) describes the resident inference and
weight-loading contracts. The full backend validator is available through
`bash scripts/run_inference.sh validate --trace` on Engaging. Outputs have a
native validation summary and CLI logs.

## Fresh paper reruns

The paper launcher uses the actual H200 configurations from
`scripts/engaging/runner.py`. Plan on one H200 SXM (141 GB VRAM), 200 GiB host
memory and 16 CPU cores per sweep job. Slurm submission uses 90-minute sweep
chunks plus a runner smoke job. Chunks can chain when work remains. A direct
execution needs enough time for all assigned cells. Check available resources
before starting. The smoke and full plans require different amounts of time.

After building the throughput environment, prepare the DAPO and 8B assets on
a node with network access. Keep the default Qwen3-1.7B as the prompt tokenizer.

~~~bash
source env.sh
python scripts/prep_dapo.py --out "$SSRL_SCRATCH/data/dapo_math17k_unique.jsonl"
hf download Qwen/Qwen3-8B
bash reproduce.sh paper --dry-run
~~~

On a Slurm login node, use the following commands with your own billing account.
The last command returns a nonzero exit code with plan status while cells are
pending or failed. After all cells finish, it generates the fresh throughput,
quality, cost-fit and kernel analysis. The two exploratory ablation plans are
included for fitting the cost model against newly collected data.

~~~bash
bash reproduce.sh paper --submit --yes --account "$SLURM_ACCOUNT" --out results/scratch/paper-rerun
bash reproduce.sh paper-status --out results/scratch/paper-rerun
~~~

In an existing H200 allocation, run `bash reproduce.sh paper --yes` to execute
the same plans serially and generate analysis at the end. A provisioned
standalone H200 can take the direct path with a compatible `env.sh` and the
same source checkout and memory limits. Use `--model` and `--model-8b` to
override the model locations. For local model copies, keep the final directory
name ending in `-1.7B` or `-8B` because the pinned upstream size table uses
that suffix. The release records cached model revisions when available and a
config hash for local copies. A model config hash identifies the config bytes.

The job saves per-cell settings, raw metrics, Git and engine revisions, seeds,
device provenance, and timing. The wrapper adds a DAPO digest, model references,
software versions and a status record. Submission IDs in `run.json` establish
queueing. Completed-cell counts in per-plan summaries establish completion.
The archived revisions below identify the original runs. A fresh run measures
different executions of the same plans and is expected to have run-to-run variation.

The [mechanism runbook](runbooks/2026-12-12-mechanism-jobs.md) covers the
independent Hugging Face reference and the optional overlap variants. The
long L40S GRPO runs have their own [integration recipe](grpo-score-sharing.md).

## Archived reproduction

~~~bash
bash reproduce_cpu.sh check
bash reproduce_cpu.sh figures
~~~

The archived workflow verifies SHA-256 for the three original bundles. It checks
the cell configurations, run counts and models, and reads committed-token and
wall-time counters from the compact H200 archive. The same-node Table 1 means
are unpaired. Sharing-only confidence intervals use t intervals over arithmetic
within-block ratios, with each pair on the same node. The confirmatory
intervals use the geometric/log-ratio calculation on whole single-node blocks.
The verifier allows 0.08 percentage point for rounded paired statistics.
The sharing/groups-of-2 upper endpoint recomputes to 12.5666%, which
rounds to 12.6%. The paper reports 12.5%. The original cause of the discrepancy
is unresolved. A deviation beyond the tolerance fails the check and is
recorded in the output summary. The check also recomputes the
matched-concurrency GRPO rates using total tokens divided by total rollout time.
The replay reports the DAPO problem-ID intersection for both confirmations.
Each separately seeded confirmation contains 63 new problems and one problem
shared with its original comparison. See the [independent paper audit](paper_verification_audit.md)
for the accuracy sensitivity analysis and [release verdict](final_pre_push_audit.md).

The compact archive contains scored request records and selected raw token
outputs. It preserves scheduler heartbeats but omits high-frequency iteration
counters and most full generated texts. The replay redraws the paper's
verification model using the published fit and final measurement summaries.
To refit from raw data or regenerate instantaneous committed-token throughput,
use the full logs from the original runs or a fresh execution. This limitation
does not affect the replay of archived headline throughput and accuracy.

### Paper evidence map

The output summary records exact ZIP member paths, methods' pairing blocks,
checked configurations and source revisions. See the run table below for the
recorded historical SHAs.

| Paper item | Inputs | Release output and analysis |
| --- | --- | --- |
| Figure 1 | [Paper schematic](final-paper.pdf) and [score-sharing implementation](../src/sparsespec_rl/optim.py) | Schematic in the paper |
| Figure 2 and Table 1 | `opt_final/20261211-1215` successful cell summaries and `requests_meta.jsonl` | `rollout-time.png`, `accuracy.png`, `throughput-and-accuracy.csv` and paired bootstrap using [analyze_quality.py](../scripts/analyze_quality.py) |
| Figure 3 | `opt_final` rep1 stock and groups-of-4 successful attempt logs | `batch-timeline.png`, active and completed requests from timestamped heartbeats. The per-iteration committed-token curve requires full logs |
| Figure 4 | [Published final means](reports/2026-12-12-opt-final-results.md#cost-model-all-predictions-hold), [pre-registered fit](reports/figures/rollout-opt/numbers.json) and [dense kernel fit](reports/figures/mech/kernels.json) | `verification-cost.png`, redrawn from those summaries |
| Figure 5 | [L40S three-arm histories](../results/experiments/2026-12-13-grpo-50-three-way/analysis.md), including per-step reward, tokens and rollout seconds | `grpo-training.png` and the matched-rate calculation |
| Confirmations and 8B | `opt_confirm`, `opt_8b`, and `opt_8b_confirm` cell summaries and scored request records | `summary.json` with eligible blocks, per-arm statistics, and the DAPO prompt overlap |
| Greedy and independent reference checks | `5-correctness/` token outputs and reference summaries in the ZIP | [Exactness and sampling reports](reports/2026-12-12-opt-final-results.md#quality) |

The [archive verifier](../tools/verify_release.py) implements the replay.
For the original raw-data analysis, run `scripts/analyze_opt.py`,
`scripts/analyze_cost.py`, `scripts/analyze_quality.py`, or
`scripts/make_report.py --help` with the full Engaging run directories. For an
archived greedy diagnostic, extract the ZIP with `python -m zipfile -e` and
run `python -X utf8 scripts/exactness.py RUN_DIRECTORY --report OUTPUT_JSON`
on the `exact_b1/20261213-0055` run. Its strict bit-identity test records
length-cap and token divergences separately and returns a nonzero status when
identity fails.

## GRPO

The [score-sharing integration notes](grpo-score-sharing.md) describe the L40S
four-concurrent-request recipe and the resident policy handoff. The
[three-arm evidence](../results/experiments/2026-12-13-grpo-50-three-way/analysis.md)
has the command to regenerate its reward and truncation figure from compact logs.
For measured L40S workload details and controller calibration, see the
[frozen-rollout protocol](rollout-experiment.md). Keep these workload settings
separate from H200 throughput measurements.

For adaptive GRPO, extract the 192-token-floor calibration from the historical
archive or fit a new one on the intended hardware. Dataset preparation with
`scripts/prep_dapo.py` requires the Hugging Face `datasets` package and access
to DAPO. Use a fresh output path for each run.

```bash
tar -xzf results.tar.gz results/calibration/window_model_paper.json
mkdir -p data
python scripts/prep_dapo.py --out data/dapo.jsonl
SSRL_GPU_TYPE=l40s bash scripts/run_inference.sh grpo --backend adaptive \
  --data "$PWD/data/dapo.jsonl" \
  --controller-model results/calibration/window_model_paper.json \
  --steps 3 --prompts-per-step 2 --group-size 4 --max-new-tokens 256
```

The calibration must match k=6, async cycle 8, window 8 and a floor of 192 for
the default runner. Fit a new model with `scripts/fit_window_model.py --window 8
--cycle 8 --k 6 --num_min_budget 192 --out PATH ROTATION_LOG`. For continuation,
pass `--resume` a completed step checkpoint and set `--steps` to the total target.
Preserve the original base model, data, run sidecar and step journal. Checkpoint
publication and storage caveats are in the
[storage report](reports/2026-12-12-overnight-grpo-storage-failure.md).

## Archives and provenance

Every benchmark snapshot records its repository SHA, upstream SHA, checkout
dirty status, node, seed and run config in `cells/*/result.json`. The H200
snapshots below all record clean checkouts and upstream SparseSpec
`5c9616c9af109ecec0fdf193221d3f5be6f05922`.

| H200 plan | Archive run | Recorded repository commits |
| --- | --- | --- |
| `opt_final` | `20261211-1215` | `92881d659428a30a45f05b92311671faca0f98b3` |
| `opt_confirm` | `20261213-0029` | `103fa4b3bd18db5ae1b7d8bfe56880c023b9b707`, `ef0ee28737bf38eaae2ef48dccd4d78558d270fb` |
| `opt_8b` | `20261213-0023` | `103fa4b3bd18db5ae1b7d8bfe56880c023b9b707`, `3a390ef05093659d007d7199a9a8eb38a8e4725e` |
| `opt_8b_confirm` | `20261213-0350` | `bb1a44002960a17847a9c459d9eb5acc8733b774` |
| `mech_probe` | `20261213-0054` | `3a390ef05093659d007d7199a9a8eb38a8e4725e`, `bb1a44002960a17847a9c459d9eb5acc8733b774` |
| `exact_b1` | `20261213-0055` | `bb1a44002960a17847a9c459d9eb5acc8733b774` |

The decision records identify analysis protocols and predictions. See the
[provenance timeline](paper_verification_audit.md#protocol-timing) for the
ordering of commits and available measurements. [Final throughput predictions](decisions/2026-12-11-opt-final-predictions.md) ·
[Replication and mechanism predictions](decisions/2026-12-12-mechanism-predictions.md)

For GRPO, use each arm's published `steps.run.json` and the source and job
segments in the [three-arm summary](../results/experiments/2026-12-13-grpo-50-three-way/summary.json).
The [earlier L40S source map](../results/experiments/2026-12-11-l40s/code-source-map.json)
distinguishes recorded deployment hashes from reconstructable Git snapshots.

| Archive | Purpose |
| --- | --- |
| [results-2026-12.zip](../results-2026-12.zip) | Primary compact H200 evidence, including tuning, throughput, probes and independent-reference checks |
| [results-controller_v2.tar.gz](../results-controller_v2.tar.gz) | Historical anchored-controller runs at the S³R workload, including per-iteration logs |
| [results.tar.gz](../results.tar.gz) | Earlier controller, calibration and S³R reproduction runs, including `window_model_paper.json` |

All three are retained because they contain distinct evidence. The archives
share no identical member paths and at most two distinct file hashes per
pair. The legacy TAR also includes 522 macOS AppleDouble companions. Their
presence does not affect calibration extraction. The largest original file
is about 97 MiB. Consider Git LFS or a release asset if a future revision
exceeds the repository host's size limit.

The archive audit found no model-weight or credential filenames and no
matches for common private-key or token formats in the inspected text
members. Raw logs preserve cluster paths. The
[CSV manifest](archive-manifest.csv) lists SHA-256 checksums and sizes for the
archives and all regular files, plus directory entries. ZIP members have
individual compressed sizes. Each TAR uses one gzip stream, so its compressed
size applies to the container. The TAR archive's uncompressed size includes
TAR headers and padding. Historical logs contain absolute cluster paths as
provenance, which analysis tools resolve to paths relative to the extracted
copy where supported. Use a scratch directory for local extraction.
