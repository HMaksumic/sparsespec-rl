# Reproducing the experiments

Use the [final paper](final-paper.pdf) for the experimental claims and the
[archive manifest](archive-manifest.csv) for file-level provenance. Run the
commands from the repository root. The Bash examples target Linux or a shell
with equivalent tools. The CPU analysis avoids model downloads and Slurm jobs.

## Native setup and validation

Two Engaging workflows share the same [SparseSpec revision](https://github.com/sspec-project/SparseSpec/tree/5c9616c9af109ecec0fdf193221d3f5be6f05922).

- **Inference API and GRPO.** Run `bash scripts/prepare_inference.sh setup`
  on the login node. It prepares a Python 3.12 and CUDA 12.8 Conda environment,
  SparseSpec and its submodules, the [inference dependencies](../requirements-inference.txt)
  and Qwen3-1.7B assets. `SSRL_BASE` can point at an existing writable
  setup directory. The GPU job builds missing native components. Setup applies
  the [SparseSpec integration patch](../patches/sparsespec-integration.patch)
  and the [cooperative-grid correction](../patches/flashinfer-cooperative-grid.patch)
  to FlashInfer revision `fd1c44a4f76431e019f796ba561c786edf5e8e7f`.
- **H200 throughput suite.** Run `bash scripts/engaging/setup.sh download`
  on the login node, then `sbatch scripts/engaging/build.sbatch`. This workflow
  uses the Engaging [package snapshot](../scripts/engaging/requirements.lock)
  and the runner's Python scheduler, score-sharing and profiling hooks. Wait for
  the build to finish before submitting a sweep. Review allocation and local
  storage settings in [the site helper](../scripts/engaging/lib.sh).

The [inference handoff](inference-handoff.md) documents the resident API and
correctness outputs. On Engaging, run the complete validation suite with
`bash scripts/run_inference.sh validate --trace`. Check the Slurm exit status
and `results/scratch/validate-JOBID/summary.json`. To use an already provisioned
Linux CUDA system, activate the compatible environment and set `MODEL` to the
local Qwen3-1.7B checkpoint directory. Run the following inside the GPU allocation.

```bash
python scripts/gpu_readiness.py
python scripts/inference_tools.py example --model "$MODEL" \
  --mode sparsespec_fixed --out results/scratch/demo
python scripts/grpo_smoke.py --model "$MODEL" --backend fixed \
  --score-share 7 --score-share-own-first 2 --out results/scratch/grpo-smoke
```

The two-step smoke uses a synthetic reward fixture and checks rollout collection,
optimizer updates, policy synchronization and checkpoint publication. For the
standalone inference demonstration and a selected-backend check through Slurm,
see the [README](../README.md#mit-engaging-native-correctness-demo-and-grpo-smoke).

## Re-run score sharing on MIT Engaging H200

Use the throughput environment and a known good runner smoke allocation. The
commands below submit real GPU jobs. Set `SMOKE_JOBID` to the job ID printed by
the first command. Choose a new `--id` for a new run so earlier output stays intact.

```bash
source env.sh
python scripts/prep_dapo.py --out "$SSRL_SCRATCH/data/dapo_math17k_unique.jsonl"
bash scripts/engaging/submit.sh smoke
bash scripts/engaging/submit.sh opt_final --after "$SMOKE_JOBID" --parallel 1
bash scripts/engaging/submit.sh opt_confirm --after "$SMOKE_JOBID" --parallel 1
```

`opt_final` uses matched DAPO prompts and six arms, including the pool/graph
arm without sharing. `opt_confirm` uses disjoint prompts and compares stock
SparseSpec with two combined arms. Its primary analysis excludes blocks split
across nodes. `opt_8b` and `opt_8b_confirm` compare sharing with stock settings
on Qwen3-8B. See the [mechanism runbook](runbooks/2026-12-12-mechanism-jobs.md)
for kernel traces, exactness, overlap and the reference sampler. Use the archived
commits and per-cell settings below for historical reruns.

## CPU analysis of archived results

```bash
python -m zipfile -e results-2026-12.zip results/scratch/paper-evidence
A=results/scratch/paper-evidence/results-2026-12
M="$A/4-mechanism/mech_probe/20261213-0054/cells"
python scripts/analyze_overlap.py "$M/overlap_seed0" --heldout "$M/overlap_seed1" \
  --fig results/scratch/mechanism --json results/scratch/mechanism-overlap.json
python -X utf8 scripts/exactness.py "$A/5-correctness/exact_b1/20261213-0055"
```

The greedy diagnostic returns a nonzero status for the strict bit-identical
check. In the three sharing-only batch-1 arms, the archived result is zero token
divergences and some differences in stopping at the cap. The graph and larger
batch controls include token divergences. [Exactness result](reports/2026-12-13-mechanism-results.md)

The following standard-library check reads committed-token throughput directly
from the successful cells in the ZIP. It reproduces the rounded sharing-only
and confirmatory gains. The final comparison uses pairwise node matching
against the pool/graph arm. The confirmations require each entire block to
have completed on one node.

```bash
python - <<'PY'
import json
from collections import defaultdict
from pathlib import PurePosixPath
from zipfile import ZipFile

from scripts.analyze_opt import paired_ratio

plans = {
    "opt_final": ("gp", ("gp_s4", "gp_s7")),
    "opt_confirm": ("base", ("gp_s4", "gp_s7")),
    "opt_8b_confirm": ("base", ("s4",)),
}
blocks = defaultdict(lambda: defaultdict(dict))
with ZipFile("results-2026-12.zip") as archive:
    for name in archive.namelist():
        path = PurePosixPath(name)
        if len(path.parts) != 7 or path.name != "result.json":
            continue
        plan = path.parts[2]
        if plan not in plans:
            continue
        row = json.loads(archive.read(name))
        if row["status"] == "ok":
            block, arm = path.parent.name.split("_", 1)
            blocks[plan][block][arm] = (
                row["meta"]["slurm_node"], row["hook_summary"]["committed_tok_s"]
            )

for plan, (baseline, methods) in plans.items():
    for method in methods:
        pairs = []
        for arms in blocks[plan].values():
            if method not in arms or baseline not in arms:
                continue
            scope = (arms[method], arms[baseline]) if plan == "opt_final" else arms.values()
            if len({node for node, _ in scope}) == 1:
                pairs.append((arms[method][1], arms[baseline][1]))
        result = paired_ratio(pairs)
        print(f"{plan} {method} vs {baseline}: {result['gain']:+.1%}, n={result['n']}")
PY
```

The ZIP has compact `result.json` files, logs, per-request scored answers,
selected raw token outputs, and probe traces. It omits `iterations.jsonl` and
most full generated-token payloads. The exact phase breakdown, iteration-cost
fit, and original rollout-figure build require the full run directories from
the experiment owners or an equivalent rerun. The published
[figures and plotted values](reports/figures/rollout-opt) and
[kernel and overlap summaries](reports/figures/mech) are tracked. To redraw the
three earlier rollout figures from the archived measurements and published fit
and accuracy values, use the following command after extracting the ZIP.

```bash
python -X utf8 - <<'PY'
import json
from pathlib import Path

from scripts.make_report import collect, fig_cost, fig_quality, fig_throughput

root = Path('results/scratch/paper-evidence/results-2026-12/2-optimizations-qwen3-1.7b')
out = Path('results/scratch/archived-rollout-figures')
out.mkdir(parents=True, exist_ok=True)
numbers = json.loads(Path('docs/reports/figures/rollout-opt/numbers.json').read_text())
runs = [root / 'opt_ablation/20261210-2138', root / 'opt_system/20261210-2139']
cells = [cell for cell in collect(runs, set(numbers['excluded'])) if cell['config'] != 'dense']
fig_throughput(cells, out / 'throughput.png', numbers['arms']['base']['tok_s'][0])
cost = numbers['cost']
points = [(point['score_layers'], point['ns_per_verify_kv']) for point in cost['points']]
fig_cost(points, cost['dense_ns_per_kv'][0], cost['fit'], out / 'verify_cost.png')
quality = {arm: values for arm, values in numbers['quality'].items() if arm != 'base'}
fig_quality(quality, out / 'quality.png')
PY
```

With the full Engaging run directories pulled into `results/remote/engaging`,
the following analysis uses real measurements. The plotting invocation rebuilds
the earlier rollout-optimization report figures. See the paper for its final
figures and the [opt_final report](reports/2026-12-12-opt-final-results.md) for
the final cost and quality settings.

```bash
E=results/remote/engaging
python scripts/analyze_opt.py "$E/results/opt_final/20261211-1215"
python scripts/analyze_cost.py "$E/results/opt_final/20261211-1215"
python scripts/analyze_quality.py "$E/results/opt_final/20261211-1215" \
  --gt "$E/data/dapo_gt_seed0_1.json"
python scripts/make_report.py --out results/scratch/rollout-figures \
  --runs "$E/results/opt_ablation/20261210-2138" "$E/results/opt_system/20261210-2139" \
  --dense-runs "$E/results/controller_v2/20261201-v2" --gt "$E/data/dapo_gt_seed0_1.json" \
  --exclude opt_system/20261210-2139/rep2_base opt_system/20261210-2139/rep3_full_s4
```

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

The preregistrations identify the analysis protocol and commits that predate
measurement. [Final throughput predictions](decisions/2026-12-11-opt-final-predictions.md) ·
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
