# L40S experiments: separate GRPO reward checks and rollout efficiency

Start with the [analysis](../../../docs/reports/2026-12-11-separated-grpo-rollout-analysis.md).

**GRPO ran separately as a reward/optimization sanity check. All efficiency
metrics come from frozen-checkpoint rollout jobs. This is not an integrated
end-to-end GRPO speedup experiment.** L40S memory limits prevented our trainer
from retaining full training state and a large concurrent rollout/KV workload
on the same GPU at once.

## Validity of the results

- The rollout schedule completed 73/73 cells across two allocations, reusing
  successful base-model cells after a trained-checkpoint initialization failure.
- Base-Qwen rollout measurements are preliminary usable evidence, subject to the
  numerical/sampling-exactness caveats in the analysis.
- **Reloaded `fixed-step10` rollout measurements are quarantined.** They produced
  incoherent text, zero natural-workload rewards and roughly 1-2% acceptance.
  The analysis identifies a path-dependent native Qwen3 normalization defect.
  Those rows remain in the raw evidence for audit, not as valid post-training
  efficiency conclusions.
- Rewards did not exactly match across GRPO arms; no reward-equivalence or
  held-out-accuracy claim is made.
- The original automatic `rollouts/report.html` and archive are preserved
  byte-for-byte. Their `passed: true` means execution completion, not scientific
  validity. The curated analysis and this README supply the validity assessment.

## Included evidence

| Location | Contents |
|---|---|
| `training/{fixed,adaptive,dense}/grpo-*.jsonl.gz` | Complete downloaded training step logs, losslessly compressed; no steps or native metric arrays removed |
| `training/*/steps.jsonl` | Readable compact step records; excludes redundant run metadata and large raw inference/decision arrays, which remain in the compressed originals |
| `training/*/*.run.json` | Original run provenance, parameters, model/data/source hashes |
| `training/adaptive/controller-calibration.json` | Calibration used in adaptive GRPO; verified against its recorded SHA-256 |
| `training/*/inference-*` | Original stdout and losslessly compressed stderr |
| `training/reward-checks.csv` | Reward-only summary for the common first ten steps and each full recorded run |
| `rollouts/metrics.tar.gz` | Original downloaded rollout evidence bundle |
| `rollouts/cell-metrics.json.gz` | All 73 compact cell records, losslessly compressed |
| `rollouts/metrics.csv`, `requests.csv` | Readable cell and response metrics |
| `rollouts/paired-speedups.csv`, `validity.json` | Convenience comparison table with explicit per-checkpoint validity labels |
| `rollouts/summary.json`, `headroom.json`, `calibration-*.json` | Original ratios/intervals, controls, calibration, headroom and loader-repair audit |
| `rollouts/manifest.json`, `workloads.json`, `examples.jsonl` | Reproducibility metadata, input tokens and saved text examples |
| `figures/` | Curated plots: training rewards/truncation only, and base-checkpoint rollout efficiency only |
| `evidence-manifest.json`, `SHA256SUMS` | Published-file sizes/checksums and original uncompressed hashes for gzip files |
| `code-source-map.json` | Published code commit IDs/content hashes versus the measured source hashes; equality is not assumed |
| `context/poster-controller-v2-evidence.json` | Compact evidence from the earlier poster's `controller-v2-results` archive, retained as context |

Original logs retain their recorded server/local path strings as provenance;
those strings are not instructions to access a publisher's filesystem. The
analysis uses repository-relative links. Regeneration of plots and tables does
not require model weights or CUDA.

Source hashes in the original logs are authoritative for the measured working
trees. This publication also includes subsequent maintenance/export tooling;
the published checkout must not be assumed byte-identical to every historical
run merely because its parameters match.

Intentionally excluded: model/optimizer checkpoints, environments, credentials,
the full DAPO corpus, and per-cell native traces that were never downloaded from
the server. This is all of the available downloaded evidence used by the analysis,
not a claim that every server artifact is mirrored in Git.

## Verify and read

From this directory, on Linux:

```bash
sha256sum -c SHA256SUMS
```

On macOS:

```bash
shasum -a 256 -c SHA256SUMS
```

Read a full training log without expanding it on disk:

```python
import gzip, json
with gzip.open('training/fixed/grpo-32518652.jsonl.gz', 'rt') as stream:
    rows = [json.loads(line) for line in stream]
```

The original bundle can be extracted to a separate directory. The existing
`scripts/rollout_experiment.py --report-only --out EXTRACTED_DIRECTORY` regenerates
the automatic report with the reports dependencies installed. It reproduces
mechanical measurements, including the quarantined rows; use the curated figures
and analysis for conclusions.

The exporter is `tools/export_experiment_evidence.py`. It uses explicit input
filenames, streams compression, and never traverses checkpoint/model directories.

## Attribution

DAPO prompt-derived portions originate from
[BytedTsinghua-SIA/DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k),
whose dataset page lists Apache-2.0. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
and [LICENSE-DATA-APACHE-2.0.txt](LICENSE-DATA-APACHE-2.0.txt). The full corpus is not
redistributed here. Repository code/analysis follow the repository license;
third-party data portions retain their original license.
