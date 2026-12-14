# Release checklist

Status applies to the local `final-open-source-release` branch. See the
[reproduction guide](reproducibility.md) for the source and figure mapping.

| Rubric dimension | Verification | Status |
| --- | --- | --- |
| Accessibility | [Public GitHub repository](https://github.com/HMaksumic/sparsespec-rl) and upstream SparseSpec source are readable without MIT credentials. | Verified for the existing public source |
| Accessibility | Release contains optimization and controller code, native integration and patches, GRPO and weight sync, runners, tests, licenses and evidence. | Verified in the release tree |
| Accessibility | Fresh unauthenticated access to the release branch and its new reproduction files. | Pending owner approval and publication |
| Documentation | README, installation, archive replay, device requirements, limitations and exact source mappings. | Verified in the release tree |
| Usability | `reproduce_cpu.sh check`, `reproduce_cpu.sh figures`, and `reproduce.sh paper --dry-run` from an isolated Linux checkout. | Verified locally |
| Usability | Normalized plots, provenance and discrepancy checks from original archived data. | Verified for available inputs |
| Usability | Native inference, GRPO smoke and full paper allocation. | Launch paths provided, live verification requires compatible GPU resources |
| Usability | GitHub Actions CPU validation and replay. | Workflow provided, hosted execution follows publication |

The archive replay verifies the headline throughput, accuracy and matched GRPO
rates from original counters and scored records. The batch timeline uses
scheduler heartbeats. The verification-cost plot redraws the published fit and
final summaries. Refitting it and reconstructing instantaneous throughput
require the original per-iteration data or a fresh run.

All three research archives remain in their original form. They include
historical cluster paths in their logs. The released paper, archive publication
and branch publication are repository-owner decisions.
