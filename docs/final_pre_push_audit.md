# Final pre-push audit

**Verdict: NOT READY — BLOCKERS REMAIN.** The requested release revision
implements cross-layer score sharing and its headline throughput results
recompute. The paper describes both replication draws as entirely new.
The original and confirmatory sets share DAPO ID 7264, with identical prompt
content, in both model sizes. The separate audit branch documents 63 new
problems and one reused problem. Author-approved wording or an erratum is
required before publishing the paper with the release. The throughput estimates
below describe the original 64-problem workloads.

The [paper verification matrix](paper_verification_audit.md) traces individual
claims through code, executable configurations, retained evidence and
independent calculations.

## Source and evidence

| Item | Verified identity |
| --- | --- |
| Requested local branch | `final-open-source-release` at `bf15bebadbc6e5b02b4368d120cb8c0e8a03aac5`, tree `2fa0b94e796ba241252bc31f5e274615cba22e83` |
| GitHub main | Advanced during the audit from `eafd41e00e532233bb041e18d3cba8a2c1ee674c` to `ec12de39d410c1d633576536af6b1e4b51c2b74c`. |
| Pinned dependencies | SparseSpec `5c9616c9af109ecec0fdf193221d3f5be6f05922` and its FlashInfer submodule `fd1c44a4f76431e019f796ba561c786edf5e8e7f` |
| [Final PDF](final-paper.pdf), 11 pages | SHA-256 `42bd695f2a438bc0dc5804ac2a72653084b639ca67b53d4b1930f794dfaef6e2`. Matches the supplied final PDF. Corresponding final LaTeX was unavailable in the authorized local search. |
| [H200 evidence ZIP](../results-2026-12.zip) | SHA-256 `e88c5bd044141808ed45fd029305a76d6ab983ef8d9100ffab27c1bb6c144383` |
| [Controller TAR](../results-controller_v2.tar.gz) | SHA-256 `491ed42101e93e8af9f7fc4492b419fe8ce1d5b0ff9b970fec8bc5723901bc25` |
| [Legacy TAR](../results.tar.gz) | SHA-256 `96a988e66cae7f34c1da81a875ff456dbdb3de519c5b2428f43200b338f18d2c` |

The baseline checkout was clean when the audit began. It contains
`reproduce.sh`, both Python release entry points, release workflow tests,
CI, documentation, launchers, two integration patches and the original
evidence. The cleanup deleted the old `.claude` agent configuration.
The release changed no historical root-archive or retained-experiment bytes
relative to the original GitHub base. Audit edits were made in a separate
`final-open-source-audit` worktree. GitHub main gained three commits for the
interactive demo, MP4 and Engaging reproduction documentation while the audit
ran. The original checkout also acquired a local README modification during
the audit. These changes are outside the pinned revision and were left intact.
The audit branch still starts from the requested SHA. The diverged GitHub main
requires reconciliation before this release can be integrated there.

[Open PR #6](https://github.com/HMaksumic/sparsespec-rl/pull/6) at `c4ad067`
contains a separate adapter path. [Open PR #7](https://github.com/HMaksumic/sparsespec-rl/pull/7)
at `a2d63d8` includes additional H200 GRPO work, including a limited B=34
configuration outside the paper's L40S training experiment. Neither is needed
to reconstruct the audited performance figures. Both were reviewed without merging.

| Historical H200 plan | Recorded checkout revisions |
| --- | --- |
| `opt_final` | `92881d659428a30a45f05b92311671faca0f98b3` |
| `opt_confirm` | `103fa4b3bd18db5ae1b7d8bfe56880c023b9b707`, `ef0ee28737bf38eaae2ef48dccd4d78558d270fb` |
| `opt_8b` | `103fa4b3bd18db5ae1b7d8bfe56880c023b9b707`, `3a390ef05093659d007d7199a9a8eb38a8e4725e` |
| `opt_8b_confirm` | `bb1a44002960a17847a9c459d9eb5acc8733b774` |
| `mech_probe` / `exact_b1` | `3a390ef05093659d007d7199a9a8eb38a8e4725e` and `bb1a44002960a17847a9c459d9eb5acc8733b774` for probes; latter for greedy |

GRPO version records identify Slurm jobs, inference implementation and source
fingerprints per segment. The three arms' Git commit fields are null. The
[GRPO matrix](paper_verification_audit.md#grpo-integration) lists each job
and fingerprint and documents the provenance gap.

| Analysis at requested revision | Git blob | Last touching commit |
| --- | --- | --- |
| `scripts/analyze_opt.py` | `518a6277ead65539ea3422c692a7fc6a8e1f7e0e` | `bb1a44002960a17847a9c459d9eb5acc8733b774` |
| `scripts/analyze_cost.py` | `464f04b163b889568f8162826009b14d3f8ceba4` | `e6577f8aa00f4111e6cf19487fd990f3eab9202e` |
| `scripts/analyze_kernels.py` | `c1c5917b9bf5a61a4ce8dd7cd73c12533222f1aa` | `1bef8363fdb60fe3a33c1e80b34cf53a28f471e1` |
| `scripts/analyze_quality.py` | `1357ce9651dcb8d9eb1bfc596aeb67f2be75c82f` | `1bd5950e3701f5ee76a51c6d3a546675e4a80d07` |
| `scripts/make_report.py` | `38b66cdbd5d1fc343e33710342ee23728bfbb0f8` | `bcf90e935fd5213ad7e05983f38b7219471656e3` |
| `tools/verify_release.py` | `fbdca26828e71f505226d1cea521d5057d7b82eb` | `bcf90e935fd5213ad7e05983f38b7219471656e3` |

## Experimental reconstruction

| Result | Paper | Independent result |
| --- | --- | --- |
| 1.7B stock / pool+graphs / groups 2, 4, 7 | 8,110 / 8,427 / 9,213 / 9,620 / 10,003 tok/s | 8109.849 / 8426.961 / 9212.896 / 9620.414 / 10002.638 |
| Combined vs stock | +3.9 / +13.6 / +18.6 / +23.3% | +3.910 / +13.601 / +18.626 / +23.339% |
| Sharing-only, groups 2, 4, 7 | +8.5 / +13.3 / +17.7% | +8.530 / +13.334 / +17.735%. Group-2 upper t endpoint 12.5666%, displayed 12.6% vs paper 12.5%. |
| 1.7B confirmation vs stock; s7 vs s4 | +20.2 / +25.8%; +4.7% | +20.180 [15.634,24.904] / +25.791 [23.974,27.635]%; +4.669 [1.558,7.876]% |
| 8B prediction / original / confirmation | +9.5 / +10.7 / +11.4% | +9.5% from retained prediction inputs / +10.652% across three blocks / +11.434% [6.905,16.155] over three intact same-node blocks |
| Ordinary / stock / group 4 / group 7 time | 15.3 / 9.6 / 8.1 / 7.8 min | 15.3479 / 9.5634 / 8.1182 / 7.7558 min |
| Ordinary / stock / HF accuracy | 47.5 / 60.9 / 61.7% | 47.4609 / 60.9375 / 61.7188%. HF–ordinary +14.2578 pp [9.1797,19.4824]. |
| Later GRPO dense / fixed / sharing rollout | 484 / 425 / 414 tok/s | 483.972 / 425.004 / 414.274 tok/s, 40 steps per arm at concurrency 4 |
| GRPO fixed and sharing acceptance; updates | 78.2% / 75.0%; 50 / 49 / 50 | 78.1836% / 75.0294%; 50 / 49 / 50 |

Table 1's exact Welch bounds are a **MINOR** open calculation detail. Welch on
log rates came closest. The two confirmation intervals use a t interval over
log rate ratios in intact same-node blocks. Initial sharing-only intervals use
a t interval over arithmetic relative gains for each matched pair. Each
accuracy bootstrap uses DAPO problem units. Removing the overlapping problem
moves the 1.7B group-7 confirmation from −1.6406 pp [−3.2422,−0.0391] to
−1.5873 pp [−3.1746,0.0000]. Pooled by raw ID, the estimate is −0.2215 pp
[−1.5157,+1.1220].


## Figures, correctness and evidence retention

| Item | What the release regenerates | Status |
| --- | --- | --- |
| Fig. 1 | Conceptual architecture in PDF, verified against source mapping and GPU launch counts | PASS |
| Fig. 2 | Batch-time bars and paired accuracy plot from historical counters and answer labels | PASS |
| Table 1 | Row means, gains, accuracy and paired-run checks in CSV/JSON. Exact Welch intervals and one endpoint differ. | PARTIAL |
| Fig. 3 | Active and completed requests from paired scheduler logs. The original 15-second committed-token throughput curve and half/90% token times require the full timed record. | PARTIAL, MAJOR |
| Fig. 4 | Summary-based plot from retained fit/means. Raw iteration-KV inputs and the original prediction interval calculation are unavailable. Raw traces independently show score launch reductions. | PARTIAL, MAJOR |
| Fig. 5 | Trailing five-step reward and per-step throughput from three saved histories, with first-ten concurrency difference marked | PASS |

The pinned sampler still applies the target/proposal test, residual recovery
and bonus tokens. The optimization changes sparse draft KV selection, leaving
full-attention verification in place. Native historical profiles show 28, 15,
9 and 6 score launches per active step. Batch-one sharing alone matches the
common greedy prefix on all 16 prompts. Combined graph/cache configurations
and larger batches show divergence in archived controls. The independent HF
accuracy experiment supports the documented ordinary-decoding discrepancy.
A full per-token diagnostic and root cause remain open. The release retains the
original ordinary implementation as a speed reference. Neither the HF
comparison nor the greedy probe proves exact distributional equivalence.

The native environment distinguishes the research throughput setup from the
inference API build. The reference H200 logs identify the H200 and driver
595.112.07. The Engaging build uses CUDA toolkit 12.9.1 with PyTorch 2.8
CUDA 12.8 wheels and pinned SparseSpec/FlashInfer fork revisions. The smoke
documentation uses Linux CUDA 12.8 and H200 or L40S with a local checkpoint.
The audit verified both upstream patches with `git apply --check` against
their exact clean pinned sources. It did not execute either GPU build.

Read and hash verification covered all manifest file entries and full root
archive streams. The ZIP has 1,044 entries, the controller TAR 137 and the
legacy TAR 1,044. No traversal, duplicate member names or unsafe entry types
were found in these three bundles. The ZIP/controller, ZIP/legacy and
controller/legacy pairs share 1, 1 and 2 distinct regular-file hashes,
respectively. The historical TARs contain separate controller/calibration
evidence. The replay consumes the primary ZIP and the separately committed
compact L40S records. Mechanism regressors, full response text and some
first-party deployment source fingerprints cannot be restored from aggregate
data. The headline values in the verifier are tolerance checks. Figure 4
takes previously derived values as explicitly labeled inputs.

## Fresh-clone verification and native workflow

Baseline checkout was an isolated, detached Linux/WSL clone of the exact
requested Git commit with Python 3.12.3 and a fresh virtual environment. The host
lacked its OS `python3.12-venv` package, so pip was bootstrapped in the isolated
environment before using the documented Torch 2.8 CPU and project extras
installation commands. The functional audit commit used the same isolated
environment with the newly checked-out source and new output directories.

| Command | Requested release | Audit change set |
| --- | --- | --- |
| `bash reproduce.sh check` | Exit 0, `No broken requirements found.`, all tracked Bash files passed syntax checks, archive verification passed, `296 passed in 32.61s`, zero failures/skips | Exit 0, archive checks passed, `297 passed in 36.89s`, zero failures/skips. Both prompt overlaps reported. Includes the new status regression. |
| `bash reproduce.sh figures` | Exit 0; five PNGs, `throughput-and-accuracy.csv` and `summary.json` | Exit 0; regenerated the same artifacts with explicit prompt intersections in JSON |
| `bash reproduce.sh paper --dry-run` | Exit 0; nine plan descriptions, zero submissions | Exit 0; smoke 3, Final 24, Confirm 15, 8B with probes 15, 8B confirmation 8, two 12-cell exploratory runs, mechanism 7, exactness 8. Zero submissions or output directories. |
| `bash reproduce.sh paper-status` | Missing plan regression exercised | Empty counts, foreign plan summaries and genuine counts for an individual plan covered by CPU tests. Live post-job analysis awaits completed GPU jobs. |
| `bash reproduce.sh smoke` / `grpo-smoke` / live paper | BLOCKED | INFO. Only an RTX 3050 with 6 GB was available. Native launch paths were inspected and exercised with CPU mocks where applicable. No local weights were downloaded and no GPU commands or jobs ran. |

The wrapper requires `--yes` before live work. It distinguishes login-node
submission, allocations and a standalone host. `paper` validates prepared
dataset and local model assets, records the dataset digest and available
checkpoint revision/config hash, then sends a smoke dependency to the Slurm
plans. The plan runner records source SHA, attempt, node and status. Slurm
sweeps support bounded retries, continuations and restart from unfinished
cells. Checkpoint resume for the separate GRPO recipe identifies the training
state and restores policy version. The release saves initial Slurm job IDs.
Operational cancellation and successor job status rely on Slurm and the per-plan
logs. Matching plan identity and counts now gate paper-status completion.
The independent HF reference, long GRPO training and optional probes use the
documented separate recipes.

## Open-source rubric and hygiene

| Criterion | Assessment |
| --- | --- |
| Accessibility | Source and launch scripts are in the release tree. Pinned upstream repositories and both patch bases were retrieved. Actual unauthenticated access to the release branch awaits publication. Exact trainer deployments remain a documented historical-provenance limitation. |
| Documentation | README and guide describe prompt overlap, total context limit, the historical ordinary comparison, the stock proxy and partial figure regeneration. The title and five authors match the PDF. The package description identifies cross-layer sharing. GitHub's repo description still names the original adaptive-budget project. A local scan checked 147 links across 32 Markdown files with zero failures. |
| Usability | Offline CPU replay and plan discovery pass in Linux. Native launch flags, assets, hardware, account and output paths are documented. Full GPU execution and full raw-data regeneration remain unverified. |
| CI | The pull request / manual GitHub Actions workflow uses pinned public actions and CPU dependencies, no organization secrets, no GPU and read-only contents. It runs all three verified commands with failures propagated. Hosted execution on the audited release is pending. |
| Security and licensing | Source, archive text and nested compressed log scans found zero common credential-shaped matches. No model-weight/checkpoint trees, committed environments, caches or broken symlinks were found. Historical logs and source provenance carry cluster usernames, paths and host/account metadata. Retain legitimate provenance and ask the release owner to review these locations before public upload. Original code has MIT license and upstream patches have Apache-2.0 attribution, with a [third-party notices page](third_party_notices.md). The largest retained root artifact is about 97 MiB. |

## Publication actions

1. **BLOCKER.** Correct the disjoint-problem claim in the paper or a conspicuous
   author-approved erratum. Use “a separately seeded 64-problem draw with 63 new
   problems and one reused problem” for both model sizes. Retain the throughput
   estimates for the observed workload and report the accuracy sensitivity.
2. **MAJOR.** Document Figure 3 and 4's missing underlying data at release and
   restore it if an exact raw-data replay is a publication requirement. Clarify
   the cost prediction interval method and preserve the 8B prediction timing
   disclosure. Inspect existing experiment storage for the original source-tree
   fingerprints before asserting the exact GRPO deployment is reconstructable.
3. **MAJOR.** Frame the reference comparison as empirical evidence. Ordinary
   decoding's numerical discrepancy remains unresolved. Keep the historical speed
   reference labeled and qualify the stochastic exactness language.
4. **MINOR.** Correct the graph-bucket count to 19, the maximum-length description
   to total context, and the group-2 upper CI endpoint to 12.6%. Recover the
   original Table 1 interval formula or publish the audit formula and label it.
   Clarify GRPO step-sum timing and first-ten acceptance denominators.
5. **MAJOR.** Preserve the newer GitHub main demo and documented Engaging
   updates when integrating the release. Test the resulting commit before
   publication.
6. **INFORMATIONAL.** Review intended historical attribution and cluster metadata
   with the owners. After publication is approved, verify public branch access
   and hosted Actions. Record a native smoke on supported hardware when available.
   Update the GitHub description to reflect the score-sharing paper at publication.

The audit preserves the paper and original experimental evidence. All code
changes are limited to release verification and status reporting.
