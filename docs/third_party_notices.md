# Third-party notices

The [MIT license](../LICENSE) covers this repository's original code.
The release includes integration patches for Apache-2.0 projects and
evaluation evidence with its own attribution.

| Material | Upstream and changes |
| --- | --- |
| [SparseSpec integration patch](../patches/sparsespec-integration.patch) | [SparseSpec at 5c9616c](https://github.com/sspec-project/SparseSpec/tree/5c9616c9af109ecec0fdf193221d3f5be6f05922). The patch changes the inference entry point, communicator and two schedulers. The diff identifies the modified files and lines. |
| [FlashInfer cooperative-grid patch](../patches/flashinfer-cooperative-grid.patch) | [FlashInfer at fd1c44a](https://github.com/flashinfer-ai/flashinfer/tree/fd1c44a4f76431e019f796ba561c786edf5e8e7f). The patch changes cooperative-grid handling in the attention scheduler and persistent kernel headers. |

The [Apache-2.0 license text](../results/experiments/2026-12-11-l40s/LICENSE-DATA-APACHE-2.0.txt)
applies to the upstream Apache-licensed material. The
[published evidence notices](../results/experiments/2026-12-11-l40s/THIRD_PARTY_NOTICES.md)
cover DAPO-Math-17k and the retained L40S evidence. Model weights are obtained
from the upstream model repositories during native setup.
