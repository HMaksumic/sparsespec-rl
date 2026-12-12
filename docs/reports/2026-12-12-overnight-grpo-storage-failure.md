# Overnight GRPO continuations: retained results and storage failure

The downloaded metrics and logs for jobs 32731664 (dense), 32731675 (fixed) and
32731677 (adaptive) were inspected locally. Each job resumed its own step-10
checkpoint, using up to four concurrent requests, a 6 GiB inference engine,
64-token prefill chunks, and the original 4,096-token response cap. The production
batch remains eight prompts × eight responses. Input fingerprints were reused
from the trusted checkpoint, not freshly recomputed.

## What completed

All three stdout logs show step 20 completing scoring/optimization and policy
weight synchronization, followed by `GRPO stage: save checkpoint step=20`.
Dense and fixed then report `OSError: [Errno 122] Disk quota exceeded` while
writing the checkpoint completion manifest. Adaptive's stderr ends during
generation without a captured traceback; its stdout does reach the same final
checkpoint-saving stage. Its precise terminal exception is therefore not
available in the downloaded evidence, though the concurrent quota exhaustion
is a strong explanation.

All three primary JSONL files have complete, parseable rows for steps 11–19.
Their `.run.json` sidecars retain steps 1–10 from each original run. Combining
those yields **19 recorded steps per arm**, with no missing step indices and
finite recorded losses, gradients and rewards. Nine updates are recorded in
each continuation. Adaptive's original all-zero-reward step 2 accounts for its
one fewer update over the combined history.

Step-20 optimization ran, but its reward metrics were not persisted in these
logs: the old trainer wrote the step record after attempting the checkpoint.
No usable final step-20 checkpoint is established by the evidence. Incomplete
checkpoint staging is normally removed by the writer on failure. The data must
not be described as a fully recorded 20-step result or a successful final save.

## Descriptive reward results

| Arm | Recorded steps | Correct / responses | Mean reward | Truncated fraction |
|---|---:|---:|---:|---:|
| Dense | 1–19 | 435 / 1,216 | 35.77% | 38.32% |
| Fixed | 1–19 | 430 / 1,216 | 35.36% | 44.82% |
| Adaptive | 1–19 | 360 / 1,216 | 29.61% | 49.67% |

For the new continuation only:

| Arm | Recorded steps | Correct / responses | Mean reward | Truncated fraction |
|---|---:|---:|---:|---:|
| Dense | 11–19 | 201 / 576 | 34.90% | 19.97% |
| Fixed | 11–19 | 217 / 576 | 37.67% | 34.20% |
| Adaptive | 11–19 | 197 / 576 | 34.20% | 29.51% |

These remain training reward/optimization sanity checks. Each arm follows its
own learned policy; these numbers establish neither reward equivalence nor
held-out accuracy. **All efficiency comparisons must still come from the separate
frozen-checkpoint rollout jobs**, not these training job runtimes. Concurrency
also changes from one in steps 1–10 to four in the continuation, and input hashes
were trusted, so the mixed history must retain those provenance labels.

## Storage diagnosis and changes

The supplied quota report shows HOME at 182.3 / 200 GB, while SCRATCH and POOL
have unused 1 TB quotas. Approximately 17.7 GB of HOME allowance is smaller than
one full FP32 model + Adam checkpoint (roughly 20 GB), and three final saves were
attempted concurrently. Downloading files to the Mac does not remove their
server copies or free HOME quota.

The trainer now writes a small completed-step journal before checkpoint saving.
Retention defaults to one complete checkpoint per checkpoint directory, pruning
older siblings only after the new checkpoint has been atomically published.
Failure leaves the previous checkpoint intact. This bounds persistent storage
but still requires enough space for a replacement during its write. Moving
checkpoint storage to the separate ORCD SCRATCH filesystem addresses that
immediate capacity problem without discarding the restart point.

Existing downloaded files were not altered. The writer change cannot recover
step-20 metrics or model tensors that the earlier processes did not preserve.
