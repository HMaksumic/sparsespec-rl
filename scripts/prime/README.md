# Benchmarking on a rented GPU (Prime Intellect)

The flow: rent one **H100 SXM** with a **CUDA devel image** (CUDA ≥ 12.8; `nvcc` is
required), then:

```bash
# locally
scripts/prime/push.sh root@<ip> <port>              # IP/port from `prime pods status <pod-id>`

# on the instance
cd sparsespec-rl
SSRL_INSTANCE_TYPE="1x H100 SXM5 80GB, <provider>" bash scripts/prime/setup.sh   # ~20-40 min
source env.sh
bash scripts/prime/smoke.sh                          # dense + PillarAttn on 16 requests
python scripts/preflight.py --require-sxm            # at the start of EVERY session

# locally, before stopping the instance (its disk may not persist)
scripts/prime/pull_results.sh root@<ip> <port> h100-a
```

What each script does:

| Script | Where | What |
|---|---|---|
| `push.sh` | local | rsync the repo, including `.git`, so results record the commit. Never deletes remote files. |
| `setup.sh` | instance | Checks GPU, driver and `nvcc` first. Then: Python 3.12 venv, `torch==2.8.0` pinned via constraint, SparseSpec + submodules in README order, this repo + tests, Qwen3-1.7B weights. Writes `env.sh`, runs preflight. Re-runnable. |
| `smoke.sh` | instance | Smallest `serve/run.py` run with `kv_cache=full` and `pillar`. Not a benchmark. |
| `../preflight.py` | instance | Fails if not H100 SXM, or if measured copy bandwidth is < 2.4 TB/s (PCIe, throttled or shared box). Records versions, commits and pip freeze to `results/env/`. |
| `pull_results.sh` | local | rsync `results/` and `logs/` back to `results/remote/<label>/`. |

Setup knobs: `SPARSESPEC_REF` (pin to the commit that setup.sh prints, so the whole team
builds the same thing), `TORCH_VERSION`, `TORCH_INDEX`, `DATA_DIR`, `ALLOW_ANY_GPU=1`
(bring-up only), `INSTALL_EVAL_SUITE=1` (SparseSpec's math eval; pulls an unpinned
`flash_attn` build).

Rules for numbers that go on the poster:
* Run every config of one comparison on **one instance**. Interleave them (A B C D E, A B C D E, …).
* Never put rented-box and Engaging numbers in the same plot. `meta.provider` tells them apart.
* On-demand, not spot. Stop the instance when idle, after pulling results.
