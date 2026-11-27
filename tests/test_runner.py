"""scripts/engaging/runner.py: plans, cell claiming, failure handling and the run.py dry run."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("runner", ROOT / "scripts" / "engaging" / "runner.py")
runner = importlib.util.module_from_spec(spec)
sys.modules["runner"] = runner
spec.loader.exec_module(runner)

CAP = {"cap_tokens": 485115, "max_mem_per_rank_gb": 54, "pool_tokens": 475917, "max_batch_size": 256, "s_max": 0.2,
       "host_pinned_gib": 76.2, "host_mem_need_gib": 101}

GOOD_LOG = """tokens per rank: 464K
| time (s) | 12.5 |
| Output Throughput (tok/s) | 1000.0 |
| Acceptance Rate | 55.0 |
"""


# ---- plans --------------------------------------------------------------------------------
def test_plans_are_well_formed_and_within_the_kv_cap():
    for name, make in runner.PLANS.items():
        cells = make()
        assert len({c.tag for c in cells}) == len(cells), name
        for c in cells:
            assert c.max_batch_size <= CAP["max_batch_size"] and c.budget_ratio <= CAP["s_max"]
            assert c.est_s < c.timeout_s
    sweep = runner.plan_sweep_fixed()
    assert len(sweep) == 2 * 3 * 5
    blocks: dict[str, list] = {}
    for c in sweep:
        blocks.setdefault(c.block, []).append(c.config)
    for i, cfgs in enumerate(blocks.values()):
        assert sorted(cfgs) == sorted(runner.CONFIGS)
        assert cfgs[0] == runner.CONFIGS[i % 5]  # order rotates per block
    assert all(c.asserts for c in runner.plan_smoke()) and not any(c.asserts for c in sweep)


def test_run_py_args_use_integer_gb_and_cell_values():
    c = runner.plan_sweep_fixed()[0]
    argv = runner.run_py_args(c, "Qwen/Qwen3-1.7B", 54, "/x")
    assert argv[argv.index("--max_mem_per_rank") + 1] == "54"
    assert argv[argv.index("--kv_cache") + 1] == c.kv_cache
    assert argv[argv.index("--max_batch_size") + 1] == str(c.max_batch_size)


# ---- run.py extraction (no imports executed) ----------------------------------------------
FAKE_RUN_PY = '''
import argparse
import torch_that_does_not_exist   # importing run.py would fail, extraction must not
def get_req_queue(num_requests, dataset_name, tokenizer, clip_length=1024):
    return [Request(token_ids=[1, 2], desired_output_length=clip_length) for _ in range(num_requests)]
if __name__ == "__main__":
    """docstring"""
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--max_mem_per_rank", type=int, default=None)
    argparser.add_argument("--kv_cache", type=str, default="full")
    argparser.add_argument("--admit_policy", type=str, default="naive")
    args = argparser.parse_args()
    assert args.admit_policy != "naive" or args.kv_cache == "full"
    run_everything()
'''


def test_extract_run_py_validates_without_importing(tmp_path):
    p = tmp_path / "run.py"
    p.write_text(FAKE_RUN_PY)
    parser, asserts, grq = runner.extract_run_py(p)
    assert len(asserts) == 1 and grq.name == "get_req_queue"
    ns = runner.validate_run_py_args(parser, asserts, ["--max_mem_per_rank", "54", "--admit_policy", "offloading"])
    assert ns.max_mem_per_rank == 54
    with pytest.raises(ValueError, match="invalid int value"):
        runner.validate_run_py_args(parser, asserts, ["--max_mem_per_rank", "54.982"])  # the bug of job 30553037
    with pytest.raises(ValueError, match="unrecognized"):
        runner.validate_run_py_args(parser, asserts, ["--no_such_flag"])
    with pytest.raises(AssertionError):
        runner.validate_run_py_args(parser, asserts, ["--kv_cache", "pillar"])  # naive admission + pillar


# ---- failure classification ---------------------------------------------------------------
@pytest.mark.parametrize("tail,kind", [
    ("ImportError: libfoo.so: undefined symbol", "env"),
    ("run.py: error: argument --max_mem_per_rank: invalid int value: '54.982'", "env"),
    ("ValueError: Missing required HF config fields: ['rope_theta']", "env"),
    ("terminate called after throwing an instance of 'std::bad_alloc'", "env"),
    ("RuntimeError: CUDA error: uncorrectable ECC error encountered", "node"),
    ("OSError: [Errno 116] Stale file handle", "node"),
    ("AssertionError: total draft kv too large", "cell_fatal"),
    ("torch.OutOfMemoryError: CUDA out of memory", "failed"),
    ("Segmentation fault", "failed"),
    ("torch.distributed.elastic.multiprocessing.errors.ChildFailedError:\n  exitcode  : -9 (pid: 1)", "failed"),
    # datasets prints this when it *successfully* uses the cache (job 30612231 was mislabelled by it)
    ("Using the latest cached version of the dataset since AI-MO/aimo-validation-aime couldn't be found on the "
     "Hugging Face Hub (offline mode is enabled).\nTraceback (most recent call last):\nRendezvousConnectionError", "failed"),
    ("huggingface_hub.errors.LocalEntryNotFoundError: Cannot find the requested files", "env"),
    # job 30640664: pillar's top-k kernel vs /lib64's old libstdc++ (every sparse cell fails the same way)
    ("OSError: /lib64/libstdc++.so.6: version `GLIBCXX_3.4.29' not found (required by .../librapids_logger.so)", "env"),
    ("OSError: libfoo.so.1: cannot open shared object file: No such file or directory", "env"),
])
def test_classify_failure(tail, kind):
    assert runner.classify_failure(tail)[0] == kind


# ---- store / claiming ---------------------------------------------------------------------
def _store(tmp_path, cells=None, alive=lambda owner: True):
    return runner.Store(tmp_path / "out", cells or runner.plan_smoke(), owner_alive=alive)


def test_claim_is_exclusive_and_stale_locks_are_broken(tmp_path):
    st = _store(tmp_path, alive=lambda owner: True)
    tag = st.cells[0].tag
    assert st.try_claim(tag)
    assert st.state(tag) == "running"
    assert not st.try_claim(tag)  # held by a live owner
    dead = _store(tmp_path, alive=lambda owner: False)
    assert dead.state(tag) == "pending"
    assert dead.try_claim(tag)  # breaks the dead owner's lock (renamed, not deleted)
    assert any(p.name.startswith("lock.stale-") for p in dead.dir(tag).iterdir())
    assert dead.attempts(tag)[-1]["outcome"] == "abandoned"
    assert dead.counted_failures(tag) == 0


def test_next_cell_prefers_current_block_then_untouched_blocks_and_respects_time(tmp_path):
    st = _store(tmp_path, cells=runner.plan_sweep_fixed())
    first = st.next_cell(None, math.inf)
    assert first.tag == st.cells[0].tag
    assert st.try_claim(first.tag)
    assert st.next_cell(first.block, math.inf).block == first.block
    other = st.next_cell("no-such-block", math.inf)
    assert other.block != first.block  # an untouched block, not the half-claimed one
    assert st.next_cell(None, 60) == "out_of_time"


def test_estimate_uses_finished_cells_of_the_same_shape(tmp_path):
    cells = runner.plan_sweep_fixed()
    st = _store(tmp_path, cells=cells)
    c0 = cells[0]
    st.finish(c0.tag, {"status": "ok", "duration_s": 100.0})
    same = next(c for c in cells[1:] if c.shape == c0.shape)
    other = next(c for c in cells if c.shape != c0.shape)
    assert st.estimate_s(same) == pytest.approx(180.0)
    assert st.estimate_s(other) == other.est_s


# ---- the run loop with a fake run.py -------------------------------------------------------
class FakeRunner(runner.Runner):
    def __init__(self, store, script, time_left=lambda: math.inf, mem_limit=lambda: None, oom_kills=lambda: None):
        super().__init__(store, "Qwen/Qwen3-1.7B", Path("/nonexistent"), CAP, time_left=time_left, check_gpu_free=False,
                         mem_limit=mem_limit, oom_kills=oom_kills)
        self.script, self.calls = script, []

    def execute(self, cell, argv, log, timeout_s, env):
        self.calls.append((cell.tag, env.get("PYTHONOPTIMIZE")))
        self.envs = getattr(self, "envs", []) + [(argv, env)]
        rc, how, text = self.script(cell, len(self.calls))
        log.write_text(text)
        return rc, how


@pytest.fixture(autouse=True)
def _no_metadata_shellouts(monkeypatch):
    import sparsespec_rl.results as results

    monkeypatch.setattr(results, "gpu_info", lambda: [])


def test_all_ok_writes_results_and_status(tmp_path):
    st = _store(tmp_path)
    r = FakeRunner(st, lambda c, n: (0, "ok", GOOD_LOG))
    assert r.run() == runner.EXIT_OK
    assert all(st.state(c.tag) == "done" for c in st.cells)
    assert all(opt is None for _, opt in r.calls)  # smoke keeps asserts on
    s = runner.write_status(st, "smoke")
    assert s["done"] == 3
    rows = [json.loads(line) for line in (st.out / "runs.jsonl").read_text().splitlines()]
    assert rows[0]["output_tok_s"] == 1000.0 and rows[0]["pool_tokens_k"] == 464
    # a second job finds nothing to do and doesn't rerun anything
    r2 = FakeRunner(st, lambda c, n: pytest.fail("reran a finished cell"))
    assert r2.run() == runner.EXIT_OK


def test_sweep_cells_run_with_python_optimize(tmp_path):
    st = _store(tmp_path, cells=runner.plan_sweep_fixed()[:1])
    r = FakeRunner(st, lambda c, n: (0, "ok", GOOD_LOG))
    r.run()
    assert r.calls[0][1] == "1"


def test_pool_over_cap_halts(tmp_path):
    st = _store(tmp_path)
    r = FakeRunner(st, lambda c, n: (0, "ok", GOOD_LOG.replace("464K", "999K")))
    assert r.run() == runner.EXIT_HALTED
    assert "pool" in st.halted()["reason"] and len(r.calls) == 1


def test_env_failure_halts_every_later_job(tmp_path):
    st = _store(tmp_path)
    r = FakeRunner(st, lambda c, n: (1, "ok", "Traceback (most recent call last):\nModuleNotFoundError: No module named 'x'"))
    assert r.run() == runner.EXIT_HALTED and len(r.calls) == 1
    assert FakeRunner(st, lambda c, n: pytest.fail("ran after HALT")).run() == runner.EXIT_HALTED


def test_generic_failures_retry_then_mark_failed_then_halt(tmp_path):
    st = _store(tmp_path)
    r = FakeRunner(st, lambda c, n: (139, "ok", "Segmentation fault"))
    assert r.run() == runner.EXIT_HALTED  # 3 consecutive failures
    first = st.cells[0].tag
    assert st.result(first)["status"] == "failed" and st.counted_failures(first) == runner.MAX_ATTEMPTS
    assert len(r.calls) == runner.MAX_CONSECUTIVE_FAILURES


def test_assertion_fails_cell_without_retry(tmp_path):
    st = _store(tmp_path)
    r = FakeRunner(st, lambda c, n: (1, "ok", "AssertionError") if c.tag == "B256_0.20" else (0, "ok", GOOD_LOG))
    assert r.run() == runner.EXIT_OK
    assert st.state("B256_0.20") == "failed" and st.counted_failures("B256_0.20") == 1


def test_node_problem_stops_job_without_counting_against_cell(tmp_path):
    st = _store(tmp_path)
    r = FakeRunner(st, lambda c, n: (1, "ok", "CUDA error: uncorrectable ECC error encountered"))
    assert r.run() == runner.EXIT_NODE
    tag = st.cells[0].tag
    assert st.state(tag) == "pending" and st.counted_failures(tag) == 0 and not st.halted()


def test_interrupt_and_timeout(tmp_path):
    st = _store(tmp_path)
    r = FakeRunner(st, lambda c, n: (None, "interrupted", ""))
    assert r.run() == runner.EXIT_OUT_OF_TIME
    assert st.state(st.cells[0].tag) == "pending" and st.counted_failures(st.cells[0].tag) == 0
    r = FakeRunner(st, lambda c, n: (None, "timeout", "") if n == 1 else (0, "ok", GOOD_LOG))
    assert r.run() == runner.EXIT_OK
    assert st.counted_failures(st.cells[0].tag) == 1 and st.state(st.cells[0].tag) == "done"


def test_out_of_time_before_starting(tmp_path):
    st = _store(tmp_path)
    r = FakeRunner(st, lambda c, n: pytest.fail("started a cell with no time"), time_left=lambda: 100)
    assert r.run() == runner.EXIT_OUT_OF_TIME


# ---- host memory (SparseSpec pins ~76 GiB of host RAM; 96G jobs hung their nodes) ----------
def test_kv_cap_reports_pinned_host_memory():
    import kv_cap

    assert kv_cap.HOST_PIN_FACTOR == 1.5
    pinned = math.ceil(CAP["pool_tokens"] * 1.5) * 114688 / 2**30  # Qwen3-1.7B: 28 layers x 8 kv heads x 128 x K,V x bf16
    assert pinned == pytest.approx(CAP["host_pinned_gib"], abs=0.1)
    assert CAP["host_mem_need_gib"] == math.ceil(pinned + kv_cap.HOST_OVERHEAD_GIB)


def test_too_small_job_memory_halts_before_running(tmp_path):
    st = _store(tmp_path)
    r = FakeRunner(st, lambda c, n: pytest.fail("ran with too little host memory"), mem_limit=lambda: 96 * 2**30)
    assert r.run() == runner.EXIT_HALTED
    assert "--mem" in st.halted()["reason"]
    ok = FakeRunner(_store(tmp_path / "b"), lambda c, n: (0, "ok", GOOD_LOG), mem_limit=lambda: 160 * 2**30)
    assert ok.run() == runner.EXIT_OK


def test_host_oom_kill_halts_the_plan(tmp_path):
    st = _store(tmp_path)
    kills = iter([0, 1])
    r = FakeRunner(st, lambda c, n: (1, "ok", "Traceback (most recent call last):\nRendezvousConnectionError"),
                   oom_kills=lambda: next(kills))
    assert r.run() == runner.EXIT_HALTED and len(r.calls) == 1
    assert "OOM" in st.halted()["reason"]
    assert st.attempts(st.cells[0].tag)[-1]["outcome"] == "env"


@pytest.mark.parametrize("text,gib", [("#SBATCH --mem=160G\n", 160), ("#SBATCH --mem=96000\n", 96000 / 1024),
                                      ("#SBATCH --mem 1T\n", 1024), ("echo hi\n", None)])
def test_sbatch_mem_parsing(text, gib):
    assert runner.sbatch_mem_gib(text) == (pytest.approx(gib) if gib else None)


def test_every_job_script_asks_for_enough_host_memory():
    for script in [*runner.PLAN_SCRIPTS.values(), "debug.sbatch", "../../slurm/job.sbatch"]:
        gib = runner.sbatch_mem_gib((runner.HERE / script).read_text())
        assert gib is not None and gib >= CAP["host_mem_need_gib"], script


def test_preflight_sxm_pattern_rejects_nvl():
    import re

    spec = importlib.util.spec_from_file_location("preflight", ROOT / "scripts" / "preflight.py")
    pf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pf)
    ok = ["NVIDIA H200", "NVIDIA H100 80GB HBM3", "NVIDIA H100 SXM5 80GB"]
    bad = ["NVIDIA H200 NVL", "NVIDIA H100 NVL", "NVIDIA H100 PCIe", "NVIDIA L40S"]
    assert all(re.search(pf.SXM_PATTERN, n) for n in ok)
    assert not any(re.search(pf.SXM_PATTERN, n) for n in bad)


def test_fingerprint_is_the_same_on_login_and_compute_nodes():
    login = ("torch==2.8.0+cu128\n-e git+https://github.com/shadowpa0327/vllm.git@9cdebe5a#egg=vllm&subdirectory=../../../3rdparty/vllm\n"
             "-e git+https://github.com/HMaksumic/sparsespec-rl@de1bd5b#egg=sparsespec_rl\n")
    job = ("-e git+https://github.com/shadowpa0327/vllm.git@9cdebe5a#egg=vllm&subdirectory=../../../../../../../../../home/x/src/"
           "SparseSpec/3rdparty/vllm\n-e git+https://github.com/HMaksumic/sparsespec-rl@9fb52b1#egg=sparsespec_rl\ntorch==2.8.0+cu128\n")
    assert runner.fingerprint_from_freeze(login, "5c9616c") == runner.fingerprint_from_freeze(job, "5c9616c")
    assert runner.fingerprint_from_freeze(login.replace("9cdebe5a", "deadbeef"), "5c9616c") != runner.fingerprint_from_freeze(login, "5c9616c")
    assert runner.fingerprint_from_freeze(login, "5c9616c") != runner.fingerprint_from_freeze(login, "0000000")


# ---- adapter cells (ssrl_run.py) -----------------------------------------------------------
HOOK_LOG = GOOD_LOG + 'SSRL_SUMMARY {"controller": "fixed[s=0.05]", "iterations": 10, "committed_tok_s": 900.0, "decide_s": 0.001, "by_budget": {}}\n'


def test_sweep_cells_are_unchanged_stock_run_py():
    assert all(c.launcher == "run.py" and c.dataset == "aime" and not c.model and not c.policy
               for c in runner.plan_sweep_fixed())


def test_adapter_cells_use_the_launcher_and_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SSRL_SCRATCH", "/scratch/x")
    monkeypatch.setenv("SSRL_POLICY", "stale")  # must not leak into stock cells
    st = _store(tmp_path, cells=runner.plan_adapter_smoke())
    r = FakeRunner(st, lambda c, n: (0, "ok", GOOD_LOG if c.launcher == "run.py" else HOOK_LOG))
    assert r.run() == runner.EXIT_OK
    by_tag = {c.tag: (argv, env) for c, (argv, env) in zip(st.cells, r.envs)}
    argv, env = by_tag["B64_0.05_runpy"]
    assert argv[3] == "run.py" and "SSRL_POLICY" not in env and "SSRL_DATASET" not in env
    argv, env = by_tag["B64_rotate_dapo"]
    assert argv[3].endswith("ssrl_run.py") and json.loads(env["SSRL_POLICY"])["type"] == "rotate"
    assert env["SSRL_DATASET"] == "dapo" and env["SSRL_GROUP"] == "8" and env["SSRL_ITER_LOG"].endswith("iterations.jsonl")
    # run.py runs with cwd=SparseSpec/serve: every output path must be absolute
    assert Path(env["SSRL_ITER_LOG"]).is_absolute() and Path(argv[argv.index("--result_dir") + 1]).is_absolute()
    argv, env = by_tag["B64_0.05_dapo_step1400"]
    assert argv[argv.index("--model_name") + 1] == "/scratch/x/models/dapo-step-1400/Qwen3-1.7B"
    assert st.result("B64_0.05_hook")["hook_summary"]["iterations"] == 10


def test_adapter_cell_without_hook_summary_fails(tmp_path):
    st = _store(tmp_path, cells=[c for c in runner.plan_adapter_smoke() if c.tag == "B64_0.05_hook"])
    r = FakeRunner(st, lambda c, n: (0, "ok", GOOD_LOG))  # run.py finished but the hook never reported
    r.run()
    assert st.state("B64_0.05_hook") == "failed" and "SSRL_SUMMARY" in st.attempts("B64_0.05_hook")[-1]["reason"]
