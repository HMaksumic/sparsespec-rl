"""scripts/engaging/runner.py: plans, cell claiming, failure handling and the run.py dry run."""

from __future__ import annotations

import dataclasses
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

CAP = {"cap_tokens": 792673, "max_mem_per_rank_gb": 87, "pool_tokens": 784873, "max_batch_size": 256, "s_max": 0.1,
       "host_pinned_gib": 125.8, "host_pinned_alloc_gib": 128, "host_mem_need_gib": 152}

GOOD_LOG = """tokens per rank: 766K
| time (s) | 12.5 |
| Output Throughput (tok/s) | 1000.0 |
| Acceptance Rate | 55.0 |
"""


# ---- plans --------------------------------------------------------------------------------
def test_plans_are_well_formed_and_within_the_kv_cap():
    for name, make in runner.PLANS.items():
        if name in runner.PLAN_NEEDS_FILE and not (runner.ROOT / runner.PLAN_NEEDS_FILE[name]).exists():
            with pytest.raises(FileNotFoundError, match="analyze_overlap"):
                make()
            continue
        cells = make()
        assert len({c.tag for c in cells}) == len(cells), name
        for c in cells:
            assert c.max_batch_size <= runner.PLAN_MAX_BATCH.get(name, CAP["max_batch_size"])
            assert c.budget_ratio <= runner.PLAN_S_MAX.get(name, CAP["s_max"]), (name, c.tag)
            assert c.min_budget == runner.PLAN_MIN_BUDGET.get(name, c.min_budget), (name, c.tag)
            assert c.est_s < c.timeout_s
    sweep = runner.plan_sweep_fixed()
    assert len(sweep) == 2 * 3 * len(runner.CONFIGS) and "0.20" not in runner.CONFIGS
    blocks: dict[str, list] = {}
    for c in sweep:
        blocks.setdefault(c.block, []).append(c.config)
    for i, cfgs in enumerate(blocks.values()):
        assert sorted(cfgs) == sorted(runner.CONFIGS)
        assert cfgs[0] == runner.CONFIGS[i % len(runner.CONFIGS)]  # order rotates per block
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


def test_keep_blocks_never_takes_a_cell_of_a_block_another_job_is_running(tmp_path):
    cells = runner.plan_opt_confirm()
    st = _store(tmp_path, cells=cells, alive=lambda owner: True)
    for c in cells:  # every block started: rep1 is running elsewhere, all other blocks are finished
        if c.block != "rep1":
            st.finish(c.tag, {"status": "ok", "duration_s": 1.0})
    running = next(c for c in cells if c.block == "rep1")
    assert st.try_claim(running.tag)
    assert st.next_cell("rep2", math.inf).block == "rep1"  # default: steals the half-run block
    st.keep_blocks = True
    assert st.next_cell("rep2", math.inf) is None          # keep_blocks: leaves it to its job
    assert st.next_cell("rep1", math.inf).block == "rep1"  # ... which continues it
    assert "opt_overlap2" in runner.PLAN_KEEP_BLOCKS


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
    assert rows[0]["output_tok_s"] == 1000.0 and rows[0]["pool_tokens_k"] == 766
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
    r = FakeRunner(st, lambda c, n: (0, "ok", GOOD_LOG.replace("766K", "999K")))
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
    r = FakeRunner(st, lambda c, n: (1, "ok", "AssertionError") if c.tag == "B256_0.10" else (0, "ok", GOOD_LOG))
    assert r.run() == runner.EXIT_OK
    assert st.state("B256_0.10") == "failed" and st.counted_failures("B256_0.10") == 1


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
    # PyTorch rounds pinned allocations up to a power of two: 125.8 GiB takes 128 GiB (154 GiB took 256: job 30703499)
    assert kv_cap.pow2_ceil(int(pinned * 2**30)) == CAP["host_pinned_alloc_gib"] * 2**30
    assert CAP["host_mem_need_gib"] == CAP["host_pinned_alloc_gib"] + kv_cap.HOST_OVERHEAD_GIB
    assert kv_cap.pow2_ceil(1) == 1 and kv_cap.pow2_ceil(2**30) == 2**30 and kv_cap.pow2_ceil(2**30 + 1) == 2**31
    pin_cap = kv_cap.host_pin_cap_tokens(114688)
    assert kv_cap.pow2_ceil(math.ceil(pin_cap * 1.5) * 114688) <= kv_cap.HOST_PINNED_MAX_GIB * 2**30


def test_every_plan_has_a_job_script_and_submit_entry():
    submit = (ROOT / "scripts" / "engaging" / "submit.sh").read_text()
    for name in runner.PLANS:
        assert (ROOT / "scripts" / "engaging" / runner.PLAN_SCRIPTS[name]).exists(), name
        assert name in submit, name


def test_paper_settings_reach_run_py_and_keep_the_pool():
    from sparsespec_rl.controller.budget import kv_pool_cap_tokens

    cells = runner.plan_paper_rollout()
    assert sorted(c.config for c in cells) == ["0.05", "0.05", "0.05", "dense", "dense"] and all(c.model == "" for c in cells)
    assert sum(1 for c in cells if c.policy) == 1 and all(c.dataset == "dapo" and c.group == 8 for c in cells)
    argv = runner.run_py_args(cells[0], "Qwen/Qwen3-1.7B", 87, "/r")
    # argparse keeps the last occurrence: the paper's values must come after COMMON_FLAGS' defaults
    assert argv[len(argv) - 1 - argv[::-1].index("--num_min_budget") + 1] == "192"
    assert argv[len(argv) - 1 - argv[::-1].index("--temperature") + 1] == "1"
    stock = runner.run_py_args(runner.plan_smoke()[0], "Qwen/Qwen3-1.7B", 87, "/r")
    assert stock.count("--num_min_budget") == 1 and stock.count("--temperature") == 1
    # m = 192 lowers the draft-KV cap, but it stays above the host-pinned cap, so the pool is unchanged
    assert kv_pool_cap_tokens(0.10, 256, 6, 192) > CAP["pool_tokens"]


def test_budget_sweep_draft_kv_buffer_covers_its_worst_case():
    import kv_cap

    cells = runner.plan_budget_sweep()
    assert {c.config for c in cells} == set(runner.SWEEP_CONFIGS) and len(cells) == 3 * len(runner.SWEEP_CONFIGS)
    assert all(c.ignore_eos and c.prompt_file and c.num_requests == c.max_batch_size == 64 for c in cells)
    # run.py's clip_length bounds prompt + output: it must exceed the ~8K bundle context by the tokens to generate
    assert all(c.clip_length == runner.BUNDLE_LEN + 2048 for c in cells)
    s_max, limit = runner.PLAN_S_MAX["budget_sweep"], runner.PLAN_DRAFT_KV["budget_sweep"]
    # every request drafting at once, on the whole pool: s*M + B*(m + k - 1) must fit the raised buffer
    worst = s_max * CAP["pool_tokens"] + 64 * (runner.PAPER_MIN_BUDGET + kv_cap.K - 1)
    assert worst < limit
    # ... and the largest budget would not fit SparseSpec's stock buffer at the sweep's S ~ 10K
    assert s_max * 64 * (runner.BUNDLE_LEN + 2048) > kv_cap.MAX_TOTAL_DRAFT_KV_LEN


def test_paper_cells_get_their_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SSRL_SCRATCH", "/scratch/x")
    cells = [c for c in runner.plan_budget_sweep() if c.tag in ("base_b1_0.50", "base_b1_dense")]
    st = _store(tmp_path, cells=cells)
    r = FakeRunner(st, lambda c, n: (0, "ok", HOOK_LOG))
    r.cap = {**r.cap, "max_draft_kv": runner.SWEEP_DRAFT_KV}
    r.run()
    for c, (argv, env) in zip(st.cells, r.envs):
        assert env["SSRL_PROMPT_FILE"] == "/scratch/x/data/bundles/base_b1.jsonl" and env["SSRL_IGNORE_EOS"] == "1"
        assert env["SSRL_MAX_DRAFT_KV"] == str(runner.SWEEP_DRAFT_KV) and "SSRL_DATASET" not in env
    # a stock-cap plan never raises the buffer
    st2 = _store(tmp_path / "b", cells=runner.plan_paper_rollout()[:1])
    r2 = FakeRunner(st2, lambda c, n: (0, "ok", HOOK_LOG))
    r2.run()
    assert "SSRL_MAX_DRAFT_KV" not in r2.envs[0][1] and "SSRL_IGNORE_EOS" not in r2.envs[0][1]


def test_too_small_job_memory_halts_before_running(tmp_path):
    st = _store(tmp_path)
    r = FakeRunner(st, lambda c, n: pytest.fail("ran with too little host memory"), mem_limit=lambda: 96 * 2**30)
    assert r.run() == runner.EXIT_HALTED
    assert "--mem" in st.halted()["reason"]
    ok = FakeRunner(_store(tmp_path / "b"), lambda c, n: (0, "ok", GOOD_LOG), mem_limit=lambda: 200 * 2**30)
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


# ---- exactness plan + comparison ----------------------------------------------------------
def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_exactness_cells_are_greedy_and_others_keep_temperature():
    for c in runner.plan_exactness():
        argv = runner.run_py_args(c, "m", 54, "/x")
        assert argv[len(argv) - 1 - argv[::-1].index("--temperature") + 1] == "0"  # last --temperature wins
    argv = runner.run_py_args(runner.plan_sweep_fixed()[0], "m", 54, "/x")
    assert argv.count("--temperature") == 1  # sweep argv unchanged


def test_exactness_comparison(tmp_path):
    ex = _load_script("exactness")
    assert ex.first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert ex.first_divergence([1, 2, 3], [1, 9, 3]) == 1
    assert ex.first_divergence([1, 2], [1, 2, 3]) == 2
    same = {"0": [1] * 600, "1": [2] * 300}
    late = {"0": [1] * 500 + [7] * 100, "1": [2] * 300}
    early = {"0": [1] * 10 + [7] * 590, "1": [2] * 300}
    assert ex.compare(same, same, 256)["pass"]
    assert ex.compare(same, late, 256)["pass"] and ex.compare(same, late, 256)["identical"] == 1
    assert not ex.compare(same, early, 256)["pass"]
    # end to end over the runner's result layout
    out = tmp_path / "exact"
    for tag, toks in [("greedy_dense", same), ("greedy_dense_B1", early), ("greedy_0.05", same), ("greedy_0.10", late),
                      ("greedy_rotate", same)]:
        rd = tmp_path / "rd" / tag
        rd.mkdir(parents=True)
        (rd / "requests.json").write_text(json.dumps([{"id": k, "output_token_ids": json.dumps(v)} for k, v in toks.items()]))
        (out / "cells" / tag).mkdir(parents=True)
        (out / "cells" / tag / "result.json").write_text(json.dumps({"status": "ok", "result_dir": str(rd)}))
    import sys as _sys
    _sys.argv = ["exactness.py", str(out)]
    assert ex.main() == 0  # an early-diverging control does not fail the verdict
    report = json.loads((out / "exactness.json").read_text())
    assert report["pass"]
    assert report["pairs"]["greedy_dense_B1 vs greedy_dense"]["control"]


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_memory_limit_and_oom_kills_are_read_from_either_cgroup_version(tmp_path, version):
    root = tmp_path / "cg"
    if version == "v1":  # Engaging compute nodes (RHEL 8)
        proc = "11:memory:/slurm/uid_1/job_7/step_batch/task_0\n3:cpu,cpuacct:/slurm/uid_1/job_7\n"
        job, task = root / "memory/slurm/uid_1/job_7", root / "memory/slurm/uid_1/job_7/step_batch/task_0"
        task.mkdir(parents=True)
        (job / "memory.limit_in_bytes").write_text(str(200 * 2**30))
        (task / "memory.limit_in_bytes").write_text("9223372036854771712")  # v1 "unlimited"
        (job / "memory.oom_control").write_text("oom_kill_disable 0\nunder_oom 0\noom_kill 3\n")
    else:
        proc = "0::/system.slice/slurmstepd.scope/job_7/step_batch/user/task_0\n"
        job = root / "system.slice/slurmstepd.scope/job_7"
        task = job / "step_batch/user/task_0"
        task.mkdir(parents=True)
        (job / "memory.max").write_text(str(200 * 2**30))
        (task / "memory.max").write_text("max")
        (job / "memory.events").write_text("low 0\nhigh 0\nmax 5\noom 3\noom_kill 3\n")
    assert runner.job_mem_limit_bytes(proc, root) == 200 * 2**30
    assert runner.oom_kill_count(proc, root) == 3
    assert runner.oom_kill_count("garbage", root) is None


# ---- ssrl_run.py helpers (no GPU) ----------------------------------------------------------
def _ssrl_run():
    sp = importlib.util.spec_from_file_location("ssrl_run", ROOT / "scripts" / "engaging" / "ssrl_run.py")
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def test_prompt_file_is_read_verbatim_in_order(tmp_path):
    ssrl = _ssrl_run()
    f = tmp_path / "b.jsonl"
    f.write_text("".join(json.dumps({"text": f"<|im_start|>user\nq{i}<|im_end|>\n... {i}"}) + "\n" for i in range(5)))
    assert ssrl.read_prompt_file(str(f), 3) == [f"<|im_start|>user\nq{i}<|im_end|>\n... {i}" for i in range(3)]
    with pytest.raises(ValueError):
        ssrl.read_prompt_file(str(f), 6)


def test_ignore_eos_clears_the_stop_tokens_after_init():
    ssrl = _ssrl_run()

    class Base:
        def __init__(self, **kw):
            self.eos_token_id = kw["eos_token_id"]

    class Spec(Base):
        def __init__(self, **kw):
            super().__init__(**kw)

    ssrl.patch_ignore_eos(Base)
    assert Base(eos_token_id=[151645]).eos_token_id == [] and Spec(eos_token_id=[151645]).eos_token_id == []


# ---- draft-length sweep ----------------------------------------------------------------------
def test_k_sweep_cells_pass_k_after_common_flags_and_keep_the_pool():
    import kv_cap
    from sparsespec_rl.controller.budget import kv_pool_cap_tokens

    cells = runner.plan_k_sweep()
    assert sorted({c.k for c in cells}) == list(runner.K_SWEEP) and len(cells) == 2 * len(runner.K_SWEEP)
    assert all(c.config == "0.05" and c.min_budget == 192 and c.temperature == 1.0 and c.k_policy for c in cells)
    assert [c.k for c in cells[:5]] != [c.k for c in cells[5:]]  # order rotates per repetition
    for c in cells:
        argv = runner.run_py_args(c, "Qwen/Qwen3-1.7B", 87, "/r")
        last = argv[len(argv) - 1 - argv[::-1].index("--spec_stride") + 1]
        assert last == str(c.k) and argv.count("--spec_stride") == (1 if c.k == kv_cap.K else 2)
        assert c.window == c.k + 2
    # the largest k still leaves the draft-KV cap above the pool every other paper plan uses
    assert runner.PLAN_K_MAX["k_sweep"] == max(runner.K_SWEEP)
    assert kv_pool_cap_tokens(0.10, 256, max(runner.K_SWEEP), 192) > CAP["pool_tokens"]


def test_k_sweep_cells_get_window_and_k_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("SSRL_SCRATCH", "/scratch/x")
    monkeypatch.setenv("SSRL_WINDOW", "99")  # must not leak into k = 6 cells
    cells = [c for c in runner.plan_k_sweep() if c.rep == 1 and c.k in (6, 12)]
    st = _store(tmp_path, cells=cells)
    r = FakeRunner(st, lambda c, n: (0, "ok", HOOK_LOG))
    r.run()
    by_k = {c.k: env for c, (argv, env) in zip(st.cells, r.envs)}
    assert by_k[12]["SSRL_WINDOW"] == "14" and "SSRL_WINDOW" not in by_k[6]
    assert json.loads(by_k[12]["SSRL_K_POLICY"])["type"] == "shadow"


def test_k_policy_factory_and_stride_bound():
    ssrl = _ssrl_run()
    argv = ["--spec_stride", "6", "--spec_stride", "12", "--num_min_budget", "192"]
    make = ssrl.make_k_controller_factory({"type": "shadow", "candidates": [4, 6, 8, 10, 12], "default": 6}, argv)
    c = make()
    assert c.k_engine == 12 and c.num_min_budget == 192 and c.config.candidates == (4, 6, 8, 10, 12)
    assert ssrl.make_k_controller_factory(None, argv) is None
    with pytest.raises(NotImplementedError, match="per-request spec_stride"):
        ssrl.make_k_controller_factory({"type": "actuate"}, argv)
    assert ssrl.check_spec_stride(12, 16) == 12
    with pytest.raises(ValueError):
        ssrl.check_spec_stride(15, 15)

    # checked when the scheduler is built, i.e. after run.py resized MAX_SPEC_LEN for the stride
    class Sampler:
        MAX_SPEC_LEN = 10

    class Sched:
        def __init__(self, spec_stride):
            self.spec_stride = spec_stride

    meta = {}
    ssrl.guard_spec_stride(Sched, Sampler, meta)
    Sampler.MAX_SPEC_LEN = 16  # run.py: ceil((12 + 1) / 4) * 4
    Sched(12)
    assert meta == {"spec_stride": 12, "max_spec_len": 16}
    with pytest.raises(ValueError):
        Sched(16)


# ---- throughput optimization plans ------------------------------------------------------------
def _opt_cap(monkeypatch, plan):
    import kv_cap

    cfg = {"head_dim": 128, "num_key_value_heads": 8, "num_hidden_layers": 28, "hidden_size": 2048,
           "num_attention_heads": 16}
    monkeypatch.setattr(kv_cap, "model_config", lambda m: cfg)
    return runner.plan_cap(plan, "Qwen/Qwen3-1.7B")


def test_opt_plans_compare_every_arm_within_one_block(monkeypatch):
    for make, arms, reps in ((runner.plan_opt_ablation, runner.ABLATION_ARMS, 2),
                             (runner.plan_opt_system, runner.SYSTEM_ARMS, 3)):
        cells = make()
        assert len(cells) == reps * len(arms)
        blocks: dict[str, list] = {}
        for c in cells:
            blocks.setdefault(c.block, []).append(c.tag.split("_", 1)[1])
            assert c.config == "0.05" and c.k == 6 and c.min_budget == 192 and not c.asserts and not c.smoke_checks
            assert c.max_batch_size <= 256 or json.loads(c.opts)["large_graphs"]
        assert all(sorted(v) == sorted(arms) for v in blocks.values())
        assert len({tuple(v) for v in blocks.values()}) == reps  # order rotates
    smoke = runner.plan_opt_smoke()
    assert all(not c.asserts and c.smoke_checks and c.opts for c in smoke)  # asserts on: 12 s per restore
    used = {k for c in smoke for k, v in c.opt_dict.items() if v}
    assert used >= {"graph_buckets", "mirror_gib", "verify_kv", "score_share", "large_graphs"}


def test_big_pool_cells_get_their_own_cap(monkeypatch):
    cap = _opt_cap(monkeypatch, "opt_system")
    big = cap["big_pool"]
    assert cap["pool_tokens"] == CAP["pool_tokens"] and cap["max_mem_per_rank_gb"] == 87
    assert big["mirror_gib"] == 127 and big["binding"] == "gpu" and big["pool_tokens"] > 1.2 * cap["pool_tokens"]
    # the capped mirror is still one 128 GiB pinned block: host memory as in stock runs
    assert big["host_pinned_alloc_gib"] == 128 and big["host_mem_need_gib"] == cap["host_mem_need_gib"] == 152
    # ...and holds > 6x the most any stock run offloaded (10% of 1.5x a 785K pool)
    assert big["mirror_tokens"] > 6 * 0.10 * 1.5 * CAP["pool_tokens"]
    # every iteration's draft KV fits the stock buffer at s = 0.05 even at B = 384 on the big pool
    assert 0.05 * big["pool_tokens"] + 384 * (192 + 6 - 1) < big["max_draft_kv"]
    cells = runner.plan_opt_system()
    full = next(c for c in cells if c.big_pool)
    base = next(c for c in cells if not c.opts)
    assert runner.cell_cap(cap, full) is big and runner.cell_cap(cap, base) is cap
    assert "big_pool" not in _opt_cap(monkeypatch, "k_sweep")


def test_opt_cells_get_opts_env_and_big_pool_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("SSRL_SCRATCH", "/scratch/x")
    monkeypatch.setenv("SSRL_OPTS", "stale")
    cap = _opt_cap(monkeypatch, "opt_system")
    cells = [c for c in runner.plan_opt_system() if c.rep == 1]
    st = _store(tmp_path, cells=cells)
    r = FakeRunner(st, lambda c, n: (0, "ok", HOOK_LOG))
    r.cap = cap
    assert r.run() == runner.EXIT_OK
    for c, (argv, env) in zip(st.cells, r.envs):
        mem = argv[argv.index("--max_mem_per_rank") + 1]
        if c.big_pool:
            assert mem == str(cap["big_pool"]["max_mem_per_rank_gb"]) and json.loads(env["SSRL_OPTS"])["mirror_gib"]
        else:
            assert mem == "87"
        if not c.opts:
            assert "SSRL_OPTS" not in env
        assert argv[argv.index("--max_batch_size") + 1] == str(c.max_batch_size)


def test_smoke_plan_halts_on_any_failure(tmp_path, monkeypatch):
    cap = _opt_cap(monkeypatch, "opt_smoke")
    st = _store(tmp_path, cells=runner.plan_opt_smoke())
    r = FakeRunner(st, lambda c, n: (3, "ok", "SSRL_SMOKE_CHECK FAILED: acceptance 0.1\n"))
    r.cap, r.halt_on_failure = cap, True
    assert r.run() == runner.EXIT_HALTED and len(r.calls) == 1
    assert runner.classify_failure("SSRL_SMOKE_CHECK FAILED: x")[0] == "cell_fatal"
    assert runner.classify_failure("sparsespec_rl.optim.BufferOverflow: verify KV")[0] == "cell_fatal"
    assert "SSRL_SMOKE_CHECKS" in r.envs[0][1] and runner.PLAN_HALT_ON_FAILURE == {"opt_smoke", "opt_8b_smoke", "probe_smoke"}


def test_smoke_problems():
    ssrl = _ssrl_run()
    ok_mem = {"total_gib": 140.4, "max_reserved_gib": 120, "free_end_gib": 18, "headroom_gib": 20.4}
    good = {"iterations": 5000, "by_budget": {"s=0.05": {"drafted": 1000, "accepted": 850}}}
    assert ssrl.smoke_problems(good, ok_mem) == []
    bad = {"iterations": 50, "by_budget": {"s=0.05": {"drafted": 1000, "accepted": 300}}}
    probs = ssrl.smoke_problems(bad, {**ok_mem, "headroom_gib": 1.0})
    assert len(probs) == 3
    assert ssrl.smoke_problems(good, {"error": "x"})


def test_mechanism_plans(monkeypatch):
    mech = runner.plan_mech_probe()
    assert all(c.probe and json.loads(c.probe) for c in mech)
    assert {json.loads(c.opts or "{}").get("score_share", 1) for c in mech if c.tag.startswith("kern_")} == {1, 2, 4, 7}
    assert {c.prompt_seed for c in mech if c.tag.startswith("overlap")} == {0, 1}
    assert all(c.cuda_graph for c in mech + runner.plan_probe_smoke())  # eager speculative decoding crashes
    assert all("--cuda_graph" in runner.run_py_args(c, "m", 50, "/x") for c in mech)
    exact = runner.plan_exact_b1()
    assert all(c.temperature == 0.0 for c in exact)
    assert {c.max_batch_size for c in exact if c.tag.startswith("b1_")} == {1}
    assert runner.plan_model("opt_8b") == runner.MODEL_8B == runner.plan_model("opt_8b_smoke")
    monkeypatch.setenv("SSRL_MODEL", "Qwen/Qwen3-1.7B")
    assert runner.plan_model("mech_probe") == "Qwen/Qwen3-1.7B"
    b8 = runner.plan_opt_8b()
    assert len([c for c in b8 if c.block.startswith("rep")]) == 3 * len(runner.OPT_8B_ARMS)
    assert all(not c.model for c in b8)  # the plan's model, not a per-cell checkpoint


def test_probe_env_reaches_the_cell(tmp_path, monkeypatch):
    cells = [c for c in runner.plan_mech_probe() if c.tag == "kern_s4"]
    cap = _opt_cap(monkeypatch, "mech_probe")
    st = _store(tmp_path, cells=cells)
    r = FakeRunner(st, lambda c, n: (0, "ok", ""))
    r.cap = cap
    r.run()
    env = r.envs[0][1]
    assert json.loads(env["SSRL_PROBE"])["kernel_windows"] == 4 and json.loads(env["SSRL_OPTS"]) == {"score_share": 4}


def test_overlap_plan_reads_the_share_plan(tmp_path, monkeypatch):
    src9 = [0, 1, *[2 + 4 * (i // 4) + 1 for i in range(26)]]
    src9 = [min(s, 27) for s in src9]
    src9 = [s if src9[s] == s else l for l, s in enumerate(src9)]  # any valid plan will do here
    plan = {"L9": {"src": src9}, "L15": {"src": list(range(28))}}
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    (tmp_path / "results/calibration").mkdir(parents=True)
    (tmp_path / runner.SHARE_PLAN).write_text(json.dumps(plan))
    cells = runner.plan_opt_overlap()
    ovl = [c for c in cells if c.tag.endswith("_gp_ovl9")]
    assert len(ovl) == 3 and json.loads(ovl[0].opts)["share_src"] == src9
    # opt_overlap2: the same gp_s4 / gp_ovl9 cells on new problems, both arms in every block, one job per block
    first = {c.tag.split("_", 1)[1]: c for c in cells if c.rep == 1}
    again = runner.PLANS["opt_overlap2"]()
    assert len(again) == 8 and {c.tag.split("_", 1)[1] for c in again} == {"gp_s4", "gp_ovl9"}
    for c in again:
        f = first[c.tag.split("_", 1)[1]]
        assert dataclasses.replace(c, prompt_seed=0, est_s=f.est_s, rep=1, block="rep1", tag=f.tag) == f
        assert c.prompt_seed == 1
    blocks = {}
    for c in again:
        blocks.setdefault(c.block, []).append(c.tag.split("_", 1)[1])
    assert all(sorted(b) == ["gp_ovl9", "gp_s4"] for b in blocks.values()) and len(blocks) == 4


def test_dense_check_isolates_offloading_and_graphs():
    cells = {c.tag: c for c in runner.PLANS["dense_check"]()}
    final_dense = next(c for c in runner.PLANS["opt_final"]() if c.tag == "rep1_dense")
    b16 = cells["dense_b16"]
    # dense and speculative at batch 16 differ only in the KV cache; no offloading at 16 x 16K
    assert dataclasses.replace(cells["base_b16"], tag=b16.tag, config="dense", est_s=b16.est_s) == b16
    assert b16.max_batch_size * b16.clip_length < 766_000
    # dense_eager is opt_final's dense cell with CUDA graphs off
    e = cells["dense_eager"]
    assert not e.cuda_graph and final_dense.cuda_graph
    for f in ("config", "max_batch_size", "num_requests", "group", "clip_length", "temperature", "min_budget",
              "prompt_seed", "dataset", "launcher", "opts"):
        assert getattr(e, f) == getattr(final_dense, f), f
    assert "--cuda_graph" not in runner.run_py_args(e, "m", 87, "/r")
    # same 64 problems as opt_final
    assert {c.num_requests // c.group for c in cells.values()} == {final_dense.num_requests // final_dense.group}


def test_opt_confirm_replicates_opt_final_on_new_problems():
    final = {c.tag: c for c in runner.PLANS["opt_final"]()}
    cells = runner.PLANS["opt_confirm"]()
    assert len(cells) == 15 and {c.tag.split("_", 1)[1] for c in cells} == {"base", "gp_s4", "gp_s7"}
    for c in cells:
        f = final[f"rep1_{c.tag.split('_', 1)[1]}"]
        same = ("config", "max_batch_size", "num_requests", "group", "clip_length", "temperature", "min_budget",
                "dataset", "launcher", "opts", "cuda_graph")
        assert {k: getattr(c, k) for k in same} == {k: getattr(f, k) for k in same}
        assert c.prompt_seed == 1 and f.prompt_seed == 0       # problems opt_final never saw
    blocks = {}
    for c in cells:
        blocks.setdefault(c.block, []).append(c)
    assert all(len(b) == 3 and sum(c.est_s for c in b) <= 3600 for b in blocks.values())  # one 90-min job per block


def test_opt_8b_confirm_pairs_base_and_s4_on_new_problems():
    final = {c.tag: c for c in runner.PLANS["opt_8b"]()}
    cells = runner.PLANS["opt_8b_confirm"]()
    assert runner.plan_model("opt_8b_confirm") == runner.MODEL_8B
    assert {c.tag.split("_", 1)[1] for c in cells} == {"base", "s4"} and len(cells) == 8
    same = ("config", "max_batch_size", "num_requests", "group", "clip_length", "temperature", "min_budget", "opts")
    for c in cells:
        f = final[f"rep1_{c.tag.split('_', 1)[1]}"]
        assert {k: getattr(c, k) for k in same} == {k: getattr(f, k) for k in same} and c.prompt_seed == 1
    blocks = {}
    for c in cells:
        blocks.setdefault(c.block, []).append(c)
    assert all(sum(c.est_s for c in b) <= 3600 for b in blocks.values())
