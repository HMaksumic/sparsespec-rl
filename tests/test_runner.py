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
        cells = make()
        assert len({c.tag for c in cells}) == len(cells), name
        for c in cells:
            assert c.max_batch_size <= CAP["max_batch_size"]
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


@pytest.mark.parametrize("make, arms, reps", [(runner.plan_controller_v2, 5, 3), (runner.plan_overhead_ladder, 6, 2)])
def test_round_plans_run_every_arm_once_per_round_in_a_shuffled_order(make, arms, reps):
    cells = make()
    rounds = [[c.tag.split("_", 1)[1] for c in cells if c.rep == r] for r in range(1, reps + 1)]
    assert all(len(set(r)) == arms and sorted(r) == sorted(rounds[0]) for r in rounds)
    assert len({tuple(r) for r in rounds}) > 1
    assert all(c.launcher == "ssrl" and c.min_budget == 192 and c.temperature == 1.0 and c.prompt_seed == 1
               for c in cells)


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
    for tag, toks in [("greedy_dense", same), ("greedy_0.05", same), ("greedy_0.10", late), ("greedy_rotate", same)]:
        rd = tmp_path / "rd" / tag
        rd.mkdir(parents=True)
        (rd / "requests.json").write_text(json.dumps([{"id": k, "output_token_ids": json.dumps(v)} for k, v in toks.items()]))
        (out / "cells" / tag).mkdir(parents=True)
        (out / "cells" / tag / "result.json").write_text(json.dumps({"status": "ok", "result_dir": str(rd)}))
    import sys as _sys
    _sys.argv = ["exactness.py", str(out)]
    assert ex.main() == 0 and json.loads((out / "exactness.json").read_text())["pass"]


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


@pytest.mark.parametrize("spec, impl", [(None, "fast"), ("fast", "fast"), ("legacy", "legacy"), ("none", "none")])
def test_hook_impl(spec, impl):
    assert _ssrl_run().hook_impl(spec) == impl


def test_hook_impl_rejects_unknown_values():
    with pytest.raises(ValueError):
        _ssrl_run().hook_impl("fast:window")


def test_arg_returns_the_last_occurrence_like_argparse():
    ssrl = _ssrl_run()
    argv = ["--num_min_budget", "128", "--spec_stride", "6", "--num_min_budget", "192"]
    assert ssrl._arg(argv, "--num_min_budget") == "192" and ssrl._arg(argv, "--missing", "x") == "x"


def test_v2_policies_take_k_and_the_floor_from_the_runs_args(tmp_path):
    from sparsespec_rl.controller.anchored import AnchoredWindowController
    from sparsespec_rl.controller.base import ShadowController
    from sparsespec_rl.controller.window import WindowModel

    model = WindowModel(coef=[2.7e-3, 1.2e-5, 4.3e-8, 6.3e-9], alpha={"s=0.03": 0.755, "s=0.05": 0.78})
    model.save(tmp_path / "m.json")
    cell = next(c for c in runner.plan_controller_v2(reps=1) if c.tag.endswith("fast_v2"))
    argv = runner.run_py_args(cell, "Qwen/Qwen3-1.7B", 87, "/r")
    assert argv.count("--num_min_budget") == 2  # COMMON_FLAGS' 128, then the paper's 192
    anchored = {**runner.ANCHORED_V2, "model": str(tmp_path / "m.json"), "margin": 0.03}
    ssrl = _ssrl_run()

    ctl = ssrl.make_controller_factory(anchored, argv)()
    assert isinstance(ctl, AnchoredWindowController)
    assert (ctl.k, ctl.num_min_budget, ctl.config.margin) == (6, 192, 0.03)

    shadow = ssrl.make_controller_factory({**runner.SHADOW_V2, "inner": anchored}, argv)()
    assert isinstance(shadow, ShadowController)
    assert shadow.budget == 0.05 and shadow.inner.num_min_budget == 192
