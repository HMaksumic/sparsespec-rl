import subprocess
import sys
from pathlib import Path

import pytest

from sparsespec_rl.analysis import headroom, oracle_table
from sparsespec_rl.binning import LogBins, StateBins
from sparsespec_rl.controller import FixedController, OracleController
from sparsespec_rl.driver import run_rollout
from sparsespec_rl.sim import SimulatedEngine, sample_requests
from sparsespec_rl.types import DENSE, RoundResult, WorkloadState

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("budget", [0.05, DENSE])
def test_simulator_conserves_tokens_and_is_deterministic(model, budget):
    reqs = sample_requests(6, 4, seed=0, max_output=1000)
    runs = [run_rollout(SimulatedEngine(reqs, model, max_concurrency=8, seed=5, timing_noise=0.05), FixedController(budget)) for _ in range(2)]
    assert runs[0].committed_tokens == sum(q.output_tokens for q in reqs)
    assert [r.committed_tokens for r in runs[0].rounds] == [r.committed_tokens for r in runs[1].rounds]
    assert max(r.batch_size for r in runs[0].rounds) == 8  # concurrency cap respected


def test_dense_round_commits_one_token_per_request_per_step(model):
    reqs = sample_requests(2, 2, seed=0, min_output=100, max_output=100)
    eng = SimulatedEngine(reqs, model, max_concurrency=4, seed=0)
    eng.set_budget(DENSE)
    r = eng.run_round(0)
    assert r.committed_tokens == 4 * 7 and r.dense_steps == 7


def _synthetic_rounds(lat):
    """Rounds in two cells with given latency (s per token per request) per budget."""
    rows = []
    for (b, m), per in lat.items():
        for budget, l in per.items():
            for i in range(5):
                rows.append(RoundResult(i, budget, b, m, 2 * b, t_dense_s=2 * l, dense_steps=1) if budget == DENSE
                            else RoundResult(i, budget, b, m, 2 * b, t_draft_s=l, t_verify_s=l))
    return rows


def test_headroom_zero_when_one_budget_dominates():
    rounds = _synthetic_rounds({(8, 4096): {0.05: 1.0, 0.2: 2.0}, (128, 2 ** 20): {0.05: 1.0, 0.2: 3.0}})
    hr = headroom(rounds)
    assert hr["best_fixed_sparse"] == "s=0.05"
    assert hr["oracle_gain_vs_best_fixed_sparse"] == pytest.approx(0.0)


def test_headroom_positive_on_crossover_and_oracle_table():
    lat = {(8, 4096): {0.05: 1.0, 0.2: 2.0}, (128, 2 ** 20): {0.05: 3.0, 0.2: 1.0}}
    rounds = _synthetic_rounds(lat)
    hr = headroom(rounds)
    # fixed totals: s=0.05 -> 1+3 = 4, s=0.2 -> 2+1 = 3; oracle -> 1+1 = 2
    assert hr["best_fixed_sparse"] == "s=0.2"
    assert hr["oracle_gain_vs_best_fixed_sparse"] == pytest.approx(1 - 2 / 3)
    bins = StateBins()
    table = oracle_table(rounds, bins)
    oc = OracleController(table, bins)
    assert oc.decide(WorkloadState(0, 8, 4096)).budget == 0.05
    assert oc.decide(WorkloadState(0, 128, 2 ** 20)).budget == 0.2
    assert oc.decide(WorkloadState(0, 100, 2 ** 20 + 5)).reason in ("oracle", "oracle-nearest")


def test_simulate_script_smoke(tmp_path):
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "simulate.py"), "--quick", "--out", str(tmp_path)],
        capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stderr
    for f in ("summary.json", "headroom.json", "profile_rounds.csv", "traces/D_adaptive.csv"):
        assert (tmp_path / f).exists(), f
