import pytest

from sparsespec_rl.records import ProfileRecord, read_records, write_records
from sparsespec_rl.types import DENSE, RoundResult, budget_label, parse_budget, validate_budget


def test_budget_validation_and_labels():
    assert validate_budget(DENSE) == DENSE
    assert validate_budget(0.05) == 0.05
    assert budget_label(0.1) == "s=0.1" and budget_label(DENSE) == "dense"
    assert parse_budget("s=0.05") == 0.05 and parse_budget("dense") == DENSE
    for bad in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            validate_budget(bad)
    with pytest.raises(TypeError):
        validate_budget(True)


def test_round_result_accounting():
    r = RoundResult(0, 0.05, 4, 1000, 12, t_draft_s=0.006, t_verify_s=0.002, t_decide_s=1e-4, t_switch_s=1e-3)
    assert r.tokens_per_request == 3.0
    assert r.wall_s == pytest.approx(0.006 + 0.002 + 1e-4 + 1e-3)


def test_csv_roundtrip(tmp_path):
    recs = [
        ProfileRecord("run", "ckpt-early", 7, RoundResult(0, 0.05, 4, 1000, 12, t_draft_s=0.006, t_verify_s=0.002, drafted_tokens=24, accepted_tokens=8)),
        ProfileRecord("run", "ckpt-early", 7, RoundResult(1, DENSE, 4, 1012, 28, t_dense_s=0.01, dense_steps=7)),
    ]
    path = tmp_path / "r.csv"
    assert write_records(path, recs) == 2
    assert read_records(path) == recs
