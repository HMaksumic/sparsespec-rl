import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from tools import release_workflow
from tools.verify_release import ROOT, ZIP, check_paper

ENTRY = ROOT / "tools/release_workflow.py"


def invoke(*args, env=None):
    return subprocess.run([sys.executable, ENTRY, *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, env=env, check=False)


def test_paper_dry_run_does_not_create_output_or_submit(tmp_path):
    # Make sbatch discoverable and fail if the dry-run attempts to invoke it.
    sbatch = tmp_path / ("sbatch.exe" if os.name == "nt" else "sbatch")
    sbatch.write_text("#!/bin/sh\nexit 99\n", encoding="utf-8")
    sbatch.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    env.pop("SLURM_JOB_ID", None)
    out = tmp_path / "paper"
    run = invoke("paper", "--dry-run", "--submit", "--out", out, env=env)
    assert run.returncode == 0, run.stderr
    assert "opt_final: 24 cells" in run.stdout
    assert "opt_8b_confirm" in run.stdout
    assert not out.exists()


def test_unconfirmed_paper_fails_before_writing(tmp_path):
    out = tmp_path / "unconfirmed"
    run = invoke("paper", "--out", out)
    assert run.returncode != 0
    assert "--yes" in run.stderr
    assert not out.exists()


def test_incomplete_paper_status_lists_missing_plans(tmp_path):
    (tmp_path / "ground-truth.json").write_text("[]", encoding="utf-8")
    run = invoke("paper-status", "--out", tmp_path)
    assert run.returncode != 0
    status_path, = tmp_path.glob("analysis-*/plan-status.json")
    status = json.loads(status_path.read_text())
    assert set(status) == set(release_workflow.PAPER_PLANS)
    assert not any(plan["complete"] for plan in status.values())


def test_paper_status_rejects_empty_and_foreign_plan_summaries(tmp_path):
    (tmp_path / "ground-truth.json").write_text("[]", encoding="utf-8")
    from scripts.engaging.runner import PLANS

    for plan, recorded, count in (("opt_final", "opt_final", 0),
                                  ("opt_confirm", "opt_final", len(PLANS["opt_confirm"]())),
                                  ("opt_8b", "opt_8b", len(PLANS["opt_8b"]()))):
        directory = tmp_path / plan
        directory.mkdir()
        (directory / "summary.json").write_text(json.dumps(dict(
            plan=recorded, n_cells=count, done=count, failed=0, pending=0, running=0, halted=None,
        )), encoding="utf-8")
    run = invoke("paper-status", "--out", tmp_path)
    assert run.returncode != 0
    status_path, = tmp_path.glob("analysis-*/plan-status.json")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["opt_final"]["expected_cells"] == 24
    assert not status["opt_final"]["complete"]
    assert not status["opt_confirm"]["complete"]
    assert status["opt_8b"]["complete"]


def test_archived_paper_statistics_match_and_pin_same_node_blocks():
    with ZipFile(ROOT / ZIP) as archive:
        report = check_paper(archive)
    assert not report["discrepancies"]
    confirm = [row for row in report["paired"] if row["plan"] == "opt_confirm"]
    assert all(row["blocks"] == ["rep1", "rep2", "rep3", "rep5"] for row in confirm)
    assert report["table_1"]["base"]["runs"] == 3
    assert report["table_1"]["base"]["accuracy"]["n"] == 2048
    for plan, initial in (("opt_confirm", "opt_final"), ("opt_8b_confirm", "opt_8b")):
        assert report["prompt_overlap"][plan] == dict(initial=initial, new=63, shared=[7264])


def test_paper_submission_preserves_paths_and_dependencies(monkeypatch, tmp_path):
    monkeypatch.setattr(release_workflow, "preparation_env",
                        lambda: {**os.environ, "SSRL_SCRATCH": str(tmp_path)})
    dataset = tmp_path / "data" / "dapo_math17k_unique.jsonl"
    dataset.parent.mkdir()
    dataset.touch()
    monkeypatch.setattr(release_workflow.shutil, "which", lambda *_, **__: sys.executable)
    commands = []

    def command(args, *, env, capture=False):
        if not capture:
            assert env["SSRL_PROMPT_TOKENIZER"] == "Qwen/Qwen3-1.7B"
            return ""
        commands.append(args)
        plan = args[2]
        title = "submitted smoke" if plan == "smoke" else f"submitted {plan} chunk"
        assert env["SSRL_SBATCH_ACCOUNT"] == "test-account"
        return f"{title}: {len(commands)}\n"

    monkeypatch.setattr(release_workflow, "execute", command)
    args = release_workflow.argparse.Namespace(account="test-account", model=None, model_8b=None,
                                               partition="test-partition", submit=True)
    out = tmp_path / "paper run"
    out.mkdir()
    record = {}
    assert release_workflow.run_paper(args, out, "slurm-login", record) == "submitted"
    assert [item[2] for item in commands] == ["smoke", *release_workflow.PAPER_PLANS]
    for command in commands[1:]:
        assert command[command.index("--after") + 1] == "1"
        assert command[command.index("--out") + 1] == out / command[2]
    assert record["jobs"]["exact_b1"] == [str(1 + len(release_workflow.PAPER_PLANS))]
