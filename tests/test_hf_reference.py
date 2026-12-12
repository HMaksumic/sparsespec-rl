import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "engaging"))
import hf_reference as hf  # noqa: E402


def test_claim_lets_one_job_generate(tmp_path, monkeypatch):
    running = {"101"}
    monkeypatch.setattr(hf, "job_running", lambda job: job in running)
    assert hf.claim(tmp_path, "101")                 # first job claims it
    assert hf.claim(tmp_path, "101")                 # a requeue of the same job keeps it
    assert not hf.claim(tmp_path, "202")             # a sibling exits while the owner runs
    running.clear()
    assert hf.claim(tmp_path, "202")                 # owner died: the sibling takes over
    assert (tmp_path / "claim").read_text() == "202"
    (tmp_path / "result.json").write_text("{}")
    assert not hf.claim(tmp_path, "202")             # done: nobody generates again
