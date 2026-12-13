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


def test_resume_on_another_batch_size_generates_only_missing_requests(tmp_path):
    import json
    first = hf.plan_batches(10, set(), 4)            # a 160 GB GPU at batch 4: [0-3], [4-7], [8, 9]
    assert first == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    for chunk in first[:1]:                          # preempted after one batch
        (tmp_path / f"batch_{chunk[0]:03d}_{len(chunk):02d}.json").write_text(
            json.dumps([{"id": i} for i in chunk]))
    assert hf.assemble(tmp_path, 10) is None
    second = hf.plan_batches(10, hf.saved_ids(tmp_path), 3)  # resumes on a smaller GPU at batch 3
    assert second == [[4, 5, 6], [7, 8, 9]]
    for chunk in second:
        (tmp_path / f"batch_{chunk[0]:03d}_{len(chunk):02d}.json").write_text(
            json.dumps([{"id": i} for i in chunk]))
    assert [r["id"] for r in hf.assemble(tmp_path, 10)] == list(range(10))
    assert hf.plan_batches(10, hf.saved_ids(tmp_path), 3) == []
