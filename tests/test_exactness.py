"""scripts/exactness.py on fake cell directories."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("exactness", ROOT / "scripts" / "exactness.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _cell(out: Path, tag: str, outputs: dict[str, list[int]]):
    d = out / "cells" / tag
    rdir = d / "attempt1"
    rdir.mkdir(parents=True)
    (rdir / "requests.json").write_text(json.dumps([{"id": i, "output_token_ids": json.dumps(t)} for i, t in outputs.items()]))
    (d / "result.json").write_text(json.dumps({"status": "ok", "result_dir": str(rdir)}))


def test_b1_requires_identical_outputs(tmp_path):
    ex = _mod()
    same = {"0": [1, 2, 3, 4], "1": [5, 6, 7]}
    for tag in ("b1_stock", "b1_s2", "b1_s4", "b1_s7", "b1_gp_s4", "b16_stock", "b16_s4"):
        _cell(tmp_path, tag, same)
    _cell(tmp_path, "b16_graphs", {"0": [1, 2, 9, 9], "1": [5, 6, 7]})  # controls may diverge
    assert ex.main_b1(tmp_path, {p.name for p in (tmp_path / "cells").iterdir()}) == 0
    rep = json.loads((tmp_path / "exactness.json").read_text())
    assert rep["pass"] and rep["pairs"]["b16_graphs vs b16_stock"]["identical"] == 1

    bad = tmp_path / "bad"
    for tag in ("b1_stock", "b1_s2", "b1_s4", "b1_s7", "b1_gp_s4"):
        _cell(bad, tag, same)
    (bad / "cells" / "b1_s7" / "attempt1" / "requests.json").write_text(
        json.dumps([{"id": "0", "output_token_ids": json.dumps([1, 2, 3, 4])},
                    {"id": "1", "output_token_ids": json.dumps([5, 6, 8])}]))  # one late token differs
    assert ex.main_b1(bad, {p.name for p in (bad / "cells").iterdir()}) == 1
