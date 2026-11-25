"""Round-level CSV records: the common format for profiling sweeps, benchmarks and traces.

One row per round. The profiling instrumentation in the real engine should emit exactly
these columns, so the offline analysis (headroom, oracle, latency calibration) runs the
same way on simulated and real data.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Iterable

from .types import RoundResult, is_dense, parse_budget

_RESULT_FIELDS = [f.name for f in fields(RoundResult)]
COLUMNS = ["run_id", "checkpoint_id", "seed", *_RESULT_FIELDS]
#: Columns without a default in RoundResult; the rest may be missing from older CSVs.
REQUIRED = ["run_id", "checkpoint_id", "seed", "round_index", "budget", "batch_size", "kv_tokens", "committed_tokens"]


@dataclass(frozen=True)
class ProfileRecord:
    run_id: str
    checkpoint_id: str
    seed: int
    result: RoundResult


def write_records(path: str | Path, records: Iterable[ProfileRecord]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for rec in records:
            r = rec.result
            row = [rec.run_id, rec.checkpoint_id, rec.seed]
            for name in _RESULT_FIELDS:
                v = getattr(r, name)
                if name == "budget":
                    v = "dense" if is_dense(v) else repr(float(v))
                row.append(v)
            w.writerow(row)
            n += 1
    return n


def read_records(path: str | Path) -> list[ProfileRecord]:
    types = {f.name: f.type for f in fields(RoundResult)}
    out = []
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        missing = set(REQUIRED) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            kw = {}
            for name in _RESULT_FIELDS:
                raw = row.get(name)
                if raw is None or raw == "":
                    continue  # optional column absent: RoundResult default applies
                if name == "budget":
                    kw[name] = parse_budget(raw)
                elif types[name] in ("int", int):
                    kw[name] = int(raw)
                else:
                    kw[name] = float(raw)
            out.append(ProfileRecord(row["run_id"], row["checkpoint_id"], int(row["seed"]), RoundResult(**kw)))
    return out

