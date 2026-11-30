"""Reading the hook's per-iteration logs (iterations.jsonl, or .jsonl.gz as committed to the repo).

Rows have ``kind`` iteration | decision | summary (see :func:`sparsespec_rl.sparsespec_hook.write_log`).
"""

from __future__ import annotations

import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator

LOG_NAMES = ("iterations.jsonl", "iterations.jsonl.gz")


def read_jsonl(path: str | Path) -> Iterator[dict]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_iterations(path: str | Path) -> list[dict]:
    return [r for r in read_jsonl(path) if r.get("kind") == "iteration"]


def load_decisions(path: str | Path) -> list[dict]:
    return [r for r in read_jsonl(path) if r.get("kind") == "decision"]


def cell_log(cell_dir: Path) -> Path | None:
    """The iteration log of a cell's last attempt that has one (plain or gzipped)."""
    logs = [p for name in LOG_NAMES for p in cell_dir.glob(f"attempt*/{name}")]
    return max(logs, key=lambda p: int(re.sub(r"\D", "", p.parent.name) or 0), default=None)


def iteration_logs(paths: Iterable[str | Path]) -> list[Path]:
    """Expand files or directories into iteration logs (``*.jsonl`` or ``*.jsonl.gz``)."""
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(q for name in LOG_NAMES for q in p.rglob(name))
        else:
            out.append(p)
    return out


def state_bin(batch_size: float, mean_context: float) -> tuple[int, int]:
    """(floor log2 B, floor log2 mean context): the state grid used by every by-state table."""
    return (int(math.log2(max(batch_size, 1))), int(math.log2(max(mean_context, 1))))


def bin_label(b: tuple[int, int]) -> str:
    return f"B~2^{b[0]} ctx~2^{b[1]}"


def windows(its: list[dict], size: int | None = None) -> list[dict]:
    """Aggregate iterations into windows: the hook's own ``window`` field, or blocks of ``size``
    iterations (dense logs number every iteration as its own window). State is taken at the
    window's first iteration, as the controller saw it when deciding."""
    by: dict[int, list[dict]] = defaultdict(list)
    for it in its:
        by[it["iteration"] // size if size else it["window"]].append(it)
    out = []
    for w in sorted(by):
        x = by[w]
        b0, m0 = x[0]["batch_size"], x[0]["kv_tokens"]
        out.append({"window": w, "budget": x[0]["budget"], "n": len(x),
                    "tokens": sum(i["committed_tokens"] for i in x), "time": sum(i["wall_s"] for i in x),
                    "drafted": sum(i.get("drafted_tokens", 0) for i in x),
                    "accepted": sum(i.get("accepted_tokens", 0) for i in x),
                    "decide": sum(i.get("t_decide_s", 0.0) for i in x),
                    "B": b0, "M": m0, "ctx": m0 / b0 if b0 else 0.0,
                    "B_mean": sum(i["batch_size"] for i in x) / len(x),
                    "M_mean": sum(i["kv_tokens"] for i in x) / len(x),
                    "dkv_mean": sum(i.get("draft_kv_tokens", 0) for i in x) / len(x)})
    return out


__all__ = ["LOG_NAMES", "bin_label", "cell_log", "iteration_logs", "load_decisions", "load_iterations",
           "read_jsonl", "state_bin", "windows"]
