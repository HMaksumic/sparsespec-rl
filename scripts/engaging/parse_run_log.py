#!/usr/bin/env python3
"""Parse one SparseSpec run.py log (its "Benchmarking Results" table) into a JSON row.

    python scripts/engaging/parse_run_log.py <log> [--extra key=value ...]

The acceptance rate comes from SparseSpec's wandb_logger. If its counters were never
filled (accepted == total == 1, run.py's fallback), it is reported as None, not 100%.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

FIELDS = {
    "time_s": r"time \(s\)",
    "finished_requests": r"Finished Requests",
    "total_input_tokens": r"Total Input Tokens",
    "total_output_tokens": r"Total Output Tokens",
    "avg_output_tokens": r"Avg\. Output Tokens",
    "output_tok_s": r"Output Throughput \(tok/s\)",
    "total_tok_s": r"Total Throughput \(tok/s\)",
    "graph_captured_ratio": r"Graph Captured Ratio",
    "accepted_spec_tokens": r"Accepted Speculative Tokens",
    "total_spec_tokens": r"Total Speculative Tokens",
    "acceptance_rate_pct": r"Acceptance Rate",
}


def parse(text: str) -> dict:
    row: dict = {}
    for key, label in FIELDS.items():
        m = re.findall(rf"\|\s*{label}\s*\|\s*([0-9.]+)\s*\|", text)
        row[key] = float(m[-1]) if m else None
    pool = re.findall(r"tokens per rank: (\d+)K", text)
    row["pool_tokens_k"] = int(pool[-1]) if pool else None
    if row["accepted_spec_tokens"] == 1 and row["total_spec_tokens"] == 1:
        row["acceptance_rate_pct"] = None  # run.py's default when nothing was logged
        row["acceptance_note"] = "spec counters empty (wandb_logger not accumulating?)"
    row["completed"] = row["output_tok_s"] is not None
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--extra", nargs="*", default=[], help="key=value pairs added to the row")
    a = ap.parse_args()
    row = {k: v for k, v in (kv.split("=", 1) for kv in a.extra)}
    row.update(parse(a.log.read_text(errors="replace")))
    row["log"] = str(a.log)
    print(json.dumps(row))


if __name__ == "__main__":
    main()
