#!/usr/bin/env python3
"""Fit the adaptive controller's window model from rotation runs' iteration logs.

    python scripts/fit_window_model.py --out results/calibration/window_model.json \
        results/profile_rollout/<id>/cells/*_rotate/attempt*/iterations.jsonl

Prints the fit (coefficients, α per budget, RMSE) and per-file throughput by budget.
See sparsespec_rl.controller.window for the model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sparsespec_rl.controller.window import fit_window_model  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", type=int, default=8)
    a = ap.parse_args()
    rows = []
    for f in a.logs:
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("kind") == "iteration":
                rows.append({**r, "run": str(f)})
    model = fit_window_model(rows, window=a.window)
    model.meta["sources"] = [str(f) for f in a.logs]
    model.save(a.out)
    print(json.dumps({"coef": dict(zip(("a", "b_per_req", "c_per_draft_kv", "d_per_kv"), model.coef)),
                      "alpha": model.alpha, **model.meta}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
