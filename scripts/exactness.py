#!/usr/bin/env python3
"""Compare greedy outputs of the `exactness` plan (scripts/engaging/runner.py plan_exactness).

    python scripts/exactness.py results/exactness/<id>

Under greedy decoding, exact speculative sampling makes speculative output equal to dense
output for any budget sequence. In bf16 the verify kernel (k+1 tokens per request) and the
dense decode kernel (1 token) round differently, so a near-tie between two logits can flip
and the sequences diverge after that point; everything before the first divergence must match.

Reported per pair and request: whether the outputs are identical, the first divergent token
position, and the output lengths. Verdict:
  * rotate vs fixed 0.05 (our change; same verify path, only the drafts differ): PASS needs
    every request identical, or diverging no earlier than --min-prefix tokens.
  * each speculative config vs dense: same rule. A failure here with rotate == fixed points
    at SparseSpec's numerics, not at budget switching.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PAIRS = [("greedy_rotate", "greedy_0.05"), ("greedy_0.05", "greedy_dense"), ("greedy_0.10", "greedy_dense"),
         ("greedy_rotate", "greedy_dense")]
# Reference only, not part of the verdict: dense vs dense at batch 1 and 8. If these diverge as early as
# sparse vs dense does, the divergence is bf16 numerics, not the sampler.
CONTROL_PAIRS = [("greedy_dense_B1", "greedy_dense")]
# Score sharing (plan exact_opt): only the drafts differ from greedy_0.05, so they should agree as closely as
# greedy_rotate does; against dense they should diverge where greedy_0.05 does (bf16 numerics).
SHARE_PAIRS = [("greedy_s4", "greedy_0.05"), ("greedy_s2", "greedy_0.05"), ("greedy_s4", "greedy_dense"),
               ("greedy_s2", "greedy_dense"), ("greedy_0.05", "greedy_dense_B1"), ("greedy_s4", "greedy_dense_B1")]


def load_outputs(out: Path, tag: str) -> dict[str, list[int]]:
    res = json.loads((out / "cells" / tag / "result.json").read_text())
    if res.get("status") != "ok":
        raise SystemExit(f"{tag}: status {res.get('status')}")
    reqs = json.loads((Path(res["result_dir"]) / "requests.json").read_text())
    return {str(r["id"]): [int(t) for t in (json.loads(r["output_token_ids"]) if isinstance(r["output_token_ids"], str)
                                             else r["output_token_ids"])] for r in reqs}


def first_divergence(a: list[int], b: list[int]) -> int | None:
    """Index of the first differing token, len of the shorter if one is a prefix, None if equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(a: dict[str, list[int]], b: dict[str, list[int]], min_prefix: int) -> dict:
    if set(a) != set(b):
        raise ValueError(f"request ids differ: {sorted(set(a) ^ set(b))}")
    rows = []
    for rid in sorted(a, key=lambda x: int(x) if x.isdigit() else x):
        d = first_divergence(a[rid], b[rid])
        rows.append({"id": rid, "identical": d is None, "first_divergence": d, "len_a": len(a[rid]), "len_b": len(b[rid])})
    ok = all(r["identical"] or r["first_divergence"] >= min_prefix for r in rows)
    return {"pass": ok, "identical": sum(r["identical"] for r in rows), "n": len(rows), "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-prefix", type=int, default=256)
    a = ap.parse_args()
    present = {p.name for p in (a.out / "cells").iterdir()} if (a.out / "cells").is_dir() else set()
    controls = [p for p in CONTROL_PAIRS + SHARE_PAIRS if set(p) <= present]  # older runs lack these cells
    pairs = [p for p in PAIRS if set(p) <= present] if controls else PAIRS  # exact_opt has no rotate/0.10 cells
    outs = {t: load_outputs(a.out, t) for t in {x for p in pairs + controls for x in p}}
    report, all_ok = {}, True
    for (x, y), control in [(p, False) for p in pairs] + [(p, True) for p in controls]:
        c = compare(outs[x], outs[y], a.min_prefix)
        report[f"{x} vs {y}"] = c | {"control": control}
        if not control:
            all_ok &= c["pass"]
        divs = [r["first_divergence"] for r in c["rows"] if not r["identical"]]
        label = "CONTROL" if control else ("PASS" if c["pass"] else "FAIL")
        print(f"{label:7s} {x} vs {y}: {c['identical']}/{c['n']} identical"
              + (f"; first divergence at tokens {sorted(divs)}" if divs else ""))
    (a.out / "exactness.json").write_text(json.dumps({"min_prefix": a.min_prefix, "pass": all_ok, "pairs": report}, indent=2))
    print(f"exactness: {'PASS' if all_ok else 'FAIL'} (details: {a.out / 'exactness.json'})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
