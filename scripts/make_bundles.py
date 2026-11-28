#!/usr/bin/env python3
"""Build the budget sweep's continuation bundles from a `bundles` plan run.

    python scripts/make_bundles.py results/bundles/<id> [--out $SSRL_SCRATCH/data/bundles]

For each generation cell gen_<ckpt>, keeps the requests that reached the cap (run.py's --clip_length
bounds prompt + output, so: len_input + len_output = BUNDLE_LEN, i.e. still reasoning at 8K), and writes N_BUNDLES files <ckpt>_b<i>.jsonl of BUNDLE_SIZE rows
{"text": prompt + continuation, "id", "len_input", "len_output"}. The text is the decoded token
sequence; run.py re-tokenizes it (Qwen3's tokenizer parses the chat special tokens), so the
re-encoded length is checked against the original and reported. Same paper setup as App. F.2.3:
"three fixed bundles of mathematical continuations sampled at temperature one".
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "engaging"))

import runner  # noqa: E402  (BUNDLE_* constants, BUNDLE_SOURCES)


def latest_requests(cell_dir: Path) -> Path:
    paths = sorted(cell_dir.glob("attempt*/requests.json"), key=lambda p: int(p.parent.name[len("attempt"):]))
    if not paths:
        raise SystemExit(f"no requests.json under {cell_dir}")
    return paths[-1]


def select(rows: list[dict], cap: int, size: int, n: int, seed: int = 0) -> list[list[dict]]:
    full = [r for r in rows if r["len_input"] + r["len_output"] >= cap]
    if len(full) < size * n:
        raise SystemExit(f"only {len(full)} of {len(rows)} requests reached {cap} tokens; need {size * n}")
    random.Random(seed).shuffle(full)
    return [full[i * size:(i + 1) * size] for i in range(n)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="results/bundles/<id>")
    ap.add_argument("--out", type=Path, default=Path(os.path.expandvars(runner.BUNDLE_DIR)))
    ap.add_argument("--no-check", action="store_true", help="skip the re-tokenization length check")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tok = None
    if not a.no_check:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(os.environ.get("SSRL_MODEL", "Qwen/Qwen3-1.7B"))
    for ck in runner.BUNDLE_SOURCES:
        rows = json.loads(latest_requests(a.run / "cells" / f"gen_{ck}").read_text())
        lens = sorted(r["len_output"] for r in rows)
        print(f"{ck}: {len(rows)} requests, output length median {lens[len(lens) // 2]}, "
              f"{sum(r['len_input'] + r['len_output'] >= runner.BUNDLE_LEN for r in rows)} reached {runner.BUNDLE_LEN} (prompt + output)")
        for i, bundle in enumerate(select(rows, runner.BUNDLE_LEN, runner.BUNDLE_SIZE, runner.N_BUNDLES), start=1):
            drift = []
            path = a.out / f"{ck}_b{i}.jsonl"
            with path.open("w") as f:
                for r in bundle:
                    if tok is not None:
                        drift.append(len(tok(r["tokens"])["input_ids"]) - (r["len_input"] + r["len_output"]))
                    f.write(json.dumps({"text": r["tokens"], "id": r["id"], "len_input": r["len_input"],
                                        "len_output": r["len_output"]}) + "\n")
            ctx = [r["len_input"] + r["len_output"] for r in bundle]
            msg = f"  {path}: {len(bundle)} prompts, context {min(ctx)}-{max(ctx)} tokens"
            if drift:
                msg += f", re-tokenized length drift {min(drift)}..{max(drift)}"
            print(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
