#!/usr/bin/env python3
"""Write DAPO-Math-17k's unique prompts to a JSONL file (run once, on a node with network).

The HF dataset has 1,791,700 rows but only 17,398 distinct prompts (each is repeated
~100x), so sampling rows directly gives duplicate problems. GPU jobs read this file
instead (fast, offline, deterministic order).

    python scripts/prep_dapo.py --out $SSRL_SCRATCH/data/dapo_math17k_unique.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO = "BytedTsinghua-SIA/DAPO-Math-17k"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from datasets import load_dataset

    d = load_dataset(REPO, split="train")
    seen: dict[str, dict] = {}
    for prompt, rm in zip(d["prompt"], d["reward_model"]):
        key = json.dumps(prompt, sort_keys=True)
        if key not in seen:
            seen[key] = {"prompt": prompt, "ground_truth": (rm or {}).get("ground_truth")}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for i, row in enumerate(seen.values()):
            f.write(json.dumps({"id": i, **row}) + "\n")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()[:16]
    print(json.dumps({"rows": len(d), "unique_prompts": len(seen), "out": str(out), "sha256_16": digest}))


if __name__ == "__main__":
    main()
