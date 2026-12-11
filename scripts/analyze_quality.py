"""Output quality per arm: does an optimization change what the model generates?

    python scripts/analyze_quality.py results/opt_final/<id> [more runs ...] --gt dapo_gt.json [--json out.json]

Speculative decoding with exact verification samples from the target distribution, whatever the draft does, so
answer accuracy and response length must match stock SparseSpec (and dense) up to sampling noise. Per cell: DAPO
answer accuracy (last "Answer:" line after </think>, the format the prompt asks for; \\boxed{} as fallback),
mean response length, truncation rate. Per arm, pooled over cells, with a bootstrap over problems for the
difference to `base` (each block samples the same 64 problems x 8, so the comparison is paired by problem).

--gt: [{"seed", "id", "ground_truth", "content"}] for the sampled problems (exported on the cluster from
dapo_math17k_unique.jsonl with ssrl_run.dapo_prompts' sampling). Requests are matched to problems by prompt text.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ANSWER_RE = re.compile(r"Answer\s*:\s*(.+)")


def _boxed(text: str) -> str | None:
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    depth, j = 0, i + len("\\boxed{")
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            if depth == 0:
                return text[j:k]
            depth -= 1
    return None


def normalize(ans: str) -> str:
    a = ans.strip()
    b = _boxed(a)
    if b is not None:
        a = b
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a)
    a = a.replace("$", "").replace("\\!", "").replace("\\,", "").replace(" ", "")
    a = a.rstrip(".").strip()
    if re.fullmatch(r"-?\d+(\.0+)?", a):
        a = str(int(float(a)))
    return a


def extract(text: str) -> str | None:
    """The final answer, or None (e.g. truncated while thinking)."""
    if "</think>" not in text:
        return None
    tail = text.rsplit("</think>", 1)[1]
    m = ANSWER_RE.findall(tail)
    if m:
        return normalize(m[-1])
    b = _boxed(tail)
    return normalize(b) if b is not None else None


def score_cell(cell: Path, by_content: dict[str, dict], clip: int) -> dict | None:
    attempts = sorted(cell.glob("attempt*/requests.json"))
    if not attempts:
        return None
    reqs = json.loads(attempts[-1].read_text())
    rows = []
    for r in reqs:
        prompt = r["tokens"]
        gt = next((g for c, g in by_content.items() if c in prompt), None)
        if gt is None:
            raise SystemExit(f"{cell.name}: request {r['id']} matches no ground-truth problem")
        text = r["generated_tokens"]
        ans = extract(text)
        n_out, n_in = int(r["len_output"]), int(r["len_input"])
        rows.append({"problem": gt["id"], "correct": ans is not None and ans == normalize(gt["ground_truth"]),
                     "answered": ans is not None, "len": n_out, "truncated": n_in + n_out >= clip - 1})
    return {"cell": cell.name, "rows": rows}


def arm_of(tag: str) -> str:
    return tag.split("_", 1)[1] if tag.startswith("rep") else tag


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {"n": n, "acc": sum(r["correct"] for r in rows) / n, "answered": sum(r["answered"] for r in rows) / n,
            "mean_len": sum(r["len"] for r in rows) / n, "trunc": sum(r["truncated"] for r in rows) / n}


def paired_bootstrap(a: list[dict], b: list[dict], key, n_boot: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of key over arm a minus arm b, with a 95% bootstrap interval resampling problems."""
    pa, pb = defaultdict(list), defaultdict(list)
    for r in a:
        pa[r["problem"]].append(key(r))
    for r in b:
        pb[r["problem"]].append(key(r))
    probs = sorted(set(pa) & set(pb))
    diff = {p: sum(pa[p]) / len(pa[p]) - sum(pb[p]) / len(pb[p]) for p in probs}
    point = sum(diff.values()) / len(probs)
    rng = random.Random(seed)
    boots = sorted(sum(diff[rng.choice(probs)] for _ in probs) / len(probs) for _ in range(n_boot))
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    gts = json.loads(a.gt.read_text())
    out = {"cells": {}, "arms": {}, "vs_base": {}}
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for run in a.runs:
        for cell in sorted((run / "cells").iterdir()):
            res_p = cell / "result.json"
            if not res_p.exists():
                continue
            res = json.loads(res_p.read_text())
            if res.get("status") != "ok":
                continue
            c = res["cell"]
            by_content = {g["content"]: g for g in gts if g["seed"] == c.get("prompt_seed", 0)}
            sc = score_cell(cell, by_content, int(c["clip_length"]))
            if sc is None:
                continue
            s = summarize(sc["rows"])
            out["cells"][f"{run.name}/{cell.name}"] = s
            by_arm[arm_of(cell.name)].extend(sc["rows"])
            print(f"   {run.name}/{cell.name:24s} acc {s['acc']:.3f}  answered {s['answered']:.3f}  "
                  f"len {s['mean_len']:7.0f}  trunc {s['trunc']:.3f}")
    print("\n== per arm (pooled)")
    for arm, rows in sorted(by_arm.items()):
        s = summarize(rows)
        out["arms"][arm] = s
        print(f"   {arm:14s} n {s['n']:5d}  acc {s['acc']:.3f}  answered {s['answered']:.3f}  len {s['mean_len']:7.0f}  "
              f"trunc {s['trunc']:.3f}")
    if "base" in by_arm:
        print("\n== difference to base, paired by problem (95% bootstrap CI)")
        for arm, rows in sorted(by_arm.items()):
            if arm == "base":
                continue
            acc = paired_bootstrap(rows, by_arm["base"], lambda r: float(r["correct"]))
            ln = paired_bootstrap(rows, by_arm["base"], lambda r: float(r["len"]))
            out["vs_base"][arm] = {"acc": acc, "len": ln}
            print(f"   {arm:14s} accuracy {100*acc[0]:+5.1f} pts [{100*acc[1]:+5.1f}, {100*acc[2]:+5.1f}]   "
                  f"length {ln[0]:+6.0f} tok [{ln[1]:+6.0f}, {ln[2]:+6.0f}]")
    if a.json:
        a.json.write_text(json.dumps(out, indent=2))
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
