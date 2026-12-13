"""Pack the pulled cluster results into one organized zip that fits in git (< 100 MB).

    python scripts/archive_results.py [--src results/remote/engaging] [--gt GT.json] [--out results-2026-12.zip]

Build it on the cluster, where every raw file is (locally many are offloaded to iCloud):
    python scripts/archive_results.py --src ~/sparsespec-rl --gt <copy of data/dapo_gt_seed0_1.json> --out <zip>

Runs are grouped by the question they answer (GROUPS). Every run keeps its run-level files (summary.json,
runs.jsonl, kv_cap.json, env/, jobs/) and every cell its result.json, attempts.jsonl, summary.log, attempt logs,
probe outputs and kernel traces. Two kinds of raw data are left out, because they are 21 GB:

- requests.json (generated tokens) becomes requests_meta.jsonl: id, lengths, last token, the problem it answers,
  the extracted answer and whether it is correct (analyze_quality's extraction against data/dapo_gt_seed0_1.json).
  The greedy exactness runs (KEEP_TOKENS) keep requests.json, since exactness.py compares tokens.
- iterations.jsonl (per-step timings, input of analyze_cost / analyze_opt phases) is left out entirely.

Both stay in results/remote/engaging (local) and on the cluster's scratch.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_quality import extract, normalize  # noqa: E402

GROUPS = {  # the runs the reports and the paper use, as plan/run id
    "1-reproduction-and-tuning": ["budget_sweep/20261127-paper", "k_sweep/20261209-0011"],
    "2-optimizations-qwen3-1.7b": ["opt_ablation/20261210-2138", "opt_system/20261210-2139",
                                   "opt_final/20261211-1215", "opt_confirm/20261213-0029"],
    "3-qwen3-8b": ["opt_8b/20261213-0023", "opt_8b_confirm/20261213-0350"],
    "4-mechanism": ["mech_probe/20261213-0054", "opt_overlap/20261213-0402", "opt_overlap2/20261213-0611"],
    "5-correctness": ["exact_opt/20261211-1214", "exact_b1/20261213-0055", "dense_check/20261212-1124",
                      "hf_reference/32793709", "hf_reference/run2", "hf_score/32883266.json",
                      "hf_score/32886627.json", "hf_score/32893070.json"],
}
KEEP_TOKENS = {"exact_opt", "exact_b1"}
SKIP_NAMES = {"iterations.jsonl"}
SKIP_PREFIXES = ("lock", "batch_")


def skipped(p: Path) -> bool:
    return p.name in SKIP_NAMES or p.name.startswith(SKIP_PREFIXES) or ".claim" in p.name or ".stale" in p.name


def requests_meta(reqs: list[dict], gts: list[dict]) -> str:
    rows = []
    for r in reqs:
        text, full = r.get("generated_tokens", ""), r.get("tokens", "")
        prompt = full[:len(full) - len(text)] if full.endswith(text) else full
        gt = next((g for g in gts if g["content"] in prompt), None)
        ans = extract(text)
        ids = r.get("output_token_ids") or []
        rows.append({"id": r["id"], "len_input": r["len_input"], "len_output": r["len_output"],
                     "last_token": ids[-1] if ids else None,
                     "problem": None if gt is None else {"seed": gt["seed"], "id": gt["id"]},
                     "answer": ans,
                     "correct": None if gt is None else ans is not None and ans == normalize(gt["ground_truth"])})
    return "".join(json.dumps(x) + "\n" for x in rows)


README = """# Results archive (December 2026)

Built by scripts/archive_results.py from results/remote/engaging. One folder per question; inside, the
runner's layout: <group>/<plan>/<run id>/{summary.json, runs.jsonl, kv_cap.json, env/, jobs/, cells/<cell>/}.

| Folder | Plans | Report (docs/reports/) |
|---|---|---|
| 1-reproduction-and-tuning | budget_sweep, k_sweep | 2026-12-12-rollout-optimizations.md |
| 2-optimizations-qwen3-1.7b | opt_ablation, opt_system, opt_final, opt_confirm | 2026-12-12-opt-final-results.md, 2026-12-13-opt-confirm-results.md |
| 3-qwen3-8b | opt_8b, opt_8b_confirm | 2026-12-13-opt-8b-results.md |
| 4-mechanism | mech_probe, opt_overlap, opt_overlap2 | 2026-12-13-mechanism-results.md, 2026-12-13-opt-overlap-results.md |
| 5-correctness | exact_opt, exact_b1, dense_check, hf_reference, hf_score | 2026-12-12-opt-final-results.md, 2026-12-13-mechanism-results.md |

Predictions for every plan: docs/decisions/2026-12-12-mechanism-predictions.md. Earlier runs (paper_rollout,
eval_adaptive, adapter_smoke, controller_v2) are in results.tar.gz and results-controller_v2.tar.gz.

Per cell: result.json (throughput, acceptance, KV cache, settings), attempts.jsonl (node, job, outcome of each
attempt), summary.log, attempt logs, and for probe cells their probe output and kernel traces.

Left out (21 GB; kept locally in results/remote/engaging and on the cluster's scratch):
- requests.json, the generated tokens. Replaced by requests_meta.jsonl: one line per request with id,
  len_input, len_output, last_token, problem {seed, id}, answer (as analyze_quality extracts it) and correct
  (against data/dapo_gt_seed0_1.json). exact_opt and exact_b1 keep requests.json (exactness.py compares tokens).
  budget_sweep sampled its prompts differently and was not scored, so its problem and correct are null.
- iterations.jsonl, the per-step timings that analyze_cost.py and analyze_opt.py's phase table read.
- hf_reference's batch_*.json (the same requests as requests.json, saved per batch).
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("results/remote/engaging"))
    ap.add_argument("--out", type=Path, default=Path("results-2026-12.zip"))
    ap.add_argument("--gt", type=Path, help="default: <src>/data/dapo_gt_seed0_1.json")
    a = ap.parse_args()
    gt_path = a.gt or a.src / "data" / "dapo_gt_seed0_1.json"
    gts = json.loads(gt_path.read_text())
    top = a.out.stem
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr(f"{top}/README.md", README)
        z.write(gt_path, f"{top}/data/{gt_path.name}")
        for group, runs in GROUPS.items():
            for run in runs:
                root, plan = a.src / "results" / run, run.split("/")[0]
                if not root.exists():
                    raise SystemExit(f"missing {root}")
                for p in [root] if root.is_file() else sorted(root.rglob("*")):
                    if not p.is_file() or skipped(p):
                        continue
                    arc = f"{top}/{group}/{run}" + ("" if p == root else f"/{p.relative_to(root)}")
                    if p.name == "requests.json" and plan not in KEEP_TOKENS:
                        z.writestr(arc.replace("requests.json", "requests_meta.jsonl"),
                                   requests_meta(json.loads(p.read_text()), gts))
                    else:
                        z.write(p, arc)
                print(f"{group}/{run}", flush=True)
    print(f"{a.out}: {a.out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
