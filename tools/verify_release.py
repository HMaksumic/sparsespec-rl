"""Verify and replay available paper evidence without a GPU or model weights."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean, stdev
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_opt import T975, paired_ratio
from scripts.analyze_quality import paired_bootstrap, summarize

ZIP = "results-2026-12.zip"
PAPER_ROOT = "results-2026-12"
Q17 = "2-optimizations-qwen3-1.7b"
Q8 = "3-qwen3-8b"
PLANS = {
    "opt_final": (Q17, "20261211-1215", 4, ("dense", "base", "gp", "gp_s2", "gp_s4", "gp_s7")),
    "opt_confirm": (Q17, "20261213-0029", 5, ("base", "gp_s4", "gp_s7")),
    "opt_8b": (Q8, "20261213-0023", 3, ("dense", "base", "s2", "s4")),
    "opt_8b_confirm": (Q8, "20261213-0350", 4, ("base", "s4")),
}
GRPO = Path("results/experiments/2026-12-13-grpo-50-three-way")
COST = Path("docs/reports/figures/rollout-opt/numbers.json")
FINAL_COST = Path("docs/reports/2026-12-12-opt-final-results.md")
KERNEL_COST = Path("docs/reports/figures/mech/kernels.json")
PIN = "5c9616c9af109ecec0fdf193221d3f5be6f05922"
# These rounded paper values are assertions only. Plots and tables use recomputed values.
PAPER_PAIRED = (
    ("opt_final", "gp_s2", "gp", 4, 8.5, 4.5, 12.5),
    ("opt_final", "gp_s4", "gp", 4, 13.3, 9.7, 16.9),
    ("opt_final", "gp_s7", "gp", 4, 17.7, 14.2, 21.3),
    ("opt_confirm", "gp_s4", "base", 4, 20.2, 15.6, 24.9),
    ("opt_confirm", "gp_s7", "base", 4, 25.8, 24.0, 27.6),
    ("opt_confirm", "gp_s7", "gp_s4", 4, 4.7, 1.6, 7.9),
    ("opt_8b_confirm", "s4", "base", 3, 11.4, 6.9, 16.2),
)
HEARTBEAT = re.compile(
    r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d).*?\[Heartbeat\] step: \d+, "
    r"batch size (\d+).*?completed: (\d+)"
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(payload):
    return [json.loads(line) for line in payload.splitlines() if line.strip()]


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archives():
    with (ROOT / "docs/archive-manifest.csv").open(encoding="utf-8", newline="") as stream:
        archives = {r["archive"]: r["sha256"] for r in csv.DictReader(stream) if r["type"] == "archive"}
    require(set(archives) == {ZIP, "results-controller_v2.tar.gz", "results.tar.gz"},
            "Archive manifest is missing a root evidence bundle")
    for name, expected in archives.items():
        require(checksum(ROOT / name) == expected, f"SHA-256 mismatch for {name}")
    return archives


def cell_path(plan, tag):
    group, run, _, _ = PLANS[plan]
    return f"{PAPER_ROOT}/{group}/{plan}/{run}/cells/{tag}"


def cells_for(archive, plan):
    group, run, reps, arms = PLANS[plan]
    model = "Qwen3-1.7B" if group == Q17 else "Qwen3-8B"
    blocks = {}
    for i in range(1, reps + 1):
        block = f"rep{i}"
        blocks[block] = {}
        for arm in arms:
            tag = f"{block}_{arm}"
            source = cell_path(plan, tag) + "/result.json"
            record = json.loads(archive.read(source))
            cfg, meta = record["cell"], record["meta"]
            options = json.loads(cfg["opts"] or "{}")
            share = int(arm[-1]) if arm in {"gp_s2", "gp_s4", "gp_s7", "s2", "s4"} else 1
            require(record["status"] == "ok" and cfg["tag"] == tag and cfg["block"] == block,
                    f"{plan}/{tag}: run missing, failed, or mismatched")
            require(record["model"].rstrip("/").endswith(model) and meta["gpu_type"] == "NVIDIA H200"
                    and meta["sparsespec_commit"] == PIN and meta["git"]["commit"]
                    and not meta["git"]["dirty"] and meta["slurm_node"],
                    f"{plan}/{tag}: model, GPU, or source revision provenance mismatch")
            require(
                cfg["dataset"] == "dapo" and cfg["max_batch_size"] == 256 and cfg["num_requests"] == 512
                and cfg["group"] == 8 and cfg["clip_length"] == 16384 and cfg["temperature"] == 1
                and cfg["prompt_seed"] == int(plan.endswith("_confirm")) and cfg["k"] == 6
                and cfg["min_budget"] == 192 and options.get("score_share", 1) == share
                and options.get("graph_buckets") == ("fine" if arm.startswith("gp") else None)
                and options.get("mirror_gib") == (127 if arm.startswith("gp") else None)
                and options.get("verify_kv") == (524288 if arm.startswith("gp") else None)
                and options.get("own_first", 2) == 2
                and (record["kv_cache"] == "full" if arm == "dense"
                     else record["kv_cache"] == "pillar" and record["budget_ratio"] == 0.05),
                f"{plan}/{tag}: benchmark settings differ from the paper",
            )
            chunks = record["hook_summary"]["by_budget"].values()
            tokens = sum(chunk["committed"] for chunk in chunks)
            seconds = sum(chunk["wall_s"] for chunk in chunks)
            require(tokens > 0 and seconds > 0, f"{plan}/{tag}: invalid token or time denominator")
            rate = tokens / seconds
            require(math.isclose(rate, record["hook_summary"]["committed_tok_s"], rel_tol=1e-6),
                    f"{plan}/{tag}: throughput disagrees with the archived token/time counters")
            blocks[block][arm] = dict(source=source, attempt=record["attempt"], node=meta["slurm_node"],
                                     revision=meta["git"]["commit"], model=model, settings=cfg,
                                     tokens=tokens, seconds=seconds, tok_s=rate)
    return blocks


def request_source(cell):
    directory = cell["source"].removesuffix("/result.json")
    return f"{directory}/attempt{cell['attempt']}/requests_meta.jsonl"


def scoring(archive, blocks):
    by_arm = defaultdict(list)
    sources = []
    for arms in blocks.values():
        for arm, cell in arms.items():
            source = request_source(cell)
            sources.append(source)
            examples = lines(archive.read(source))
            require(len(examples) == 512 and len({entry["id"] for entry in examples}) == 512,
                    f"Unexpected request count in {source}")
            for entry in examples:
                require(entry["problem"] is not None and type(entry["correct"]) is bool,
                        f"Missing archived grading result in {source}")
                by_arm[arm].append(dict(
                    problem=(entry["problem"]["seed"], entry["problem"]["id"]),
                    correct=entry["correct"], answered=entry["answer"] is not None, len=entry["len_output"],
                    truncated=entry["len_input"] + entry["len_output"] >= cell["settings"]["clip_length"] - 1,
                ))
    require(all(len({row["problem"] for row in data}) == 64 for data in by_arm.values()),
            "Accuracy bootstrap requires 64 matched DAPO problems per arm")
    stock_problems = {row["problem"] for row in by_arm["base"]}
    require(all({row["problem"] for row in data} == stock_problems for data in by_arm.values()),
            "The accuracy arms must have identical problem sets")
    return {
        arm: {**summarize(data),
              "vs_base": paired_bootstrap(data, by_arm["base"], lambda row: int(row["correct"]))}
        for arm, data in by_arm.items()
    }, sources


def stock_problem_ids(archive, blocks):
    problem_ids = set()
    for arms in blocks.values():
        rows = lines(archive.read(request_source(arms["base"])))
        current_ids = {row["problem"]["id"] for row in rows if row["problem"] is not None}
        require(len(current_ids) == 64 and (not problem_ids or current_ids == problem_ids),
                "Stock blocks must reuse the same 64 DAPO problem IDs within each plan")
        problem_ids = current_ids
    return problem_ids


def timeline(archive, block):
    result = {}
    for arm in ("base", "gp_s4"):
        cell = block[arm]
        source = cell["source"].removesuffix("/result.json") + f"/attempt{cell['attempt']}.log"
        heartbeat = HEARTBEAT.findall(archive.read(source).decode("utf-8"))
        require(len(heartbeat) > 10, f"No scheduler timeline in {source}")
        start = datetime.fromisoformat(heartbeat[0][0])
        result[arm] = dict(source=source, heartbeats=[
            [(datetime.fromisoformat(when) - start).total_seconds(), int(active), int(completed)]
            for when, active, completed in heartbeat
        ])
    return result


def grpo_rows():
    data = {}
    for arm in ("dense", "fixed", "score-sharing"):
        source = GRPO / arm / "steps.jsonl"
        rows = lines((ROOT / source).read_bytes())
        require([r["step"] for r in rows] == list(range(1, 51))
                and all(r["rollout_seconds"] > 0 and r["committed_tokens"] > 0 for r in rows),
                f"Incomplete GRPO history in {source}")
        matched = rows[10:]
        matched_rate = sum(row["committed_tokens"] for row in matched) / sum(row["rollout_seconds"] for row in matched)
        data[arm] = dict(source=source.as_posix(), matched_tok_s=matched_rate, rows=[
            dict(step=r["step"], reward=r["reward_mean"], rollout_tok_s=r["committed_tokens"] / r["rollout_seconds"])
            for r in rows
        ])
    return data


def cost_summary():
    """Redraw the published fit against the final means; raw iterations were pruned."""
    text = (ROOT / FINAL_COST).read_text(encoding="utf-8")
    rows = dict((arm, (int(layers), float(measured))) for arm, layers, measured in re.findall(
        r"(?m)^\| (base|gp(?:_s[247])?) \| (\d+) \| [^|]+ \| [^|]+ \| \*{0,2}(\d+\.\d+)", text))
    require(set(rows) == {"base", "gp", "gp_s2", "gp_s4", "gp_s7"}, "Final verification-cost means are missing")
    dense = next(row["attn_ns_per_kv"]["coef"] for row in load(ROOT / KERNEL_COST) if row["cell"] == "kern_dense")
    return dict(points=rows, fit=load(ROOT / COST)["cost"]["fit"], dense=dense,
                sources=[path.as_posix() for path in (FINAL_COST, COST, KERNEL_COST)])


def check_paper(archive):
    blocks = {plan: cells_for(archive, plan) for plan in PLANS}
    prompt_overlap = {}
    for initial, confirm in (("opt_final", "opt_confirm"), ("opt_8b", "opt_8b_confirm")):
        original = stock_problem_ids(archive, blocks[initial])
        replication = stock_problem_ids(archive, blocks[confirm])
        prompt_overlap[confirm] = dict(initial=initial, new=len(replication - original),
                                       shared=sorted(original & replication))
    differences = []
    paired = []
    for plan, arm, base, count, gain, lo, hi in PAPER_PAIRED:
        qualifying = {
            block: rows for block, rows in blocks[plan].items()
            if len({c["node"] for c in (rows.values() if plan.endswith("_confirm")
                                        else (rows[arm], rows[base]))}) == 1
        }
        pairs = [(r[arm]["tok_s"], r[base]["tok_s"]) for r in qualifying.values()]
        require(len(pairs) >= 2, f"Too few qualifying blocks for {plan}/{arm}/{base}")
        if plan == "opt_final":
            ratios = [x / y - 1 for x, y in pairs]
            center = fmean(ratios)
            half = T975[len(ratios) - 1] * stdev(ratios) / math.sqrt(len(ratios))
            result = dict(n=len(ratios), gain=center, lo=center - half, hi=center + half)
        else:
            result = paired_ratio(pairs)
        if result["n"] != count or any(abs(100 * result[k] - expected) > .08
                                        for k, expected in (("gain", gain), ("lo", lo), ("hi", hi))):
            differences.append(f"{plan} {arm}/{base}: published {gain}% [{lo}, {hi}], n={count}; recomputed {result}")
        paired.append(dict(plan=plan, arm=arm, baseline=base, blocks=list(qualifying), **result))

    # Table 1 reports an unpaired comparison on the node covering the most cells.
    final = blocks["opt_final"]
    nodes = [c["node"] for block in final.values() for c in block.values()]
    node = max(set(nodes), key=nodes.count)
    same_node = {arm: [row[arm] for row in final.values() if row[arm]["node"] == node]
                 for arm in PLANS["opt_final"][-1]}
    accuracy, accuracy_sources = scoring(archive, final)
    table = {}
    for arm, same in same_node.items():
        require(len(same) in (2, 3), f"{arm}: unexpected same-node sample count")
        table[arm] = dict(runs=len(same), mean_tok_s=fmean(c["tok_s"] for c in same),
                          mean_wall_s=fmean(c["seconds"] for c in same), accuracy=accuracy[arm])
    stock = table["base"]["mean_tok_s"]
    for arm, expected in {"base": 8110, "gp_s4": 9620, "gp_s7": 10003}.items():
        if abs(table[arm]["mean_tok_s"] - expected) > 0.6:
            differences.append(f"{arm}: same-node mean differs from Table 1 ({expected} tok/s)")
    for arm, expected in {"gp": 3.9, "gp_s2": 13.6, "gp_s4": 18.6, "gp_s7": 23.3}.items():
        if abs(100 * (table[arm]["mean_tok_s"] / stock - 1) - expected) > .11:
            differences.append(f"{arm}: same-node gain differs from Table 1 ({expected}%)")
    for arm, expected in {"gp": 1.2, "gp_s2": 1.6, "gp_s4": 1.1, "gp_s7": 1.2}.items():
        if abs(100 * accuracy[arm]["vs_base"][0] - expected) > .11:
            differences.append(f"{arm}: paired accuracy differs from Table 1 ({expected} pp)")
    if abs(100 * accuracy["base"]["acc"] - 60.9) > .11:
        differences.append("Stock accuracy differs from the paper's 60.9%")

    eight = blocks["opt_8b"]
    mean_8b = fmean(r["s4"]["tok_s"] / r["base"]["tok_s"] - 1 for r in eight.values())
    if abs(100 * mean_8b - 10.7) > .11:
        differences.append("The unpaired initial 8B mean gain differs from 10.7%")
    grpo = grpo_rows()
    for arm, expected in {"dense": 484, "fixed": 425, "score-sharing": 414}.items():
        if abs(grpo[arm]["matched_tok_s"] - expected) > 0.51:
            differences.append(f"{arm}: matched GRPO throughput differs from the paper ({expected} tok/s)")
    return dict(blocks=blocks, paired=paired, table_1=table, initial_8b_mean_gain=mean_8b,
                accuracy_sources=accuracy_sources, prompt_overlap=prompt_overlap,
                scheduler_timeline=timeline(archive, final["rep1"]),
                verification_cost=cost_summary(), grpo=grpo, discrepancies=differences)


def draw(report, out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from scripts.make_report import fig_cost, fig_quality

    table = report["table_1"]
    arms = ("dense", "base", "gp", "gp_s2", "gp_s4", "gp_s7")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.bar(arms, [table[arm]["mean_wall_s"] / 60 for arm in arms])
    ax.set(ylabel="Minutes per rollout batch", title="Mean wall time on the common node (paper Figure 2a)")
    fig.savefig(out / "rollout-time.png", dpi=160)
    plt.close(fig)
    fig_quality({a: {"acc": table[a]["accuracy"]["vs_base"]} for a in arms if a not in {"base", "dense"}},
                out / "accuracy.png")

    fig, (active, completed) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for arm, entry in report["scheduler_timeline"].items():
        elapsed, batch, count = zip(*entry["heartbeats"])
        active.plot(elapsed, batch, label=arm)
        completed.plot(elapsed, count, label=arm)
    active.set(xlabel="Seconds since first heartbeat", ylabel="Active requests")
    completed.set(xlabel="Seconds since first heartbeat", ylabel="Completed requests")
    active.legend()
    fig.suptitle("Matched batch scheduler heartbeats")
    fig.savefig(out / "batch-timeline.png", dpi=160)
    plt.close(fig)

    cost = report["verification_cost"]
    fig_cost([value for arm, value in cost["points"].items() if arm != "base"],
             cost["dense"], cost["fit"], out / "verification-cost.png",
             point_label="Published final means (four runs each)", stock_reference=cost["points"]["base"])

    fig, (reward, throughput) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for arm, entry in report["grpo"].items():
        rows = entry["rows"]
        reward.plot([r["step"] for r in rows[4:]],
                    [100 * fmean(r["reward"] for r in rows[i-4:i+1]) for i in range(4, len(rows))], label=arm)
        throughput.plot([r["step"] for r in rows], [r["rollout_tok_s"] for r in rows], label=arm)
    reward.set(xlabel="GRPO iteration", ylabel="Reward (%)", title="Trailing five iterations")
    throughput.axvspan(1, 10, color="0.9", zorder=0)
    throughput.set(xlabel="GRPO iteration", ylabel="Rollout tokens/s", title="First 10 iterations use unequal concurrency")
    reward.legend()
    fig.savefig(out / "grpo-training.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    try:
        args.out.mkdir(parents=True)
        digests = verify_archives()
        with ZipFile(ROOT / ZIP) as archive:
            report = check_paper(archive)
        report.update(evidence=digests, mode="archived", replay_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
        (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if report["discrepancies"]:
            raise ValueError("\n".join(report["discrepancies"]))
        with (args.out / "throughput-and-accuracy.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("arm", "same_node_runs", "mean_tokens_per_second", "mean_wall_seconds",
                             "all_block_requests", "accuracy", "accuracy_delta", "bootstrap_low", "bootstrap_high"))
            for arm, row in report["table_1"].items():
                accuracy = row["accuracy"]
                writer.writerow((arm, row["runs"], row["mean_tok_s"], row["mean_wall_s"],
                                 accuracy["n"], accuracy["acc"], *accuracy["vs_base"]))
        if args.figures:
            draw(report, args.out)
            for name in ("rollout-time", "accuracy", "batch-timeline", "verification-cost", "grpo-training"):
                require((args.out / f"{name}.png").stat().st_size > 0, f"Empty figure {name}")
        for row in report["paired"]:
            print(f"{row['plan']} {row['arm']} vs {row['baseline']}: {row['gain']:+.1%} "
                  f"[{row['lo']:+.1%}, {row['hi']:+.1%}], n={row['n']}")
        for plan, overlap in report["prompt_overlap"].items():
            print(f"{plan}: {overlap['new']} new and {len(overlap['shared'])} shared DAPO problems "
                  f"relative to {overlap['initial']}")
        print(f"Verified archived evidence. Outputs: {args.out}")
        return 0
    except (KeyError, OSError, ValueError, TypeError, subprocess.SubprocessError) as error:
        print(f"Archived reproduction failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
