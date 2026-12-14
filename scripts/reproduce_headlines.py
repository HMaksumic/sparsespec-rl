#!/usr/bin/env python3
"""Reproduce headline throughput statistics from the compact archive.

CPU only; Python standard library. Does not launch GPU jobs or
recompute kernel cost fits, accuracy, or per-iteration analysis.

Run from the repository:
    python3 scripts/reproduce_headlines.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parents[1]

PLANS = {
    "opt_final": "20261211-1215",
    "opt_confirm": "20261213-0029",
    "opt_8b_confirm": "20261213-0350",
}

T975 = {
    2: 12.706,
    3: 4.303,
    4: 3.182,
    5: 2.776,
}


def load_archive(archive: Path) -> dict:
    data = {plan: [] for plan in PLANS}

    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            for plan, run in PLANS.items():
                if (
                    f"/{plan}/{run}/cells/" not in name
                    or not name.endswith("/result.json")
                ):
                    continue

                row = json.loads(z.read(name))

                if row.get("status") != "ok":
                    continue

                tag = row["cell"]["tag"]

                if not tag.startswith("rep"):
                    continue

                block, arm = tag.split("_", 1)

                attempts = [
                    json.loads(line)
                    for line in z.read(
                        name.rsplit("/", 1)[0]
                        + "/attempts.jsonl"
                    ).splitlines()
                    if line.strip()
                ]

                success = [
                    r for r in attempts
                    if r.get("outcome") == "ok"
                ][-1]

                node = (
                    success.get("node")
                    or success.get("host")
                )

                if not node:
                    raise ValueError(
                        f"Missing successful node for {tag}"
                    )

                data[plan].append({
                    "plan": plan,
                    "block": block,
                    "arm": arm,
                    "node": node,
                    "tokens_per_s": row[
                        "hook_summary"
                    ]["committed_tok_s"],
                })

    if any(not rows for rows in data.values()):
        raise ValueError(
            "Archive is missing required experiment plans"
        )

    return data


def paired_ci(pairs: list[tuple[float, float]]) -> dict:
    logs = [math.log(a / b) for a, b in pairs]
    n = len(logs)

    if n not in T975:
        raise ValueError(
            f"Unexpected number of qualifying pairs: {n}"
        )

    mean = statistics.fmean(logs)
    half = (
        T975[n] * statistics.stdev(logs)
        / math.sqrt(n)
    )

    gain, low, high = [
        100 * math.expm1(x)
        for x in (mean, mean - half, mean + half)
    ]

    return {
        "n": n,
        "gain_pct": gain,
        "ci95_low_pct": low,
        "ci95_high_pct": high,
        "wins": sum(x > 0 for x in logs),
    }


def by_block(rows: list[dict]) -> dict:
    result = defaultdict(dict)

    for row in rows:
        result[row["block"]][row["arm"]] = row

    return result


def intact_comparisons(
    rows: list[dict],
    arms: list[str],
) -> dict:
    blocks = by_block(rows)

    intact = {
        b: r
        for b, r in blocks.items()
        if all(a in r for a in arms)
        and len({r[a]["node"] for a in arms}) == 1
    }

    results = {
        a + " vs base": paired_ci([
            (
                r[a]["tokens_per_s"],
                r["base"]["tokens_per_s"],
            )
            for r in intact.values()
        ])
        for a in arms[1:]
    }

    if len(arms) == 3:
        results[
            arms[2] + " vs " + arms[1]
        ] = paired_ci([
            (
                r[arms[2]]["tokens_per_s"],
                r[arms[1]]["tokens_per_s"],
            )
            for r in intact.values()
        ])

    return {
        "included_blocks": sorted(intact),
        "excluded_blocks": sorted(
            set(blocks) - set(intact)
        ),
        "comparisons": results,
    }


def svg_chart(values: dict, path: Path) -> None:
    names = {
        "dense": "Ordinary (speed ref.)",
        "base": "Stock SparseSpec",
        "gp": "Cache + graphs",
        "gp_s2": "Groups of 2",
        "gp_s4": "Groups of 4",
        "gp_s7": "Groups of 7",
    }

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'width="860" height="365" '
        'viewBox="0 0 860 365">',
        '<rect width="860" height="365" fill="white"/>',
        '<g font-family="sans-serif" font-size="16" '
        'fill="#17202c">',
        '<text x="20" y="30" font-weight="bold" '
        'font-size="20">Qwen3-1.7B: common-node '
        'mean rollout throughput</text>',
    ]

    for i, arm in enumerate(names):
        if arm not in values:
            continue

        v = values[arm]
        y = 53 + i * 47

        color = (
            "#8d98a6"
            if arm in {"dense", "base"}
            else "#1f5a99"
        )

        parts += [
            f'<text x="20" y="{y+22}">'
            f'{escape(names[arm])}</text>',

            f'<rect x="220" y="{y}" '
            f'width="{540*v/11000:.1f}" '
            f'height="30" fill="{color}"/>',

            f'<text x="835" y="{y+22}" '
            f'text-anchor="end">{v:,.0f}</text>',
        ]

    parts += [
        '<text x="220" y="350" fill="#586674">'
        'Committed output tokens/s; ordinary path '
        'is a speed reference only.</text>',
        '</g></svg>',
    ]

    path.write_text(
        "\n".join(parts),
        encoding="utf-8",
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument(
        "--archive",
        type=Path,
        default=ROOT / "results-2026-12.zip",
    )

    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results"
        / "reproduced-headlines",
    )

    args = p.parse_args()
    data = load_archive(args.archive)

    final = data["opt_final"]

    common_node = Counter(
        r["node"] for r in final
    ).most_common(1)[0][0]

    means = {
        arm: statistics.fmean(
            r["tokens_per_s"]
            for r in final
            if r["node"] == common_node
            and r["arm"] == arm
        )
        for arm in sorted({
            r["arm"]
            for r in final
            if r["node"] == common_node
        })
    }

    final_blocks = by_block(final)
    sharing = {}

    # Table 1 uses paired arithmetic percentage differences.
    # Held-out replication uses geometric ratios.
    for arm in ("gp_s2", "gp_s4", "gp_s7"):
        gains = [
            100 * (
                r[arm]["tokens_per_s"]
                / r["gp"]["tokens_per_s"] - 1
            )
            for r in final_blocks.values()
            if arm in r and "gp" in r
            and r[arm]["node"] == r["gp"]["node"]
        ]

        n = len(gains)
        mean = statistics.fmean(gains)
        half = (
            T975[n] * statistics.stdev(gains)
            / math.sqrt(n)
        )

        sharing[arm] = {
            "n": n,
            "gain_pct": mean,
            "ci95_low_pct": mean - half,
            "ci95_high_pct": mean + half,
        }

    report = {
        "source": str(args.archive),
        "common_node": common_node,
        "common_node_mean_tokens_per_s": means,
        "sharing_only_arithmetic_paired": sharing,
        "qwen3_1_7b_replication": intact_comparisons(
            data["opt_confirm"],
            ["base", "gp_s4", "gp_s7"],
        ),
        "qwen3_8b_replication": intact_comparisons(
            data["opt_8b_confirm"],
            ["base", "s4"],
        ),
    }

    args.out.mkdir(parents=True, exist_ok=True)

    (args.out / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    with (args.out / "cells.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "plan",
                "block",
                "arm",
                "node",
                "tokens_per_s",
            ],
        )

        w.writeheader()

        for rows in data.values():
            w.writerows(rows)

    svg_chart(
        means,
        args.out / "throughput.svg",
    )

    for key in (
        "qwen3_1_7b_replication",
        "qwen3_8b_replication",
    ):
        print(key + ":")

        for label, r in report[key]["comparisons"].items():
            print(
                f"  {label}: {r['gain_pct']:+.1f}% "
                f"(95% CI {r['ci95_low_pct']:+.1f} "
                f"to {r['ci95_high_pct']:+.1f}%, "
                f"n={r['n']})"
            )

    print(
        f"Wrote summary.json, cells.csv and "
        f"throughput.svg to {args.out}"
    )


if __name__ == "__main__":
    main()
