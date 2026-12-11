"""Recompute descriptive reward comparisons from the published evidence (CPU only)."""

import argparse
import csv
import gzip
import json
from pathlib import Path


def audit(root):
    arms = ('dense', 'fixed', 'adaptive')
    training = {
        arm: [json.loads(line) for line in (root / 'training' / arm / 'steps.jsonl').read_text().splitlines()]
        for arm in arms
    }
    schedules_match = all(
        all(training[arm][i][key] == training['dense'][i][key]
            for arm in arms for key in ('prompt_ids', 'generation'))
        for i in range(10)
    )
    def totals(rows):
        n = sum(r['completions'] for r in rows)
        correct = round(sum(r['reward_mean'] * r['completions'] for r in rows))
        truncated = sum(r['truncated'] for r in rows)
        return dict(responses=n, correct=correct, truncated=truncated,
                    reward=correct / n, correct_given_completion=correct / (n - truncated))

    with gzip.open(root / 'rollouts/cell-metrics.json.gz', 'rt') as stream:
        cells = json.load(stream)
    frozen = {
        arm: totals([dict(r, completions=r['responses']) for r in cells
                     if r['checkpoint_label'] == 'base' and r['workload'] == 'natural' and r['arm'] == arm])
        for arm in arms
    }
    controls = {}
    for r in cells:
        if r['checkpoint_label'] != 'base' or r['workload'] != 'control':
            continue
        groups = {}
        for key, tokens in r['control_tokens'].items():
            groups.setdefault(key.split('/')[0], set()).add(tuple(tokens))
        controls[f"{r['arm']}-B{r['config']['batch_size']}"] = {
            key: len(values) for key, values in groups.items()
        }
    paired = {}
    with (root / 'rollouts/requests.csv').open() as stream:
        for r in csv.DictReader(stream):
            if r['checkpoint'] == 'base' and r['workload'] == 'natural':
                paired.setdefault((r['rep'], r['prompt_id'], r['sample']), {})[r['arm']] = r
    return dict(
        scope='Descriptive audit only; no distributional-equivalence test or GPU correctness validation.',
        first10_prompt_and_generation_schedules_match=schedules_match,
        training_step1={arm: totals(training[arm][:1]) for arm in arms},
        training_first10={arm: totals(training[arm][:10]) for arm in arms},
        adaptive_skipped_updates=[r['step'] for r in training['adaptive'][:10] if not r['updated']],
        frozen_base_natural=frozen,
        frozen_base_pairing={arm: dict(
            responses=len(paired),
            identical_response_hashes=sum(v[arm]['token_sha256'] == v['dense']['token_sha256'] for v in paired.values()),
            same_binary_reward=sum(v[arm]['reward'] == v['dense']['reward'] for v in paired.values()),
        ) for arm in ('fixed', 'adaptive')},
        base_greedy_distinct_outputs_per_identical_prompt=controls,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=Path('results/experiments/2026-12-11-l40s'))
    args = parser.parse_args()
    print(json.dumps(audit(args.evidence), indent=2, allow_nan=False))
