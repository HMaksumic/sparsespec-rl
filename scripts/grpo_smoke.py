#!/usr/bin/env python3
"""Two real GPU training steps with synthetic rewards; plumbing test only.

Run on an already provisioned GPU box, or inside a Slurm GPU allocation.
This is not a math-quality, sampling-exactness, full-context memory or speed test.
"""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def validate_rows(rows):
    if len(rows) != 2 or not all(row['updated'] for row in rows):
        raise RuntimeError('smoke must complete two nonzero optimizer updates')
    if rows[1]['rollout_policy'] != rows[0]['next_policy']:
        raise RuntimeError('second rollout did not use the synchronized first update')
    if not Path(rows[-1]['checkpoint'], 'checkpoint.json').is_file():
        raise RuntimeError('final training checkpoint is missing')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new smoke directory')
    parser.add_argument('--backend', choices=('fixed', 'dense', 'vllm'), default='fixed')
    parser.add_argument('--max-new-tokens', type=int, default=64)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data, log = args.out / 'synthetic.jsonl', args.out / 'steps.jsonl'
    # Context exceeds the 192-token floor so SparseSpec exercises selected KV.
    prompt = 'Context numbers: ' + '0 1 2 3 4 5 6 7 8 9 ' * 64
    prompt += '\nInvent a random integer and describe a creative calculation with it.'
    data.write_text(json.dumps(dict(id='gpu-plumbing', prompt=[dict(role='user', content=prompt)], answer='0')) + '\n')
    from sparsespec_rl.grpo.train import main as train

    count = 0
    def synthetic_reward(*_):
        nonlocal count
        count += 1
        return count % 2
    print('SMOKE ONLY: synthetic alternating rewards force group variance; not real DAPO rewards.', flush=True)
    # Real model, native scheduler, policy scoring, backward, optimizer, full
    # weight delivery and checkpoint writes. Only answer scoring is scripted.
    with patch('sparsespec_rl.grpo.train.score_completion', side_effect=synthetic_reward):
        train(['--model', str(args.model), '--backend', args.backend, '--device', 'cuda',
               '--data', str(data), '--out', str(log), '--run-name', 'gpu-smoke-synthetic',
               '--steps', '2', '--prompts-per-step', '1', '--group-size', '4', '--epochs', '1',
               '--max-new-tokens', str(args.max_new_tokens), '--max-model-len', '32768',
               '--temperature', '1.0', '--gradient-checkpointing', '--inference-memory-gb', '32',
               '--min-budget', '192', '--checkpoint-every', '10'])
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    validate_rows(rows)
    report = dict(passed=True, scope='gpu_training_plumbing_only', synthetic_rewards=True,
                  backend=args.backend, steps=2, max_new_tokens=args.max_new_tokens,
                  full_context_memory_verified=False, sampling_exactness_verified=False,
                  checkpoint=rows[-1]['checkpoint'])
    (args.out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
