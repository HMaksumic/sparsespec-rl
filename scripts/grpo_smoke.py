#!/usr/bin/env python3
"""Two real GPU training steps with synthetic rewards; plumbing test only.

Run on an already provisioned GPU box, or inside a Slurm GPU allocation.
This is not a math-quality, sampling-exactness, full-context memory or speed test.
"""

import argparse
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def validate_rows(rows, score_share=1):
    if len(rows) != 2 or not all(row['updated'] for row in rows):
        raise RuntimeError('smoke must complete two nonzero optimizer updates')
    if rows[1]['rollout_policy'] != rows[0]['next_policy']:
        raise RuntimeError('second rollout did not use the synchronized first update')
    if not Path(rows[-1]['checkpoint'], 'checkpoint.json').is_file():
        raise RuntimeError('final training checkpoint is missing')
    if score_share > 1:
        for row in rows:
            shared = row.get('inference_metrics', {}).get('score_sharing', {})
            if (shared.get('stride') != score_share or not shared.get('rows')
                    or len(shared['rows']) >= shared.get('layers', 0)):
                raise RuntimeError('score sharing was not observed in both generation calls')


def write_data(path):
    # Context exceeds the 192-token floor so SparseSpec exercises selected KV.
    prompt = 'Context numbers: ' + '0 1 2 3 4 5 6 7 8 9 ' * 64
    prompt += '\nInvent a random integer and describe a creative calculation with it.'
    path.write_text(json.dumps(dict(id='gpu-plumbing', prompt=[dict(role='user', content=prompt)], answer='0')) + '\n')


def training_arguments(args, data, log):
    flags = ['--model', str(args.model), '--backend', args.backend, '--device', 'cuda',
            '--data', str(data), '--out', str(log), '--run-name', 'gpu-smoke-synthetic',
            '--steps', '2', '--prompts-per-step', '1', '--group-size', '4', '--epochs', '1',
            '--rollout-batch-size', str(args.rollout_batch_size),
            '--max-new-tokens', str(args.max_new_tokens), '--max-model-len', str(args.max_model_len),
            '--temperature', '1.0', '--gradient-checkpointing',
            '--inference-memory-gb', str(args.inference_memory_gb),
            '--score-share', str(getattr(args, 'score_share', 1)),
            '--score-share-own-first', str(getattr(args, 'score_share_own_first', 2)),
            '--gpu-memory-utilization', '0.15', '--min-budget', '192', '--checkpoint-every', '10']
    if getattr(args, 'prefill_chunk_size', None) is not None:
        flags.extend(['--prefill-chunk-size', str(args.prefill_chunk_size)])
    if getattr(args, 'verify_training_memory', False):
        flags.append('--verify-training-memory')
    return flags


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new smoke directory')
    parser.add_argument('--backend', choices=('fixed', 'dense', 'vllm'), default='fixed')
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--max-model-len', type=int, default=4096)
    parser.add_argument('--inference-memory-gb', type=float, default=8)
    parser.add_argument('--rollout-batch-size', type=int, default=1)
    parser.add_argument('--score-share', type=int, default=1)
    parser.add_argument('--score-share-own-first', type=int, default=2)
    parser.add_argument('--prefill-chunk-size', type=int)
    parser.add_argument('--verify-training-memory', action='store_true')
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args(argv)
    from sparsespec_rl.grpo.train import main as train

    if args.preflight_only:
        if args.out.exists():
            parser.error('smoke output directory must be new')
        with tempfile.TemporaryDirectory(prefix='grpo-smoke-inputs-') as directory:
            root = Path(directory)
            data = root / 'synthetic.jsonl'
            write_data(data)
            train(training_arguments(args, data, root / 'steps.jsonl') + ['--preflight-only'])
        return
    args.out.mkdir(parents=True, exist_ok=False)
    data, log = args.out / 'synthetic.jsonl', args.out / 'steps.jsonl'
    write_data(data)

    count = 0
    def synthetic_reward(*_):
        nonlocal count
        count += 1
        return count % 2
    print('SMOKE ONLY: synthetic alternating rewards force group variance; not real DAPO rewards.', flush=True)
    # Real model, native scheduler, policy scoring, backward, optimizer, full
    # weight delivery and checkpoint writes. Only answer scoring is scripted.
    with patch('sparsespec_rl.grpo.train.score_completion', side_effect=synthetic_reward):
        train(training_arguments(args, data, log))
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    validate_rows(rows, args.score_share)
    report = dict(passed=True, scope='gpu_training_plumbing_only', synthetic_rewards=True,
                  backend=args.backend, steps=2, max_new_tokens=args.max_new_tokens,
                  inference_memory_gb=args.inference_memory_gb, max_model_len=args.max_model_len,
                  max_concurrent_requests=args.rollout_batch_size,
                  score_share=args.score_share, score_share_own_first=args.score_share_own_first,
                  observed_score_sharing=rows[-1]['inference_metrics'].get('score_sharing'),
                  full_context_memory_verified=False, sampling_exactness_verified=False,
                  checkpoint=rows[-1]['checkpoint'])
    (args.out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
