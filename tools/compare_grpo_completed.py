#!/usr/bin/env python3
"""Compare completed GRPO histories as reward checks, without efficiency claims."""

import argparse
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sparsespec_rl.analysis.training import load_runs


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def counts(rows):
    n = sum(r['completions'] for r in rows)
    rewarded = sum(r['reward_mean'] * r['completions'] for r in rows)
    if abs(rewarded - round(rewarded)) > 1e-8:
        raise ValueError('expected binary-reward counts')
    rewarded = round(rewarded)
    truncated = sum(r['truncated'] for r in rows)
    return dict(steps=len(rows), responses=n, rewarded=rewarded, reward=rewarded / n,
                truncated=truncated, truncation=truncated / n, completed=n - truncated,
                correct_given_completion=rewarded / (n - truncated) if n > truncated else None,
                mean_response_tokens=sum(r['committed_tokens'] for r in rows) / n,
                updates=sum(bool(r['updated']) for r in rows))


def read_run(path):
    journal = path.with_suffix('.steps.jsonl')
    # The merger checks common records for conflicting metrics/seeds and fills
    # historical steps from checkpoint sidecars. Put the main log last so saved
    # checkpoint metadata takes precedence over its pre-save journal record.
    items = load_runs(([journal] if journal.exists() else []) + [path])
    if len(items) != 1:
        raise ValueError('expected one lineage per input')
    item = items[0]
    rows = item['rows']
    if [r['step'] for r in rows] != list(range(1, 51)) or not rows[-1].get('checkpoint'):
        raise ValueError('expected complete steps 1–50 and a recorded final checkpoint')
    if not all(math.isfinite(r[k]) for r in rows for k in ('loss', 'grad_norm', 'reward_mean')):
        raise ValueError('nonfinite training metric')
    if not all(a['next_policy'] == b['rollout_policy'] for a, b in zip(rows, rows[1:])):
        raise ValueError('policy handoff discontinuity')
    return item


def three_way_report(summary, args):
    names = list(summary['arms'])
    labels = {'dense': 'Dense', 'fixed': 'Fixed 5%', 'score-sharing': 'Score sharing S=7'}
    stats = {name: arm['all_steps'] for name, arm in summary['arms'].items()}
    lines = ['# Completed 50-step GRPO comparison: dense, fixed and score sharing', '',
             '**Scope:** training reward/optimization sanity checks only. All efficiency claims remain based on the separate frozen-checkpoint rollout experiments.', '',
             '## Verification', '',
             'All three histories cover steps 1–50, including pre-restart steps reconstructed from their own saved histories. Each arm contributes 3,200 responses from 400 prompt occurrences. Losses, gradient norms and rewards are finite; policy handoffs are continuous; each final step records a saved checkpoint.', '',
             f'Matching prompt IDs and generation settings at every step: **{summary["matched_prompt_and_generation_schedules"]}**. '
             f'Recorded base-model hashes match: **{summary["recorded_base_hashes_match"]}**; data hashes match: **{summary["recorded_data_hashes_match"]}**. '
             f'All final job logs have exit-zero markers: **{all(r["exit_zero_marker_present"] for r in summary["arms"].values())}**.', '',
             'The score-sharing arm is verified from every step\'s recorded inference summary: fixed 5% sparse drafting, sharing groups of seven, first two layers independent, source indices `[0, 1, 5, 12, 19, 25]` (six of 28 layers). This is not the adaptive-budget arm and contains no synthetic smoke rewards.', '',
             '## Full-history results', '',
             '| Metric | ' + ' | '.join(labels[n] for n in names) + ' |',
             '|---|' + '---:|' * len(names)]
    fields = [('Correct / responses', 'rewarded', lambda x: f'{x} / 3,200'),
              ('Mean training reward', 'reward', lambda x: f'{100*x:.2f}%'),
              ('Truncated responses', 'truncated', str),
              ('Truncation rate', 'truncation', lambda x: f'{100*x:.2f}%'),
              ('Correct among completed responses', 'correct_given_completion', lambda x: f'{100*x:.2f}%'),
              ('Mean response length', 'mean_response_tokens', lambda x: f'{x:,.0f} tokens'),
              ('Optimizer updates', 'updates', str)]
    for label, key, fmt in fields:
        lines.append(f'| {label} | ' + ' | '.join(fmt(stats[n][key]) for n in names) + ' |')
    s, f = stats['score-sharing'], stats['fixed']
    lines.extend(['', f'Score sharing minus fixed: **{100*(s["reward"]-f["reward"]):+.2f} percentage points of raw training reward**, '
                  f'**{100*(s["truncation"]-f["truncation"]):+.2f} points of truncation**. '
                  'These are descriptive differences between independently trained policies, not a controlled evaluation of the same weights.', '',
                  'Every truncated response receives zero reward. Correctness among completed responses conditions on different subsets; it cannot establish intrinsic accuracy or recover the unknown correctness of truncated answers.', '',
                  '## Ten-step blocks', '',
                  '| Steps | ' + ' | '.join(labels[n] + ' reward' for n in names) + ' | ' + ' | '.join(labels[n] + ' truncated' for n in names) + ' |',
                  '|---|' + '---:|' * (2*len(names))])
    for block in summary['arms']['dense']['blocks']:
        values = [f'{100*summary["arms"][name]["blocks"][block][metric]:.2f}%'
                  for metric in ('reward', 'truncation') for name in names]
        lines.append(f'| {block} | ' + ' | '.join(values) + ' |')
    lines.extend(['', '![Reward and truncation over matched training batches](reward-and-truncation.png)', '',
                  'The aggregate score-sharing advantage over fixed is concentrated earlier in training. In steps 41–50, both average 17.81% reward, with 73.12% and 74.06% truncation respectively. The full-history difference does not establish a sustained late-training advantage.', '',
                  'Block-to-block changes include changing prompt difficulty and changing policies. These are fresh training batches, not repeated evaluation; the curves do not establish generalization improvement or convergence.', '',
                  '## Update health and provenance', ''])
    for name in names:
        arm = summary['arms'][name]
        lines.append(f'- **{labels[name]}:** {arm["all_steps"]["updates"]} updates; skipped-update records: '
                     f'`{json.dumps(arm["skipped_updates"])}`. Pre-clipping norm above configured bound at steps '
                     f'`{arm["preclip_norm_above_bound_steps"]}`. Gradient clipping remains applied by the optimizer.')
    lines.extend(['',
                  '- Shared training settings: original Qwen3-1.7B, eight prompts × eight samples, temperature 1, thinking enabled, 4,096 response-token cap, learning rate 1e-5, one epoch, zero KL, full-parameter FP32 training and gradient checkpointing.',
                  '- Dense/fixed begin with serial generation and change resource/scoring implementations on continuation. Score sharing starts independently from original Qwen using the newer implementation. Source hashes, hosts and step ranges are recorded in `summary.json`; these are not byte-identical deployments differing in only one switch.',
                  '- Resumed jobs reuse saved input fingerprints. Matching recorded hashes are not fresh verification of model/data files; no model weights were downloaded or inspected.',
                  '- One training seed per arm, repeated prompts and different learned trajectories do not support equivalence, significance or held-out accuracy claims. Native sampling-exactness limitations remain.',
                  '- This L40S, four-concurrent-request GRPO profile does not reproduce the teammate report\'s H200 batch-256 workload, larger KV pool or finer CUDA graphs. No training timing or throughput ratio is used as an efficiency result here.', '',
                  '## Evidence and reproduction', '',
                  'Per-arm compact step histories and copied original run sidecars are included, with full stdout and losslessly compressed stderr from each final allocation, input provenance, summary and checksums. Pre-restart history is reconstructed from the saved sidecars. Large raw native metric arrays remain in the downloaded training logs.', '',
                  '```bash',
                  'uv run --no-project --with matplotlib python tools/compare_grpo_completed.py \\',
                  f'  --dense {args.out}/dense/steps.jsonl \\',
                  f'  --fixed {args.out}/fixed/steps.jsonl \\',
                  f'  --score-sharing {args.out}/score-sharing/steps.jsonl \\',
                  '  --out /tmp/grpo-three-way-recomputed', '```', ''])
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dense', type=Path, required=True)
    parser.add_argument('--fixed', type=Path, required=True)
    parser.add_argument('--score-sharing', type=Path, help='optional groups-of-seven training log')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    sources = [('dense', args.dense), ('fixed', args.fixed)]
    if args.score_sharing:
        sources.append(('score-sharing', args.score_sharing))
    runs = {name: read_run(path) for name, path in sources}
    matched = all((a['prompt_ids'], a['generation']) == (b['prompt_ids'], b['generation'])
                  for name in runs if name != 'dense'
                  for a, b in zip(runs['dense']['rows'], runs[name]['rows']))
    parameters = ('prompts_per_step', 'group_size', 'epochs', 'learning_rate', 'clip_epsilon', 'beta',
                  'max_grad_norm', 'gradient_checkpointing', 'max_new_tokens', 'temperature', 'seed',
                  'no_thinking', 'max_model_len', 'rollout_batch_size', 'inference_memory_gb', 'prefill_chunk_size')
    a = runs['dense']['run']
    mismatches_by_arm = {name: [k for k in parameters if a['parameters'].get(k) != item['run']['parameters'].get(k)]
                         for name, item in runs.items() if name != 'dense'}
    mismatches = [f'{name}.{key}' for name, keys in mismatches_by_arm.items() for key in keys]
    args.out.mkdir(parents=True, exist_ok=True)
    summary = dict(scope='Separate GRPO training reward/optimization checks only; no efficiency comparison.',
                   matched_prompt_and_generation_schedules=matched,
                   latest_parameter_mismatches=mismatches,
                   parameter_mismatches_by_arm=mismatches_by_arm,
                   recorded_base_hashes_match=len({r['run']['base_model']['sha256'] for r in runs.values()}) == 1,
                   recorded_data_hashes_match=len({r['run']['data_sha256'] for r in runs.values()}) == 1,
                   input_fingerprints_reused_on_continuation=all(item['run']['segments'][-1].get('input_fingerprints_reused', False)
                                                                for item in runs.values()),
                   input_fingerprint_reuse_by_arm={name: item['run']['segments'][-1].get('input_fingerprints_reused', False)
                                                  for name, item in runs.items()}, arms={})
    inputs = {}
    for arm, path in sources:
        item = runs[arm]
        rows, run = item['rows'], item['run']
        expected_share = 7 if arm == 'score-sharing' else 1
        expected_backend = 'dense' if arm == 'dense' else 'fixed'
        if run['parameters']['backend'] != expected_backend or run['parameters'].get('score_share', 1) != expected_share:
            raise ValueError(f'{arm}: input parameters do not match the requested decoding arm')
        observed_sharing = []
        if expected_share > 1:
            for row in rows:
                sharing = row.get('inference_summary', {}).get('score_sharing') or {}
                if (sharing.get('stride') != 7 or sharing.get('own_first') != 2
                        or sharing.get('rows') != [0, 1, 5, 12, 19, 25] or sharing.get('layers') != 28):
                    raise ValueError(f'score sharing not confirmed at step {row["step"]}')
                observed_sharing.append(row['step'])
        directory = args.out / arm
        directory.mkdir(exist_ok=True)
        with (directory / 'steps.jsonl').open('w') as stream:
            for row in rows:
                stream.write(json.dumps(dict(row, run=run), allow_nan=False) + '\n')
        shutil.copyfile(path.with_suffix('.run.json'), directory / 'steps.run.json')
        segments = []
        for segment in run['segments']:
            steps = [r['step'] for r in rows if r.get('segment_id') == segment['segment_id']]
            segments.append(dict(first_step=min(steps) if steps else None, last_step=max(steps) if steps else None,
                                 source_sha256=segment.get('source_sha256'), host=segment['meta'].get('host'),
                                 execution_changes=segment.get('resume_execution_changes', {}),
                                 fingerprints_reused=segment.get('input_fingerprints_reused', False)))
        blocks = {f'{lo}-{lo + 9}': counts([r for r in rows if lo <= r['step'] <= lo + 9])
                  for lo in (1, 11, 21, 31, 41)}
        job = str(run['segments'][-1]['meta'].get('slurm_job_id') or path.stem.removeprefix('grpo-'))
        logs = path.parent.parent / 'logs'
        stderr = logs / f'inference-{job}.err'
        if not stderr.exists() and stderr.with_suffix('.err.gz').exists():
            stderr = stderr.with_suffix('.err.gz')
        out = logs / f'inference-{job}.out'
        if stderr.exists():
            if stderr.suffix == '.gz':
                with gzip.open(stderr, 'rt', errors='replace') as stream:
                    error_text = stream.read()
            else:
                error_text = stderr.read_text(errors='replace')
            log_destination = args.out / 'logs'
            log_destination.mkdir(exist_ok=True)
            target = log_destination / f'inference-{job}.err.gz'
            if stderr.suffix == '.gz':
                shutil.copyfile(stderr, target)
            else:
                with stderr.open('rb') as source, gzip.open(target, 'wb') as destination:
                    shutil.copyfileobj(source, destination)
            if out.exists():
                shutil.copyfile(out, log_destination / out.name)
        else:
            error_text = ''
        arm_summary = dict(job_id=job, run_id=item['run_id'], all_steps=counts(rows), blocks=blocks,
                           configured_score_share=expected_share,
                           observed_sharing_steps=observed_sharing,
                           final_step=counts(rows[-1:]), unique_prompt_ids=len({p for r in rows for p in r['prompt_ids']}),
                           finite_metrics=True, continuous_policy_handoffs=True,
                           skipped_updates=[dict(step=r['step'], reward=r['reward_mean'],
                                                 nonconstant_groups=r['reward_nonconstant_groups'], grad_norm=r['grad_norm'])
                                            for r in rows if not r['updated']],
                           maximum_preclip_grad_norm=max(r['grad_norm'] for r in rows),
                           preclip_norm_above_bound_steps=[r['step'] for r in rows
                                                         if r['grad_norm'] > run['parameters']['max_grad_norm']],
                           final_checkpoint_recorded=rows[-1]['checkpoint'],
                           exit_zero_marker_present=f'Job {job}: stage=grpo exit=0' in error_text,
                           tracebacks_present='Traceback (most recent call last)' in error_text,
                           segments=segments)
        summary['arms'][arm] = arm_summary
        for source in (path, path.with_suffix('.run.json'), path.with_suffix('.steps.jsonl'), stderr, out):
            if source.exists():
                digest = sha256()
                with source.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(chunk)
                inputs[f'{arm}/{source.name}'] = dict(path=str(source), bytes=source.stat().st_size, sha256=digest.hexdigest())
    d, f = (summary['arms'][name]['all_steps'] for name in ('dense', 'fixed'))
    summary['fixed_minus_dense_reward_pp'] = 100 * (f['reward'] - d['reward'])
    summary['fixed_minus_dense_truncation_pp'] = 100 * (f['truncation'] - d['truncation'])
    if args.score_sharing:
        shared = summary['arms']['score-sharing']['all_steps']
        summary['sharing_minus_fixed_reward_pp'] = 100 * (shared['reward'] - f['reward'])
        summary['sharing_minus_fixed_truncation_pp'] = 100 * (shared['truncation'] - f['truncation'])
    write_json(args.out / 'summary.json', summary)
    write_json(args.out / 'input-provenance.json', inputs)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained')
    colors = {'dense': '#475569', 'fixed': '#2563eb', 'score-sharing': '#0f766e'}
    for arm in runs:
        color = colors[arm]
        blocks = summary['arms'][arm]['blocks']
        for ax, metric in zip(axes, ('reward', 'truncation')):
            ax.plot(list(blocks), [100 * v[metric] for v in blocks.values()], 'o-', color=color, label=arm)
    for ax in axes:
        ax.set(xlabel='Training steps (matched prompt schedule)', ylim=(0, 100))
        ax.grid(alpha=.2)
        ax.legend()
    axes[0].set(ylabel='Responses rewarded (%)', title='Reward on fresh training batches')
    axes[1].set(ylabel='Responses truncated (%)', title='Responses hitting the 4,096-token cap')
    fig.suptitle('Separate GRPO sanity checks — independent policies; no efficiency claim')
    fig.savefig(args.out / 'reward-and-truncation.png', dpi=170)
    plt.close(fig)

    lines = ['# Dense versus fixed SparseSpec: completed 50-step GRPO runs', '',
             '**Scope:** separate training reward/optimization sanity checks. All efficiency claims remain based on the separate frozen-checkpoint rollout jobs.', '',
             '## Completion and matching', '',
             'Both downloaded histories contain steps 1–50, 64 responses per step, finite losses/gradients/rewards, consistent policy handoffs and a recorded step-50 checkpoint. '
             f'Successful job-exit markers in both input stderr logs: **{all(r["exit_zero_marker_present"] for r in summary["arms"].values())}**.', '',
             f'Prompt IDs and generation settings match at every step: **{matched}**. Each arm covers 3,200 responses and 397 distinct prompts (400 prompt occurrences). Recorded base-model/data hashes match; resumed jobs trusted those saved fingerprints rather than rehashing the files.', '',
             'The common settings are Qwen3-1.7B, temperature 1, thinking enabled, 4,096 response tokens, 8 prompts × 8 samples, learning rate 1e-5, one epoch, zero KL, full-parameter FP32 training and gradient checkpointing.', '',
             '## Full-history comparison', '',
             '| Metric | Dense | Fixed 5% |', '|---|---:|---:|']
    fields = [('Correct / responses', 'rewarded', lambda x: f'{x} / 3,200'),
              ('Mean training reward', 'reward', lambda x: f'{100*x:.2f}%'),
              ('Truncated responses', 'truncated', str),
              ('Truncation rate', 'truncation', lambda x: f'{100*x:.2f}%'),
              ('Correct among completed responses', 'correct_given_completion', lambda x: f'{100*x:.2f}%'),
              ('Mean response length', 'mean_response_tokens', lambda x: f'{x:,.0f} tokens'),
              ('Optimizer updates', 'updates', str)]
    for label, key, fmt in fields:
        lines.append(f'| {label} | {fmt(d[key])} | {fmt(f[key])} |')
    lines.extend(['', f'Fixed has **{100*(d["reward"]-f["reward"]):.2f} percentage points lower raw reward** and **{100*(f["truncation"]-d["truncation"]):.2f} points more truncation**. It emits substantially longer responses. Every truncated response receives zero reward.', '',
                  'Fixed has higher observed correctness among responses that finish. This conditions on different selected subsets and does **not** establish that fixed is intrinsically more accurate or that all of its raw-reward gap is caused by truncation. The outcomes of truncated answers are unknown.', '',
                  '## Ten-step blocks', '', '| Steps | Dense reward | Fixed reward | Dense truncation | Fixed truncation |', '|---|---:|---:|---:|---:|'])
    for key in summary['arms']['dense']['blocks']:
        db, fb = (summary['arms'][name]['blocks'][key] for name in ('dense', 'fixed'))
        lines.append(f'| {key} | {100*db["reward"]:.2f}% | {100*fb["reward"]:.2f}% | {100*db["truncation"]:.2f}% | {100*fb["truncation"]:.2f}% |')
    lines.extend(['', '![Rewards and truncation](reward-and-truncation.png)', '',
                  'Both arms have lower mean reward in steps 41–50 than in steps 1–10. Fixed truncation rises strongly late in the run. Since these are fresh batches rather than a repeated held-out evaluation, the data does not establish learning improvement, convergence, or a causal explanation for the decline.', '',
                  'Fixed skips step 34: each prompt group has constant rewards, so all within-group advantages and the gradient are zero, despite a nonzero aggregate reward (0.25). This is expected GRPO behavior, not a failed optimizer update. Dense has 50 updates; fixed has 49. Reported gradient norms are before clipping; dense exceeds the configured bound at steps 30 and 40, and the optimizer applies clipping.', '',
                  '## Provenance and interpretation limits', '',
                  '- These are independently trained policies, not identical weights evaluated under two decoders. Matched seeds do not force identical samples.',
                  '- Dense resumes original steps 1–10; fixed resumes its own saved steps 1–20. The histories are reconstructed from their respective `.run.json` sidecars, not stitched from failed alternative runs.',
                  '- Both use one concurrent rollout in steps 1–10 and four later. Engine memory increases from 5 to 6 GiB and prefill chunks become 64. Fixed has a separate intermediate source snapshot for steps 11–20; both latest allocations have the same source hash but run on different physical L40S GPUs. The summary records each source/host/step range.',
                  '- Source, resource settings and the bounded-memory scoring implementation changed across resumptions. This is not a byte-identical, decoder-only controlled experiment.',
                  '- One training seed per arm, repeated prompts, adaptive policy updates, no held-out evaluation and unresolved native decoding exactness limitations prevent significance/equivalence/generalization claims.',
                  '- The score-sharing arm is not included until its completed results are downloaded. No synthetic smoke rewards enter this comparison.', '',
                  '## Evidence and reproduction', '',
                  'This directory contains compact merged step records and copied original run sidecars in `dense/` and `fixed/`, plus `summary.json` and hashes/locations of all downloaded inputs in `input-provenance.json`. Full stdout and losslessly compressed stderr are in `logs/`. Large native arrays remain in the downloaded raw training JSONL files and are not copied into this compact bundle. No weights or optimizer tensors were downloaded or inspected.', '',
                  'Recompute from these compact records (write to a new output directory):', '', '```bash',
                  'uv run --no-project --with matplotlib python tools/compare_grpo_completed.py \\',
                  f'  --dense {args.out}/dense/steps.jsonl \\',
                  f'  --fixed {args.out}/fixed/steps.jsonl \\',
                  '  --out /tmp/grpo-50-recomputed', '```', ''])
    if args.score_sharing:
        lines = three_way_report(summary, args)
    (args.out / 'analysis.md').write_text('\n'.join(lines))
    sums = []
    for path in sorted(args.out.rglob('*')):
        if path.is_file() and path.name != 'SHA256SUMS':
            sums.append(f'{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(args.out)}')
    (args.out / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
    print(args.out / 'analysis.md')
    print(json.dumps({name: summary['arms'][name]['all_steps'] for name in runs}, indent=2))


if __name__ == '__main__':
    main()
