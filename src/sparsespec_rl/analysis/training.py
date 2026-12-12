"""Single-run training comparisons, including resumed segments and provenance."""

import csv
from html import escape
import io
import json
from pathlib import Path
from statistics import mean

from ..grpo.metrics import compact_record


TIMES = ('rollout_seconds', 'reward_seconds', 'scoring_seconds',
         'optimization_seconds', 'sync_seconds', 'checkpoint_seconds')
MATCH_SETTINGS = ('prompts_per_step', 'group_size', 'epochs', 'learning_rate',
                  'clip_epsilon', 'beta', 'max_grad_norm', 'gradient_checkpointing',
                  'max_new_tokens', 'temperature', 'seed', 'no_thinking', 'max_model_len',
                  'checkpoint_every', 'rollout_batch_size')


def load_runs(paths):
    """Merge logs sharing a run ID; checkpoint history fills earlier segments."""
    runs = {}
    for path in map(Path, paths):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows:
            raise ValueError(f'empty training log: {path}')
        run = rows[-1]['run']
        run_id = run.get('run_id', str(path.resolve()))
        target = runs.setdefault(run_id, dict(run=run, paths=[], rows={}))
        if len(run.get('segments', [])) >= len(target['run'].get('segments', [])):
            target['run'] = run
        target['paths'].append(str(path))
        sidecar = path.with_suffix('.run.json')
        if path.name.endswith('.steps.jsonl'):
            sidecar = path.with_name(path.name.removesuffix('.steps.jsonl') + '.run.json')
        prior = json.loads(sidecar.read_text()).get('prior_history', []) if sidecar.exists() else []
        for row in [*prior, *rows]:
            step = row['step']
            existing = target['rows'].get(step)
            if existing:
                for key in ('generation', 'prompt_ids', 'loss', 'reward_mean', 'committed_tokens', 'next_policy'):
                    if existing.get(key) != row.get(key):
                        raise ValueError(f'conflicting step {step} for run {run_id}: {key}')
            target['rows'][step] = compact_record(row)
    result = []
    for run_id, item in runs.items():
        item['run_id'] = run_id
        item['rows'] = [item['rows'][step] for step in sorted(item['rows'])]
        item['label'] = item['run'].get('label', Path(item['paths'][0]).stem)
        result.append(item)
    labels = [item['label'] for item in result]
    if len(set(labels)) != len(labels):
        raise ValueError('run names must be unique; use --run-name when launching each comparison arm')
    return result


def summarize(item):
    rows, run = item['rows'], item['run']
    times = {key: sum(row.get(key, 0.0) for row in rows) for key in TIMES}
    tokens = sum(row['committed_tokens'] for row in rows)
    wall = rows[-1]['wall_seconds']
    step_time = sum(row['step_seconds'] for row in rows)
    inference = [row.get('inference_summary', {}) for row in rows]
    drafted = sum(r.get('drafted_tokens', 0) for r in inference)
    accepted = sum(r.get('accepted_tokens', 0) for r in inference)
    verified = sum(r.get('verified_requests', 0) for r in inference)
    sampler_committed = sum(r.get('sampler_committed_tokens', 0) for r in inference)
    budget_iterations = {}
    for metrics in inference:
        for budget, count in metrics.get('budget_iterations', {}).items():
            budget_iterations[budget] = budget_iterations.get(budget, 0) + count
    kl = [row['kl'] for row in rows if row.get('kl') is not None]
    last_segment = run.get('segments', [{}])[-1]
    def peak(values):
        return max((v for v in values if v is not None), default=None)
    return dict(label=item['label'], run_id=item['run_id'], backend=run['parameters']['backend'],
                score_share=run['parameters'].get('score_share', 1),
                score_share_own_first=run['parameters'].get('score_share_own_first', 2),
                seed=run['parameters'].get('seed'), data_sha256=run.get('data_sha256'),
                base_model_sha256=run.get('base_model', {}).get('sha256'),
                controller_sha256=run.get('controller_sha256'),
                git_commit=last_segment.get('meta', {}).get('git', {}).get('commit'),
                gpu_type=last_segment.get('meta', {}).get('gpu_type'),
                source_sha256=last_segment.get('source_sha256'),
                steps=len(rows), first_step=rows[0]['step'], last_step=rows[-1]['step'],
                complete_history=[r['step'] for r in rows] == list(range(1, rows[-1]['step'] + 1)),
                updates=sum(bool(r['updated']) for r in rows), committed_tokens=tokens,
                wall_seconds=wall, step_seconds=step_time, **times,
                other_seconds=max(0.0, wall - sum(times.values())),
                output_tok_s=tokens / wall if wall else None,
                rollout_tok_s=tokens / times['rollout_seconds'] if times['rollout_seconds'] else None,
                reward_mean=mean(r['reward_mean'] for r in rows), final_reward=rows[-1]['reward_mean'],
                kl_mean=mean(kl) if kl else None, final_loss=rows[-1]['loss'],
                truncated=sum(r['truncated'] for r in rows),
                acceptance_rate=accepted / drafted if drafted else None,
                sampler_tau=sampler_committed / verified if verified else None,
                budget_iterations=budget_iterations,
                controller_hook_seconds=sum(r.get('controller_hook_seconds') or 0 for r in inference),
                peak_training_process_gpu_bytes=peak(r.get('peak_training_process_gpu_bytes') for r in rows),
                peak_engine_gpu_bytes=peak(r.get('peak_engine_gpu_bytes') for r in inference),
                paths=item['paths'], provenance=run)


def mismatch_reasons(baseline, item):
    a, b = baseline['run'], item['run']
    reasons = []
    if not a.get('data_sha256') or a.get('data_sha256') != b.get('data_sha256'):
        reasons.append('dataset hashes differ or are unavailable')
    if (not a.get('base_model', {}).get('sha256') or
            a.get('base_model', {}).get('sha256') != b.get('base_model', {}).get('sha256')):
        reasons.append('base checkpoint hashes differ or are unavailable')
    for key in MATCH_SETTINGS:
        if a['parameters'].get(key) != b['parameters'].get(key):
            reasons.append(f'{key} differs')
    if [r['step'] for r in baseline['rows']] != [r['step'] for r in item['rows']]:
        reasons.append('completed steps differ')
    for run in (baseline, item):
        if [r['step'] for r in run['rows']] != list(range(1, run['rows'][-1]['step'] + 1)):
            reasons.append(f"{run['label']} has incomplete step history")
    if ([(r.get('prompt_ids'), r.get('generation')) for r in baseline['rows']] !=
            [(r.get('prompt_ids'), r.get('generation')) for r in item['rows']]):
        reasons.append('prompt or generation-seed schedules differ')
    def environments(run):
        return {(s.get('source_sha256'), s.get('meta', {}).get('gpu_type'),
                 json.dumps(s.get('packages'), sort_keys=True), s.get('device'))
                for s in run.get('segments', [])}
    if not environments(a) or environments(a) != environments(b):
        reasons.append('source, packages, device or GPU provenance differs or is unavailable')
    elif len(environments(a)) > 1:
        reasons.append('execution environment changed across resumed segments')
    if a['parameters'].get('backend') in ('dense', 'fixed', 'adaptive') and b['parameters'].get('backend') in ('dense', 'fixed', 'adaptive'):
        for key in ('draft_length', 'min_budget', 'controller_window', 'inference_memory_gb', 'max_model_len'):
            if a['parameters'].get(key) != b['parameters'].get(key):
                reasons.append(f'{key} differs')
    return list(dict.fromkeys(reasons))


def build_comparison(runs, baseline=None):
    if baseline is None:
        baseline = next((r['label'] for backend in ('vllm', 'dense', 'hf')
                         for r in runs if r['run']['parameters']['backend'] == backend), None)
    reference = next((r for r in runs if r['label'] == baseline), None)
    if baseline is not None and reference is None:
        raise ValueError(f'unknown baseline label: {baseline}')
    summaries = [summarize(r) for r in runs]
    reference_summary = next((s for s in summaries if s['label'] == baseline), None)
    for item, summary in zip(runs, summaries, strict=True):
        reasons = mismatch_reasons(reference, item) if reference else ['no dense baseline selected']
        summary['comparison_issues'] = reasons
        summary['wall_speedup'] = (reference_summary['wall_seconds'] / summary['wall_seconds']
                                   if not reasons and summary['wall_seconds'] > 0 else None)
        summary['step_speedup'] = (reference_summary['step_seconds'] / summary['step_seconds']
                                   if not reasons and summary['step_seconds'] > 0 else None)
    return dict(baseline=baseline, scope='Single observed run per arm; no statistical significance claim.',
                timing_scope='Training loop plus logging/checkpoints; excludes model/engine startup and queue downtime.',
                runs=summaries)


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def plot_runs(runs, summaries, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 2, figsize=(12, 11), layout='constrained')
    has_kl = False
    for item in runs:
        rows, label = item['rows'], item['label']
        steps = [r['step'] for r in rows]
        axes[0, 0].plot(steps, [r['reward_mean'] for r in rows], label=label)
        axes[0, 1].plot([r['wall_seconds'] / 60 for r in rows], [r['reward_mean'] for r in rows], label=label)
        axes[1, 0].plot(steps, [r['committed_tokens'] / r['step_seconds'] for r in rows], label=label)
        axes[1, 1].plot(steps, [r['step_seconds'] for r in rows], label=label)
        kl_rows = [r for r in rows if r.get('kl') is not None]
        if kl_rows:
            has_kl = True
            axes[2, 0].plot([r['step'] for r in kl_rows], [r['kl'] for r in kl_rows], label=label)
    names = [s['label'] for s in summaries]
    bottom = [0.0] * len(names)
    for key in (*TIMES, 'other_seconds'):
        values = [s[key] / 60 for s in summaries]
        axes[2, 1].bar(names, values, bottom=bottom, label=key.removesuffix('_seconds'))
        bottom = [a + b for a, b in zip(bottom, values, strict=True)]
    for ax, title, xlabel, ylabel in (
        (axes[0, 0], 'Training reward by step', 'Step', 'Mean reward'),
        (axes[0, 1], 'Training reward by elapsed time', 'Training minutes', 'Mean reward'),
        (axes[1, 0], 'Training throughput (includes scoring and optimization)', 'Step', 'Committed tokens / second'),
        (axes[1, 1], 'Training step duration', 'Step', 'Seconds'),
        (axes[2, 0], 'Reference KL', 'Step', 'Mean KL'),
        (axes[2, 1], 'Cumulative training time', 'Run', 'Minutes')):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.2)
        if ax.lines or ax.containers:
            ax.legend(fontsize=8)
    if not has_kl:
        axes[2, 0].text(0.5, 0.5, 'KL not recorded (beta=0)', ha='center', va='center', transform=axes[2, 0].transAxes)
    figure.savefig(destination / 'training-curves.png', dpi=160)
    svg = io.StringIO()
    figure.savefig(svg, format='svg')
    plt.close(figure)
    return svg.getvalue()[svg.getvalue().find('<svg'):]


def write_report(runs, out, *, baseline=None):
    out = Path(out)
    comparison = build_comparison(runs, baseline)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'summary.json').write_text(json.dumps(comparison, indent=2, allow_nan=False) + '\n')
    flat = [{k: v for k, v in summary.items() if k != 'provenance'} for summary in comparison['runs']]
    write_csv(out / 'comparison.csv', flat)
    write_csv(out / 'steps.csv', [{**row, 'label': item['label'], 'run_id': item['run_id']}
                                 for item in runs for row in item['rows']])
    svg = plot_runs(runs, comparison['runs'], out)
    columns = ('label', 'backend', 'steps', 'wall_seconds', 'output_tok_s', 'rollout_tok_s', 'wall_speedup', 'final_reward')
    def cell(value):
        return escape(f'{value:.3f}' if isinstance(value, float) else str(value) if value is not None else 'unavailable')
    table = '<table><tr>' + ''.join(f'<th>{escape(c)}</th>' for c in columns) + '</tr>'
    table += ''.join('<tr>' + ''.join(f'<td>{cell(s[c])}</td>' for c in columns) + '</tr>' for s in comparison['runs']) + '</table>'
    issues = ''.join(f"<li>{escape(s['label'])}: {escape('; '.join(s['comparison_issues']))}</li>"
                     for s in comparison['runs'] if s['comparison_issues'])
    provenance = ''.join(f"<details><summary>{escape(s['label'])} provenance</summary><pre>"
                         f"{escape(json.dumps(s['provenance'], indent=2))}</pre></details>" for s in comparison['runs'])
    html = ('<!doctype html><html><meta charset="utf-8"><title>GRPO training comparison</title>'
            '<style>body{font:15px system-ui;max-width:1200px;margin:32px auto;padding:0 20px}'
            'table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}svg{width:100%;height:auto}'
            'pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>GRPO training comparison</h1>'
            f"<p>{escape(comparison['scope'])}</p><p>{escape(comparison['timing_scope'])}</p>"
            f"<p>Baseline: {escape(str(comparison['baseline']))}. Speedups are withheld when recorded comparison settings differ.</p>"
            f'{table}<ul>{issues}</ul>{svg}<h2>Provenance</h2>{provenance}'
            '<p>GPU peaks for the training process and engine are reported separately in CSV/JSON; '
            'they may overlap and must not be added. Acceptance and tau describe raw sampler work; '
            'committed throughput uses visible returned tokens. Controller hook time is already included in rollout time.</p></html>')
    (out / 'report.html').write_text(html)
    return comparison
