#!/usr/bin/env python3
"""Curated figures: GRPO rewards only; efficiency from base rollout cells only."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    args=parser.parse_args();root=args.evidence
    out=root/'figures';out.mkdir(exist_ok=True)
    colors={'dense':'#64748b','fixed':'#2563eb','adaptive':'#ea580c'}
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    for arm,color in colors.items():
        rows=[json.loads(line) for line in (root/'training'/arm/'steps.jsonl').read_text().splitlines()][:10]
        x=[r['step'] for r in rows]
        axes[0].plot(x,[100*r['reward_mean'] for r in rows],'o-',label=arm,color=color)
        axes[1].plot(x,[100*r['truncated']/r['completions'] for r in rows],'o-',label=arm,color=color)
    for ax in axes:
        ax.set(xlabel='Training step',ylim=(0,100));ax.grid(alpha=.2);ax.legend()
    axes[0].set(title='Training reward on fresh batches',ylabel='Responses rewarded (%)')
    axes[1].set(title='Responses hitting the 4K cap',ylabel='Truncated responses (%)')
    fig.suptitle('Separate GRPO sanity checks — no efficiency comparison')
    fig.savefig(out/'grpo-reward-checks.png',dpi=170);plt.close(fig)
    with gzip.open(root/'rollouts/cell-metrics.json.gz','rt') as stream:
        cells=json.load(stream)
    # Trained-checkpoint observations are quarantined, not plotted as valid efficiency.
    cells=[r for r in cells if r['checkpoint_label']=='base' and r.get('rep') is not None]
    summary=json.loads((root/'rollouts/summary.json').read_text())
    comparisons=[r for r in summary['comparisons'] if r['checkpoint']=='base']
    workloads=['natural','context-2048','context-8192']
    labels=['Natural DAPO','2K continuation','8K continuation']
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for a,(arm,color) in enumerate(colors.items()):
        values=[mean(r['output_tok_s'] for r in cells if r['arm']==arm and r['workload']==w) for w in workloads]
        axes[0].bar([i+(a-1)*.25 for i in range(3)],values,width=.25,label=arm,color=color)
    axes[0].set_xticks(range(3),labels);axes[0].set(ylabel='Output tokens / engine second',title='Warm native engine; prefill included');axes[0].legend()
    for j,comparison in enumerate(['fixed/dense','adaptive/dense','adaptive/fixed']):
        rows=[next(r for r in comparisons if r['workload']==w and r['comparison']==comparison)['throughput'] for w in workloads]
        x=[i+(j-1)*.18 for i in range(3)]
        axes[1].errorbar(x,[r['ratio'] for r in rows],
            yerr=[[r['ratio']-r['low'] for r in rows],[r['high']-r['ratio'] for r in rows]],
            fmt='o',capsize=4,label=comparison)
    axes[1].axhline(1,color='gray',linestyle='--');axes[1].set_xticks(range(3),labels)
    axes[1].set(ylabel='Throughput ratio',title='Paired geometric ratios; 95% log-t intervals');axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Separate frozen base-Qwen rollout efficiency — one L40S, three paired repeats')
    fig.savefig(out/'base-rollout-efficiency.png',dpi=170);plt.close(fig)
    print(out)


if __name__=='__main__':
    main()
