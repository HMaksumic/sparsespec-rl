#!/usr/bin/env python3
"""Publish the downloaded experiment evidence without weights or environment files.

Large training JSONL/stderr files are gzip-compressed losslessly, not sampled.
Original rollout archive and readable summaries are retained. Model checkpoints,
the full DAPO dataset, and unavailable server-only traces are never traversed.
"""
import argparse
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil

EXPERIMENT='2026-12-11-l40s'
JOBS={'fixed':32518652,'adaptive':32553380,'dense':32588551}


def checksum(path):
    h=sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def copy_evidence(source,target,compressed=False):
    source,target=Path(source),Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    if compressed:
        h=sha256();size=0
        with source.open('rb') as src,target.open('wb') as dst:
            with gzip.GzipFile(filename='',mode='wb',fileobj=dst,mtime=0,compresslevel=6) as zipped:
                for block in iter(lambda:src.read(1024*1024),b''):
                    h.update(block);size+=len(block);zipped.write(block)
        return dict(kind='lossless-gzip',original_filename=source.name,
                    original_sha256=h.hexdigest(),original_bytes=size)
    shutil.copyfile(source,target)
    return dict(kind='original-copy',original_filename=source.name,
                original_sha256=checksum(source),original_bytes=source.stat().st_size)


def finalize(root,records=None):
    root=Path(root)
    manifest_path=root/'evidence-manifest.json'
    if records is None:
        records=json.loads(manifest_path.read_text()).get('files',{}) if manifest_path.exists() else {}
    files={}
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.name in ('evidence-manifest.json','SHA256SUMS'):
            continue
        key=p.relative_to(root).as_posix()
        if p.suffix in ('.safetensors','.pt','.pth','.bin','.ckpt') or any(x in ('.git','.env','models','third_party') for x in p.relative_to(root).parts):
            raise ValueError(f'model/environment artifact is not publishable evidence: {key}')
        if p.stat().st_size>=90*1024*1024:
            raise ValueError(f'artifact exceeds the 90 MiB publication ceiling: {key}')
        files[key]={**records.get(key,dict(kind='derived')), 'sha256':checksum(p),'bytes':p.stat().st_size}
    manifest=dict(experiment=EXPERIMENT,format_version=1,
        scope='Separate GRPO reward checks and frozen-checkpoint rollout efficiency; no end-to-end GRPO speedup claim.',
        validity='Base rollout results preliminary; reloaded fixed-step10 rollout measurements quarantined pending loader validation.',
        unavailable=['Model/optimizer checkpoints intentionally excluded.','Full DAPO corpus not redistributed.',
                     'Full per-cell native iteration traces remain on the server; downloaded aggregates and controls retained.'],files=files)
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    paths=[p for p in sorted(root.rglob('*')) if p.is_file() and p.name!='SHA256SUMS']
    (root/'SHA256SUMS').write_text(''.join(f'{checksum(p)}  {p.relative_to(root).as_posix()}\n' for p in paths))
    return manifest


def export(downloads,root):
    downloads,root=Path(downloads),Path(root)
    combined=downloads/'sparsespec-results-20261211'
    records={};reward_rows=[];schedules=[]
    from sparsespec_rl.grpo.metrics import compact_record
    for arm,job in JOBS.items():
        src=combined/'training' if arm=='dense' else downloads/f'sparsespec-{job}'
        logs=combined/'logs' if arm=='dense' else src
        dst=root/'training'/arm
        for name,compressed in [(f'grpo-{job}.jsonl',True),(f'grpo-{job}.run.json',False)]:
            target=dst/(name+('.gz' if compressed else ''))
            records[target.relative_to(root).as_posix()]=copy_evidence(src/name,target,compressed)
        for suffix in ('out','err'):
            name=f'inference-{job}.{suffix}';compressed=suffix=='err'
            target=dst/(name+('.gz' if compressed else ''))
            records[target.relative_to(root).as_posix()]=copy_evidence(logs/name,target,compressed)
        compact=[]
        with (src/f'grpo-{job}.jsonl').open() as stream,(dst/'steps.jsonl').open('w') as out:
            for line in stream:
                row=json.loads(line)
                simple=compact_record(row)
                compact.append(simple)
                out.write(json.dumps(simple,allow_nan=False)+'\n')
        schedules.append([(r['prompt_ids'],r['generation']) for r in compact[:10]])
        meta=json.loads((src/f'grpo-{job}.run.json').read_text())['run']
        if arm=='adaptive':
            calibration=Path(__file__).resolve().parents[1]/'results/calibration/window_model_paper.json'
            if checksum(calibration)!=meta['controller_sha256']:
                raise ValueError('adaptive training calibration does not match recorded hash')
            target=dst/'controller-calibration.json'
            records[target.relative_to(root).as_posix()]=copy_evidence(calibration,target)
        for scope,rows in [('common-first10',compact[:10]),('full-recorded-run',compact)]:
            n=sum(r['completions'] for r in rows)
            correct=sum(r['reward_mean']*r['completions'] for r in rows)
            trunc=sum(r['truncated'] for r in rows)
            reward_rows.append(dict(arm=arm,job_id=job,scope=scope,steps=len(rows),
                updates=sum(bool(r['updated']) for r in rows),responses=n,rewarded=round(correct),
                mean_reward=correct/n,truncated=trunc,truncation_fraction=trunc/n,
                correct_given_completion=correct/(n-trunc),
                finite=all(math.isfinite(r[k]) for r in rows for k in ('loss','grad_norm','reward_mean')),
                policy_chain_valid=all(compact[i]['rollout_policy']==compact[i-1]['next_policy'] for i in range(1,len(compact))),
                source_sha256=meta['segments'][0]['source_sha256']))
    if not schedules[0]==schedules[1]==schedules[2]:
        raise ValueError('first-ten-step schedules do not match')
    with (root/'training/reward-checks.csv').open('w') as out:
        writer=csv.DictWriter(out,fieldnames=list(reward_rows[0]));writer.writeheader();writer.writerows(reward_rows)
    for source in sorted((combined/'rollouts').iterdir()):
        if not source.is_file():
            continue
        target=root/'rollouts'/source.name
        compressed=source.name=='cell-metrics.json'
        if compressed:
            target=target.with_suffix(target.suffix+'.gz')
        records[target.relative_to(root).as_posix()]=copy_evidence(source,target,compressed)
    for suffix in ('out','err'):
        source=combined/'logs'/f'inference-32587405.{suffix}'
        target=root/'rollouts'/source.name
        records[target.relative_to(root).as_posix()]=copy_evidence(source,target)
    summary=json.loads((root/'rollouts/summary.json').read_text())
    comparisons=[]
    for item in summary['comparisons']:
        comparisons.append(dict(checkpoint=item['checkpoint'],workload=item['workload'],comparison=item['comparison'],
            validity='preliminary-base' if item['checkpoint']=='base' else 'quarantined-checkpoint-loader',
            throughput_ratio=item['throughput']['ratio'],throughput_low=item['throughput']['low'],
            throughput_high=item['throughput']['high'],paired_repetitions=item['throughput']['pairs'],
            elapsed_time_ratio=item['rollout_time']['ratio'],elapsed_time_low=item['rollout_time']['low'],
            elapsed_time_high=item['rollout_time']['high']))
    with (root/'rollouts/paired-speedups.csv').open('w') as out:
        writer=csv.DictWriter(out,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    (root/'validity.json').write_text(json.dumps(dict(
        grpo='Reward/optimization sanity checks only; no efficiency or reward-equivalence claim.',
        base_rollouts='Preliminary efficiency evidence; numerical and distributional-exactness caveats remain.',
        fixed_step10_rollouts='Quarantined: malformed text, zero rewards and acceptance collapse; native checkpoint normalization path needs validation.',
        completion='73/73 cells completed; passed=true is not scientific validation.'),indent=2)+'\n')
    poster=Path(__file__).resolve().parents[1]/'results/reports/fixed-32518652/poster-comparison-evidence.json'
    if poster.exists():
        target=root/'context/poster-controller-v2-evidence.json'
        records[target.relative_to(root).as_posix()]=copy_evidence(poster,target)
    return finalize(root,records)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--downloads',type=Path,default=Path.home()/'Downloads')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--finalize-only',action='store_true')
    args=parser.parse_args(argv)
    if args.finalize_only:
        result=finalize(args.out)
    else:
        result=export(args.downloads,args.out)
    print(f'{len(result["files"])} files; {sum(f["bytes"] for f in result["files"].values())/2**20:.2f} MiB')


if __name__=='__main__':
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    main()
