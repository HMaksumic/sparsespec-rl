#!/usr/bin/env python3
"""Repair the pinned native size lookup for local Qwen3-1.7B checkpoints.

The native engine uses a model-name suffix to estimate weight memory. Its
original named-model branches are preserved byte-for-byte; only the unsupported
name branch gains a strict architecture fallback with the SAME 1.7e9 estimate.
This changes checkpoint loading, not kernels, sampling, budgets or measurements.
No model weights are read or copied, and no CUDA module is imported.

Keep this maintenance utility outside the measurement sources: existing base
cells remain valid. The repair's before/after hashes and utility hash are written
to an explicit audit sidecar that the existing metrics archiver includes.
"""
import argparse
import ast
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

REVISION='5c9616c9af109ecec0fdf193221d3f5be6f05922'
MARKER='# SSRL: local Qwen3-1.7B checkpoint size fallback v1'
FIELDS=('vocab_size','hidden_size','intermediate_size','num_hidden_layers',
        'num_attention_heads','num_key_value_heads','head_dim','tie_word_embeddings','attention_bias')
SHAPE=(151936,2048,6144,28,16,8,128,True,False)


def native_class(text):
    tree=ast.parse(text)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ModelArgs')
    module=ModuleType('_ssrl_native_model_args_check')
    module.dataclass=dataclass
    sys.modules[module.__name__]=module
    exec(compile(ast.Module(body=[cls],type_ignores=[]),'<native ModelArgs CPU check>','exec'),module.__dict__)
    return module.ModelArgs


def method(text):
    cls=next(n for n in ast.parse(text).body if isinstance(n,ast.ClassDef) and n.name=='ModelArgs')
    return next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='element_size')


def patch_text(current, pristine):
    if MARKER in current:
        return current
    target=method(current)
    if ast.dump(target,include_attributes=False)!=ast.dump(method(pristine),include_attributes=False):
        raise ValueError('element_size has custom edits; refusing to overwrite them')
    last=list(ast.walk(target))
    raises=[n for n in last if isinstance(n,ast.Raise)]
    if len(raises)!=1 or 'Unsupported' not in ast.unparse(raises[0]):
        raise ValueError('unsupported-name guard differs from pinned source')
    index=raises[0].lineno-1
    lines=current.splitlines(keepends=True)
    indent=lines[index][:len(lines[index])-len(lines[index].lstrip())]
    names=', '.join('self.'+key for key in FIELDS)
    block=[MARKER,f'if ({names}) == {SHAPE!r}:','    return 1.7 * 1e9']
    lines[index:index]=[indent+line+'\n' for line in block]
    result=''.join(lines)
    ast.parse(result)
    return result


def verify(before, after, checkpoint):
    original=native_class(before)
    repaired=native_class(after)
    kwargs=dict(zip(FIELDS,SHAPE))
    # All pre-existing model-name branches retain their estimates.
    for suffix in ('1.7B','4B','7B','8B','14B','32B'):
        name='Qwen3-'+suffix
        if original(model_name=name,**kwargs).element_size()!=repaired(model_name=name,**kwargs).element_size():
            raise ValueError('repair changed a pre-existing size estimate')
    config=json.loads((checkpoint/'config.json').read_text())
    if config.get('model_type')!='qwen3' or tuple(config.get(k) for k in FIELDS)!=SHAPE:
        raise ValueError('checkpoint is not the matching Qwen3-1.7B architecture')
    instance=repaired._from_hf_config_dict(config)
    instance.model_name=str(checkpoint.resolve())
    size=instance.element_size()
    if size!=1.7e9:
        raise ValueError('local checkpoint did not retain the original 1.7B memory estimate')
    for changes in ({'hidden_size':1024},{'tie_word_embeddings':False},{'vocab_size':32000}):
        try:
            repaired(model_name='/unknown/model',**(kwargs|changes)).element_size()
        except ValueError:
            continue
        raise ValueError('architecture fallback accepted a different model')
    return size


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True,help='HF model directory, not trainer checkpoint parent')
    parser.add_argument('--results',type=Path,required=True,help='existing resumable rollout output directory')
    args=parser.parse_args(argv)
    revision=subprocess.check_output(['git','-C',str(args.native),'rev-parse','HEAD'],text=True).strip()
    if revision!=REVISION:
        parser.error('native checkout is not the pinned SparseSpec revision')
    target=args.native/'serve/model/config.py'
    pristine=subprocess.check_output(['git','-C',str(args.native),'show',f'{REVISION}:serve/model/config.py'],text=True)
    current=target.read_text()
    proposed=patch_text(current,pristine)
    size=verify(pristine,proposed,args.checkpoint)
    if not (args.results/'manifest.json').is_file():
        parser.error('--results must contain the existing rollout manifest')
    audit=args.results/'calibration-checkpoint-loader-repair.json'
    record=dict(kind='native_checkpoint_loader_repair',native_revision=revision,
                scope='Unsupported-name size estimate only; named-model estimates and measurement sources unchanged.',
                model_path=str(args.checkpoint.resolve()),architecture=dict(zip(FIELDS,SHAPE)),
                element_size=size,before_sha256=sha256(current.encode()).hexdigest(),
                after_sha256=sha256(proposed.encode()).hexdigest(),
                utility_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    if proposed!=current:
        backup=target.with_name('config.py.ssrl-before-checkpoint-path-fix')
        if backup.exists() and backup.read_text()!=current:
            parser.error('existing backup differs; refusing to overwrite it')
        if not backup.exists():
            backup.write_text(current)
        temporary=target.with_name('config.py.ssrl-tmp')
        temporary.write_text(proposed)
        temporary.replace(target)
        audit.write_text(json.dumps(record,indent=2)+'\n')
        print('Applied native local-checkpoint size fallback.')
    else:
        if not audit.exists():
            audit.write_text(json.dumps(record,indent=2)+'\n')
        print('Native local-checkpoint size fallback already applied.')
    print(f'CPU checked: {args.checkpoint} -> {size:g} elements; original named-model estimates unchanged.')
    print(f'Audit record: {audit}')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
