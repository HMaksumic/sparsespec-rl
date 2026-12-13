"""Training identities, environment provenance, and checkpoint-chain metadata."""

from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

from ..results import run_metadata


def file_digest(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def files_digest(root, files):
    digest = sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(root)).encode() + b'\0')
        digest.update(file_digest(path).encode() + b'\0')
    return digest.hexdigest()


def model_identity(model):
    path = Path(model)
    if not path.is_dir():
        return dict(path=str(model), sha256=None)
    files = [p for p in path.iterdir() if p.is_file() and
             (p.suffix in ('.safetensors', '.bin') or p.name.endswith('.json') or p.name == 'tokenizer.model')]
    return dict(path=str(path.resolve()), sha256=files_digest(path, files) if files else None)


def source_identity():
    root = Path(__file__).resolve().parents[3]
    files = [p for folder in ('src', 'scripts', 'slurm', 'patches')
             for p in (root / folder).rglob('*') if p.is_file() and
             p.suffix in ('.py', '.sh', '.sbatch', '.patch', '.lock')]
    files += [p for p in root.glob('requirements*.txt') if p.is_file()]
    files += [root / 'pyproject.toml']
    return files_digest(root, files)


def training_provenance(args, *, base_model, data_sha256, checkpoint, model):
    parameters = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    packages = {}
    for name in ('torch', 'transformers', 'vllm', 'numpy', 'flashinfer-python'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    import torch

    previous = checkpoint['run'] if checkpoint else {}
    meta = run_metadata(seed=args.seed, checkpoint_id=base_model['sha256'] or str(args.model), config=parameters)
    segment = dict(segment_id=uuid4().hex, meta=meta, source_sha256=source_identity(),
                   packages=packages, cuda=torch.version.cuda,
                   device=str(model.device), resumed_from=str(args.resume) if args.resume else None)
    trusted = bool(getattr(args, 'trust_resume', False))
    segment['input_fingerprints_reused'] = trusted
    segment['resume_execution_changes'] = checkpoint.get('resume_execution_changes', {}) if checkpoint else {}
    return dict(parameters=parameters, data_sha256=data_sha256, base_model=base_model,
                controller_sha256=(checkpoint['config'].get('controller_sha256') if trusted
                                   else file_digest(args.controller_model) if args.controller_model else None),
                resolved_model_revision=getattr(model.config, '_commit_hash', None),
                run_id=previous.get('run_id', uuid4().hex), segment_id=segment['segment_id'],
                label=args.run_name or previous.get('label', args.out.stem),
                resumed_from=segment['resumed_from'], segments=[*previous.get('segments', []), segment])
