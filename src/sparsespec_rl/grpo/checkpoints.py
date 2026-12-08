"""Atomic, between-batch training checkpoints with reproducible continuation."""

import json
from pathlib import Path
import random
import shutil
import tempfile
from time import perf_counter

import torch


# Output locations and run length may change when continuing the same experiment.
RESUME_OVERRIDES = {'out', 'export', 'resume', 'steps', 'checkpoint_dir',
                    'checkpoint_every', 'profile_dir'}


def training_config(args):
    return {key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items() if key not in RESUME_OVERRIDES}


def random_states(rng):
    states = dict(sampler=rng.getstate(), python=random.getstate(), cpu=torch.get_rng_state(),
                  cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    try:
        import numpy as np

        name, keys, position, gaussian, cached = np.random.get_state()
        states['numpy'] = (name, keys.tolist(), position, gaussian, cached)
    except ImportError:
        pass
    return states


def restore_random_states(states, rng):
    rng.setstate(states['sampler'])
    random.setstate(states['python'])
    torch.set_rng_state(states['cpu'])
    if states['cuda']:
        if not torch.cuda.is_available() or len(states['cuda']) != torch.cuda.device_count():
            raise ValueError('resume requires the checkpoint CUDA device count')
        torch.cuda.set_rng_state_all(states['cuda'])
    if 'numpy' in states:
        import numpy as np

        name, keys, position, gaussian, cached = states['numpy']
        np.random.set_state((name, np.array(keys, dtype=np.uint32), position, gaussian, cached))


def compact_record(row):
    """Keep training curves across resumes without duplicating per-window traces."""
    return {key: value for key, value in row.items()
            if key not in ('run', 'budget_decisions', 'inference_metrics')}


def save_checkpoint(root, *, model, tokenizer, optimizer, rng, step, policy_version,
                    config, data_sha256, run, history, wall_seconds):
    start = perf_counter()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f'step-{step:06d}'
    if destination.exists():
        raise FileExistsError(f'checkpoint already exists: {destination}')
    staging = Path(tempfile.mkdtemp(prefix='.incomplete-', dir=root))
    try:
        model.save_pretrained(staging / 'model', safe_serialization=True)
        tokenizer.save_pretrained(staging / 'model')
        torch.save(dict(format_version=1, step=step, policy_version=policy_version,
                        optimizer=optimizer.state_dict(), random_states=random_states(rng),
                        config=config, data_sha256=data_sha256, run=run, history=history),
                   staging / 'trainer.pt')
        duration = perf_counter() - start
        manifest = dict(format_version=1, step=step, policy_version=policy_version,
                        wall_seconds=wall_seconds + duration, checkpoint_seconds=duration)
        (staging / 'checkpoint.json').write_text(json.dumps(manifest, indent=2) + '\n')
        staging.rename(destination)
        return destination, manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def load_checkpoint(path, *, config, data_sha256):
    path = Path(path)
    manifest = json.loads((path / 'checkpoint.json').read_text())
    state = torch.load(path / 'trainer.pt', map_location='cpu', weights_only=True)
    if (manifest.get('format_version') != 1 or state.get('format_version') != 1
            or manifest['step'] != state['step'] or manifest['policy_version'] != state['policy_version']):
        raise ValueError('incompatible or incomplete training checkpoint')
    if state['data_sha256'] != data_sha256:
        raise ValueError('resume dataset contents differ from the checkpoint')
    changed = sorted(key for key in config.keys() | state['config'].keys()
                     if config.get(key) != state['config'].get(key))
    if changed:
        raise ValueError(f'resume training settings differ: {", ".join(changed)}')
    state.update(manifest)
    if state['history']:
        state['history'][-1].update(wall_seconds=manifest['wall_seconds'],
                                   checkpoint_seconds=manifest['checkpoint_seconds'])
    return state
