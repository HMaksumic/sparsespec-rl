"""Atomic, between-batch training checkpoints with reproducible continuation."""

import json
from pathlib import Path
import random
import re
import shutil
import tempfile
from time import perf_counter

import torch

from .metrics import compact_record


# Output locations and run length may change when continuing the same experiment.
RESUME_OVERRIDES = {'out', 'export', 'resume', 'steps', 'checkpoint_dir',
                    'checkpoint_every', 'profile_dir', 'run_name', 'preflight_only',
                    'verify_training_memory', 'trust_resume', 'checkpoint_keep'}

# Resource/scheduling settings do not invalidate model or optimizer state.
# Keep them in saved configs/provenance, but tolerate changes (including legacy
# checkpoints saved before these fields existed) when comparing a continuation.
RESUME_EXECUTION_OVERRIDES = {'rollout_batch_size', 'inference_memory_gb',
                              'gpu_memory_utilization', 'max_model_len', 'prefill_chunk_size'}
INPUT_FINGERPRINT_FIELDS = {'base_model_sha256', 'controller_sha256'}
LEGACY_CONFIG_DEFAULTS = {'score_share': 1, 'score_share_own_first': 2}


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


def prune_checkpoints(root, *, keep, current):
    """Prune complete sibling checkpoints only after publishing their replacement."""
    if keep == 0:
        return []
    candidates = []
    for path in Path(root).iterdir():
        if path.is_symlink() or not path.is_dir() or not re.fullmatch(r'step-\d{6,}', path.name):
            continue
        try:
            manifest = json.loads((path / 'checkpoint.json').read_text())
        except (OSError, ValueError):
            continue
        if (manifest.get('format_version') == 1 and manifest.get('step') == int(path.name[5:])
                and (path / 'trainer.pt').is_file() and (path / 'model').is_dir()):
            candidates.append(path)
    others = sorted((p for p in candidates if p != current), key=lambda p: int(p.name[5:]), reverse=True)
    removed = []
    for path in others[max(0, keep - 1):]:
        shutil.rmtree(path)
        removed.append(str(path))
    return removed


def save_checkpoint(root, *, model, tokenizer, optimizer, rng, step, policy_version,
                    config, data_sha256, run, history, wall_seconds, keep=1):
    if keep < 0:
        raise ValueError('checkpoint retention count must be nonnegative')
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
        # A failed replacement never deletes the last usable checkpoint. Pruning
        # failure also must not invalidate a successfully published replacement.
        try:
            removed = prune_checkpoints(root, keep=keep, current=destination)
            if removed:
                print('GRPO checkpoint retention removed: ' + json.dumps(removed), flush=True)
        except OSError as error:
            print(f'GRPO checkpoint saved at {destination}; retention cleanup failed: {error}', flush=True)
        return destination, manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def load_checkpoint(path, *, config, data_sha256, trust_files=False):
    path = Path(path)
    manifest = json.loads((path / 'checkpoint.json').read_text())
    state = torch.load(path / 'trainer.pt', map_location='cpu', weights_only=True)
    if (manifest.get('format_version') != 1 or state.get('format_version') != 1
            or manifest['step'] != state['step'] or manifest['policy_version'] != state['policy_version']):
        raise ValueError('incompatible or incomplete training checkpoint')
    if not trust_files and state['data_sha256'] != data_sha256:
        raise ValueError('resume dataset contents differ from the checkpoint')
    ignored = RESUME_EXECUTION_OVERRIDES | (INPUT_FINGERPRINT_FIELDS if trust_files else set())
    changed = sorted(key for key in config.keys() | state['config'].keys()
                     if key not in ignored and config.get(key, LEGACY_CONFIG_DEFAULTS.get(key))
                     != state['config'].get(key, LEGACY_CONFIG_DEFAULTS.get(key)))
    if changed:
        raise ValueError(f'resume training settings differ: {", ".join(changed)}')
    state.update(manifest)
    state['resume_execution_changes'] = {
        key: dict(previous=state['config'].get(key), current=config.get(key))
        for key in sorted(RESUME_EXECUTION_OVERRIDES)
        if state['config'].get(key) != config.get(key)
    }
    if state['history']:
        state['history'][-1].update(wall_seconds=manifest['wall_seconds'],
                                   checkpoint_seconds=manifest['checkpoint_seconds'], checkpoint=str(path))
    return state
