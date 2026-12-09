#!/usr/bin/env python3
"""Check real CUDA execution in an allocated Slurm step, not just NVML visibility."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from types import SimpleNamespace


def probe():
    import torch

    print(f'CUDA probe: host={socket.gethostname()} torch={torch.__version__} '
          f'build_cuda={torch.version.cuda} visible={os.environ.get("CUDA_VISIBLE_DEVICES")}', flush=True)
    torch.cuda.init()
    device = torch.cuda.current_device()
    # Allocation, kernel execution and host copy must all work before native JIT.
    result = (torch.arange(16, device=f'cuda:{device}', dtype=torch.float32) + 1).sum()
    torch.cuda.synchronize(device)
    if result.item() != 136:
        raise RuntimeError('CUDA kernel returned an incorrect result')
    major, minor = torch.cuda.get_device_capability(device)
    print('GPU_READY_JSON=' + json.dumps(dict(host=socket.gethostname(),
          gpu=torch.cuda.get_device_name(device), arch=f'{major}.{minor}',
          total_bytes=torch.cuda.get_device_properties(device).total_memory,
          free_bytes=torch.cuda.mem_get_info(device)[0])), flush=True)


def retryable(output):
    lowered = output.lower()
    return 'error 802' in lowered or 'system not yet initialized' in lowered or 'system not ready' in lowered


def run_probe(attempts=3, delay=10, arch_file=None, runner=subprocess.run, sleep=time.sleep):
    if arch_file:
        Path(arch_file).unlink(missing_ok=True)
    for attempt in range(1, attempts + 1):
        print(f'GPU readiness attempt {attempt}/{attempts}', flush=True)
        # A failed CUDA initialization can poison that process; retry fresh Python.
        try:
            result = runner([sys.executable, '-u', str(Path(__file__).resolve()), '--probe'],
                            text=True, capture_output=True, timeout=90)
        except (OSError, subprocess.TimeoutExpired) as error:
            result = SimpleNamespace(returncode=1, stdout='', stderr=f'GPU probe failed: {error}\n')
        print(result.stdout, end='', flush=True)
        print(result.stderr, end='', file=sys.stderr, flush=True)
        if result.returncode == 0:
            payload = next(line.removeprefix('GPU_READY_JSON=') for line in result.stdout.splitlines()
                           if line.startswith('GPU_READY_JSON='))
            if arch_file:
                Path(arch_file).write_text(json.loads(payload)['arch'] + '\n')
            return 0
        if attempt == attempts or not retryable(result.stdout + result.stderr):
            break
        print(f'CUDA system not ready; retrying in {delay}s with a fresh process', flush=True)
        sleep(delay)
    print('CUDA execution failed before model startup. Collecting node diagnostics.', file=sys.stderr, flush=True)
    diagnostics = [
        ['nvidia-smi', '-q'],
        ['systemctl', 'is-active', 'nvidia-fabricmanager'],
    ]
    for command in diagnostics:
        try:
            result = runner(command, text=True, capture_output=True, timeout=15)
            print('Diagnostic: ' + ' '.join(command), file=sys.stderr)
            print(result.stdout + result.stderr, file=sys.stderr)
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f'Diagnostic unavailable: {error}', file=sys.stderr)
    print(f'Node={socket.gethostname()}: report CUDA initialization failure to ORCD support. '
          'Do not reinstall the training environment based on error 802 alone.', file=sys.stderr)
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--arch-file', type=Path)
    parser.add_argument('--attempts', type=int, default=3)
    parser.add_argument('--delay', type=float, default=10)
    args = parser.parse_args()
    if args.attempts < 1 or args.delay < 0:
        parser.error('attempts must be positive and delay nonnegative')
    if args.probe:
        probe()
        return 0
    return run_probe(args.attempts, args.delay, args.arch_file)


if __name__ == '__main__':
    sys.exit(main())
