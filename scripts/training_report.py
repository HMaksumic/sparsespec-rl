#!/usr/bin/env python3
"""Compare one GRPO run per backend; automatically stitch resumed histories."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from sparsespec_rl.analysis.training import load_runs, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True, help='new report directory')
    parser.add_argument('--baseline', help='run label; defaults to vllm, then dense, then hf')
    args = parser.parse_args()
    report = write_report(load_runs(args.logs), args.out, baseline=args.baseline)
    for run in report['runs']:
        speedup = f"{run['wall_speedup']:.3f}x" if run['wall_speedup'] is not None else 'unavailable'
        print(f"{run['label']}: {run['steps']} steps, {run['wall_seconds']:.2f}s, speedup={speedup}")
    print(args.out / 'report.html')


if __name__ == '__main__':
    main()
