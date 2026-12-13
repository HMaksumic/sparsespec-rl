#!/usr/bin/env python3
"""Matched frozen-checkpoint dense/fixed/anchored rollout experiment."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from sparsespec_rl.rollout_experiment import main

if __name__ == '__main__':
    raise SystemExit(main())
