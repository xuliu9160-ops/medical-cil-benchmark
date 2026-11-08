#!/usr/bin/env python3
"""Prepare fresh baseline runs; never starts training."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/baselines/tools'))
from local_run import main
if __name__ == '__main__':
    main()
