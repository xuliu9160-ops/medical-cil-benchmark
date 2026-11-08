#!/usr/bin/env python3
"""Freeze development choices, thresholds and the matching external model catalog."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/retention_analysis'))
from internal import main
if __name__ == '__main__':
    main()
