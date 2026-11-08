#!/usr/bin/env python3
"""Read out and summarize held-out internal consequences after locking choices."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/retention_analysis'))
from internal_test import main
if __name__ == '__main__':
    main()
