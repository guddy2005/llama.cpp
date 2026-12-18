"""V5.0 initial training entry point.

Thin wrapper over incremental_train.py with VERSION=V5.0 defaults.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

os.environ.setdefault("VERSION", "V5.0")
os.environ.setdefault("TRAIN_DATA", "data/train/v5_initial.jsonl")

import incremental_train  # noqa: E402

if __name__ == "__main__":
    sys.exit(incremental_train.main())
