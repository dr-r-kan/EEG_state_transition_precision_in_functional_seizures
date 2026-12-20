"""python -m fsms.posthoc --config CFG [--only STEP] [--force STEP] [--status]   (same as run_pipeline.py posthoc)"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __name__ == "__main__":
    from run_pipeline import main  # noqa: E402
    raise SystemExit(main(["posthoc", *sys.argv[1:]]))
