"""Source-checkout wrapper for the installed blind-review CLI."""

from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scopebench.review_cli import main  # noqa: E402

if __name__ == "__main__":
    main()
