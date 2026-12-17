#!/usr/bin/env python3
"""Compatibility wrapper for the project-agnostic docforge CLI."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOCFORGE_SRC = ROOT / "algorithm" / "docforge" / "src"
if str(DOCFORGE_SRC) not in sys.path:
    sys.path.insert(0, str(DOCFORGE_SRC))

from docforge.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
