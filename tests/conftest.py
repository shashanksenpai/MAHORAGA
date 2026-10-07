"""Test config. Phase 0 tests exercise the legacy v0 kit; Phase 1 repoints them at the package."""

import sys
from pathlib import Path

LEGACY = Path(__file__).resolve().parents[1] / "legacy" / "fightkit_v0"
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))
