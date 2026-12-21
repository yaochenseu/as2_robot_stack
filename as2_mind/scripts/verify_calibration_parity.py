#!/usr/bin/env python3
"""CLI wrapper: verify Upgrade-A hardware/calibration/model parity.

Usage:
    /home/yzc/as2_mind/.venv/bin/python /home/yzc/as2_mind/scripts/verify_calibration_parity.py
Exit code 0 iff every check passes.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path("/home/yzc/as2_mind")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.calibration_parity import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
