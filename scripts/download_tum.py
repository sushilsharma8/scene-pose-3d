#!/usr/bin/env python3
"""Download TUM RGB-D sequences. Works before the package is installed."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scene_pose3d.download import main

if __name__ == "__main__":
    raise SystemExit(main())
