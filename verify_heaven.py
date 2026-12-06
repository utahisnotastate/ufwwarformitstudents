#!/usr/bin/env python3
"""Root entrypoint: run the full Heaven Class software selftest battery."""
from __future__ import annotations

import sys
from pathlib import Path

DEMOS = Path(__file__).resolve().parent / "src" / "demos"


def main() -> int:
    sys.path.insert(0, str(DEMOS))
    from run_all_selftests import main as run_battery  # noqa: PLC0415

    return int(run_battery())


if __name__ == "__main__":
    raise SystemExit(main())
