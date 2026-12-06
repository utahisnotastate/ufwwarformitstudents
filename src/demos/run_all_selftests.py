#!/usr/bin/env python3
"""Run the Heaven Class software demo battery (no hardware required)."""
from __future__ import annotations

import importlib
import sys
import traceback

import _bootstrap  # noqa: F401

DEMOS = [
    "ista_sparse_download",
    "causal_diamond_bvp",
    "crystal_selftest",
    "cusum_timeline_gate",
    "root_music_superres",
    "golden_ratio_wave_tr",
    "rpca_anomaly_split",
    "nist_trng_selftest",
]


def main() -> int:
    failed = []
    for name in DEMOS:
        print(f"\n{'=' * 60}\n>> {name}\n{'=' * 60}")
        try:
            mod = importlib.import_module(name)
            mod.main()
        except Exception as exc:  # noqa: BLE001 — report every demo failure
            failed.append(name)
            traceback.print_exc()
            print(f"FAILED [{name}]: {exc}")
    print(f"\n{'=' * 60}")
    if failed:
        print(f"RESULT: {len(failed)}/{len(DEMOS)} FAILED — {failed}")
        return 1
    print(f"RESULT: ALL {len(DEMOS)} DEMOS VERIFIED")
    return 0


if __name__ == "__main__":
    # Ensure demos package dir is importable as sibling modules
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
